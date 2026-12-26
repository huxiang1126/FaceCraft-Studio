"""FaceCraft Studio — face swap engine for Apple Silicon.

- Identity from several reference photos, checked for quality and for being the same person.
- Follows a chosen person through the shot; several people can each get their own character.
- Look-ahead landmark smoothing and gap bridging for file renders (fc_tracking).
- Colour-correct, constant-rate, lip-synced export with HDR input support (fc_media).
"""

from __future__ import annotations

import os
import platform
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import insightface
import numpy as np
import onnxruntime as ort
from insightface.app.common import Face
from insightface.utils import face_align

import fc_media
from fc_media import imread_unicode, imwrite_unicode, probe_video_info  # re-exported for callers
from fc_tracking import AnalysedFrame, FaceObs, FaceTracker, LookAhead, TrackedFace, is_scene_cut


ort.set_default_logger_severity(3)  # errors only; model warnings are not actionable for users
warnings.filterwarnings("ignore", message=".*estimate.*deprecated.*", category=FutureWarning)


def _resolve_default_models_dir() -> str:
    env_dir = os.environ.get("FACECRAFT_MODELS_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    base_dir = os.path.dirname(os.path.abspath(__file__))
    local_models = os.path.join(base_dir, "models")
    sibling_dlc_models = os.path.abspath(os.path.join(base_dir, "..", "Deep-Live-Cam", "models"))
    for candidate in (local_models, sibling_dlc_models):
        if os.path.isdir(candidate) and any(f.endswith(".onnx") for f in os.listdir(candidate)):
            return candidate
    return local_models


DEFAULT_MODELS_DIR = _resolve_default_models_dir()
COREML_CACHE_DIR = os.path.expanduser("~/Library/Caches/FaceCraft Studio/coreml")
if shutil.which("ffmpeg") is None:  # apps opened from the Finder do not see Homebrew
    os.environ["PATH"] = os.pathsep.join(["/opt/homebrew/bin", "/usr/local/bin", os.environ.get("PATH", "")])
PARSER_DIRS = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
               os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "FaceCraftOcclusion"))]
IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"

# Standard FFHQ 5-point template for 512x512 enhancers
FFHQ_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19366],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

GPEN_TEMPLATE_512 = np.array(
    [
        [0.31556875, 0.4615741],
        [0.68262291, 0.4615741],
        [0.50009375, 0.6405054],
        [0.34947187, 0.8246919],
        [0.65343645, 0.8246919],
    ],
    dtype=np.float32,
) * 512.0


@dataclass
class CharacterProfile:
    """A target identity built from 1 or more reference face photos."""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str = "角色"
    image_paths: List[str] = field(default_factory=list)
    embedding: Optional[np.ndarray] = None  # L2-normalized 512-d float32 vector
    thumb_bgr: Optional[np.ndarray] = None
    ref_embeddings: List[np.ndarray] = field(default_factory=list)
    ref_yaws: List[float] = field(default_factory=list)
    voice_path: Optional[str] = None  # a prepared recording of the voice this character speaks with

    def resolve_embedding(self, frame_yaw: float) -> Optional[np.ndarray]:
        """Pose-aware dynamic weighting across multi-angle reference embeddings."""
        if len(self.ref_embeddings) <= 1 or len(self.ref_embeddings) != len(self.ref_yaws):
            return self.embedding
        # Gaussian kernel on normalized yaw difference (sigma=0.22)
        diffs = np.array([frame_yaw - y for y in self.ref_yaws], dtype=np.float32)
        weights = np.exp(-((diffs / 0.22) ** 2)) + 0.08
        weights /= float(np.sum(weights))
        fused = np.zeros_like(self.ref_embeddings[0], dtype=np.float32)
        for w, emb in zip(weights, self.ref_embeddings):
            fused += float(w) * emb
        norm = float(np.linalg.norm(fused))
        if norm > 1e-6:
            fused /= norm
        return fused


@dataclass
class TimelineSegment:
    """Maps a time range [start_sec, end_sec) to a character_id (None = original face)."""
    start_sec: float
    end_sec: float  # <= 0 or >= duration means until end
    character_id: Optional[str]  # None means keep original face


@dataclass
class PersonRule:
    """"This person in the footage becomes that character"."""
    embedding: np.ndarray
    character_id: Optional[str] = None  # None = keep this person's own face
    follow_timeline: bool = False  # True = use whatever character the timeline says
    thumb_bgr: Optional[np.ndarray] = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class PhotoReport:
    """What the engine made of one reference photo."""
    path: str
    used: bool = False
    note: str = ""  # empty = good photo
    embedding: Optional[np.ndarray] = None
    yaw: float = 0.0
    thumb_bgr: Optional[np.ndarray] = None


@dataclass
class RenderSettings:
    enhancer: str = "GPEN-512"  # "None", "GPEN-512", "GFPGAN-1024"
    enhance_strength: float = 0.72  # 0.0-1.0 blend (preserves likeness vs sharpness)
    color_match: float = 0.35  # 0.0-1.0 LAB color/lighting transfer
    mouth_mask: float = 0.0  # 0.0-1.0 preserve original mouth
    sharpness: float = 0.0  # 0.0-1.0 subtle unsharp mask
    temporal_smooth: bool = True  # adaptive keypoint smoothing
    cap_30fps: bool = True  # downsample >30fps sources to 30fps for 2x faster render
    det_size: int = 640  # 320 or 640
    keep_audio: bool = True
    opacity: float = 1.0  # 0.0-1.0 overall swap strength
    detail: int = 1  # 2 = swap at twice the resolution when the face is big enough to show it (4x the work)
    texture: float = 0.0  # 0.0-1.0 bring back pores and hair strands from the original picture (nearly free)
    occlusion: bool = False  # keep hands, hair and clothes that are in front of the face (needs the parser model)


def list_macos_cameras() -> Tuple[List[int], List[str]]:
    """Enumerate real macOS cameras via FFmpeg AVFoundation (excluding screen capture)."""
    if platform.system() != "Darwin":
        return [0, 1], ["Camera 0", "Camera 1"]
    try:
        res = subprocess.run(
            ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
        )
        in_video = False
        indices: List[int] = []
        names: List[str] = []
        cam_idx = 0
        for line in (res.stderr or "").splitlines():
            if "AVFoundation video devices:" in line:
                in_video = True
                continue
            if "AVFoundation audio devices:" in line:
                break
            if in_video:
                m = re.search(r"\[(\d+)\]\s+(.+)$", line)
                if m:
                    dev_name = m.group(2).strip()
                    if dev_name.lower().startswith("capture screen"):
                        continue
                    indices.append(cam_idx)
                    names.append(f"{dev_name} (Camera {cam_idx})")
                    cam_idx += 1
        if names:
            return indices, names
    except Exception:
        pass
    return list(range(4)), [f"Camera {i}" for i in range(4)]


class TemporalKeypointSmoother:
    """Adaptive EMA smoother for 5-point facial landmarks.

    Smooths out sub-pixel detector jitter when the head is steady, while
    immediately reducing smoothing when the face moves quickly so there is
    no lag or floating.
    """

    def __init__(self, min_alpha: float = 0.45, max_alpha: float = 0.95):
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self._prev_kps: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_kps = None

    def smooth(self, kps: np.ndarray) -> np.ndarray:
        kps = np.asarray(kps, dtype=np.float32)
        if self._prev_kps is None:
            self._prev_kps = kps.copy()
            return kps
        eye_dist = max(float(np.linalg.norm(kps[0] - kps[1])), 10.0)
        motion = float(np.mean(np.linalg.norm(kps - self._prev_kps, axis=1)))
        norm_motion = motion / eye_dist
        # Scene cut or big jump -> snap immediately
        if norm_motion > 0.35:
            self._prev_kps = kps.copy()
            return kps
        # Smooth ramp from min_alpha (steady) to max_alpha (fast motion)
        t = min(1.0, norm_motion / 0.12)
        alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * t
        smoothed = alpha * kps + (1.0 - alpha) * self._prev_kps
        self._prev_kps = smoothed.copy()
        return smoothed


def _coreml_providers() -> list:
    if IS_APPLE_SILICON:
        os.makedirs(COREML_CACHE_DIR, exist_ok=True)
        return [
            (
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "CPUAndGPU",
                    "ModelCacheDirectory": COREML_CACHE_DIR,
                    "AllowLowPrecisionAccumulationOnGPU": 1,
                },
            ),
            "CPUExecutionProvider",
        ]
    return ["CPUExecutionProvider"]


def _estimate_yaw_from_kps(kps: np.ndarray) -> float:
    """Estimate normalized horizontal head yaw from 5-point landmarks.

    Returns ~0.0 for frontal faces, negative for left turn, positive for right turn.
    """
    try:
        left_eye = kps[0]
        right_eye = kps[1]
        nose = kps[2]
        eye_vec = right_eye - left_eye
        eye_dist = max(float(np.linalg.norm(eye_vec)), 1e-3)
        eye_mid = 0.5 * (left_eye + right_eye)
        # Project nose offset onto the eye axis so head roll doesn't pollute yaw
        axis_u = eye_vec / eye_dist
        yaw = float(np.dot(nose - eye_mid, axis_u)) / eye_dist
        return float(np.clip(yaw, -0.75, 0.75))
    except Exception:
        return 0.0


def _scale_affine(M: np.ndarray, k: float) -> np.ndarray:
    """Same alignment, k times larger canvas (pixel centres stay put)."""
    out = M * k
    out[:, 2] += (k - 1.0) * 0.5
    return out


def _align_crop(frame: np.ndarray, M: np.ndarray, size: int) -> np.ndarray:
    """Aligned crop; large faces are sampled finely first so shrinking does not alias."""
    shrink = 1.0 / max(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), 1e-6)
    k = 4 if shrink >= 3.0 else (2 if shrink >= 1.5 else 1)
    if k == 1:
        return cv2.warpAffine(frame, M, (size, size), borderValue=0.0)
    big = cv2.warpAffine(frame, _scale_affine(M, k), (size * k, size * k), borderValue=0.0)
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)


def _apply_lab_color_match(fake_bgr: np.ndarray, target_bgr: np.ndarray, strength: float,
                           visible: Optional[np.ndarray] = None) -> np.ndarray:
    """Subtle LAB color & luminance transfer from target crop onto swapped crop."""
    if strength <= 0.01:
        return fake_bgr
    try:
        src_lab = cv2.cvtColor(fake_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        tgt_lab = cv2.cvtColor(target_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        # Focus statistics on inner face ellipse (avoid hair/background corners)
        h, w = fake_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.36), int(h * 0.36)), 0, 0, 360, 255, -1)
        if visible is not None:  # a sweater over the chin must not colour the skin
            bare = np.where(visible > 0.9, mask, 0).astype(np.uint8)
            if cv2.countNonZero(bare) > 0.08 * cv2.countNonZero(mask):
                mask = bare
        s_mean, s_std = cv2.meanStdDev(src_lab, mask=mask)
        t_mean, t_std = cv2.meanStdDev(tgt_lab, mask=mask)
        s_mean = s_mean.reshape((1, 1, 3))
        s_std = np.maximum(s_std.reshape((1, 1, 3)), 1e-4)
        t_mean = t_mean.reshape((1, 1, 3))
        t_std = np.maximum(t_std.reshape((1, 1, 3)), 1e-4)
        # Clamp std ratio so extreme lighting doesn't blow out contrast
        ratio = np.clip(t_std / s_std, 0.7, 1.35)
        matched_lab = (src_lab - s_mean) * ratio + t_mean
        blended_lab = src_lab * (1.0 - strength) + matched_lab * strength
        out_bgr = cv2.cvtColor(blended_lab.astype(np.float32), cv2.COLOR_LAB2BGR)
        return np.clip(out_bgr * 255.0, 0, 255).astype(np.uint8)
    except Exception:
        return fake_bgr


def _settle_interleave(fake: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Remove the saw teeth left where the interleaved passes disagree by a pixel along an edge.

    Pixel-to-pixel jumps are only kept as far as the original picture has them at the same place.
    """
    kernel = np.array([0.25, 0.5, 0.25], np.float32)

    def split(img):
        img = img.astype(np.float32)
        soft = cv2.sepFilter2D(img, -1, kernel, kernel)
        return soft, img - soft

    soft, jump = split(fake)
    _, real = split(original)
    limit = cv2.blur(np.abs(real), (3, 3)) * 0.6 + 0.6
    return np.clip(soft + np.clip(jump, -limit, limit), 0, 255).astype(np.uint8)


def _follow_edges(mask: np.ndarray, picture: np.ndarray, radius: int, eps: float = 1e-3) -> np.ndarray:
    """Guided filter: snap a rough mask to the outlines in the picture."""
    guide = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    mask = mask.astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)

    def mean(v):
        return cv2.blur(v, k)

    mg, mm = mean(guide), mean(mask)
    a = (mean(guide * mask) - mg * mm) / (mean(guide * guide) - mg * mg + eps)
    return np.clip(mean(a) * guide + mean(mm - a * mg), 0.0, 1.0)


def _restore_texture(fake: np.ndarray, small: np.ndarray, fine: np.ndarray, strength: float,
                     crispness: float = 0.45) -> np.ndarray:
    """Enlarge a swapped crop and add the fine structure of the original that the model cannot output.

    Only where old and new face agree in shape, so old lashes or lip lines are not stamped on.
    """
    size, side = fine.shape[0], small.shape[0]
    k = side / 128.0  # the look of "same shape" is judged at the same scale whatever the crop size
    big = cv2.resize(fake, (size, size), interpolation=cv2.INTER_CUBIC)
    base = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    old = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    new = cv2.cvtColor(fake, cv2.COLOR_BGR2GRAY).astype(np.float32)
    differ = (old - cv2.GaussianBlur(old, (0, 0), 4 * k)) - (new - cv2.GaussianBlur(new, (0, 0), 4 * k))
    agree = np.exp(-np.square(cv2.GaussianBlur(np.abs(differ), (0, 0), 2 * k) / 9.0)) * strength
    agree = cv2.resize(agree, (size, size), interpolation=cv2.INTER_LINEAR)
    extra = cv2.multiply(cv2.subtract(fine, base, dtype=cv2.CV_32F), cv2.merge([agree] * 3))
    # a touch of crispness for eyes and lips, which get nothing from the original
    crisp = cv2.addWeighted(big, 1.0 + crispness * strength, cv2.GaussianBlur(big, (0, 0), size / side), -crispness * strength, 0)
    return cv2.add(crisp, extra, dtype=cv2.CV_8U)


class FaceCraftEngine:
    """Thread-safe face detection, multi-photo fusion, swapping, and enhancement engine."""

    def __init__(self, models_dir: str = DEFAULT_MODELS_DIR):
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._analysers: Dict[int, insightface.app.FaceAnalysis] = {}
        self._swapper = None
        self._enhancers: Dict[str, ort.InferenceSession] = {}
        self._parser: Optional[ort.InferenceSession] = None
        self._parser_missing = False
        self._soft_alpha_cache: Dict[int, np.ndarray] = {}
        self._enh_mask_cache: Dict[Tuple[int, float], np.ndarray] = {}

    def _pick_model(self, *candidates: str) -> Optional[str]:
        for name in candidates:
            p = os.path.join(self.models_dir, name)
            if os.path.isfile(p):
                return p
        return None

    def available_enhancers(self) -> List[str]:
        avail = ["None"]
        if self._pick_model("GPEN-BFR-512_coreml_1x3x512x512.onnx", "GPEN-BFR-512.onnx"):
            avail.append("GPEN-512")
        if self._pick_model("gfpgan-1024_coreml_1x3x512x512.onnx", "gfpgan-1024.onnx"):
            avail.append("GFPGAN-1024")
        return avail

    def get_analyser(self, det_size: int = 640):
        with self._lock:
            if det_size not in self._analysers:
                self._analysers[det_size] = self._load_analyser(det_size)
            return self._analysers[det_size]

    def _load_analyser(self, det_size: int):
        # Detection has dynamic input shapes that CoreML rejects; the CPU is fast and solid here.
        root = os.path.expanduser("~/.insightface/models/buffalo_l")
        files = {"detection": "det_10g.onnx", "recognition": "w600k_r50.onnx",
                 "landmark_2d_106": "2d106det.onnx"}
        if not all(os.path.isfile(os.path.join(root, f)) for f in files.values()):
            # First run on a new machine: let insightface download the pack
            fa = insightface.app.FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                                              allowed_modules=list(files))
            fa.prepare(ctx_id=0, det_size=(det_size, det_size))
            return fa
        shared = next(iter(self._analysers.values()), None)
        models = {}
        for task, filename in files.items():
            if task != "detection" and shared is not None:
                models[task] = shared.models[task]
                continue
            models[task] = insightface.model_zoo.get_model(
                os.path.join(root, filename), providers=["CPUExecutionProvider"])
        models["detection"].prepare(0, input_size=(det_size, det_size), det_thresh=0.5)
        return SimpleNamespace(det_model=models["detection"], models=models)

    # ── Faces ────────────────────────────────────────────────────────────

    def detect_faces(self, frame: np.ndarray, det_size: int = 640, thorough: bool = False) -> List[FaceObs]:
        """All faces, largest first. `thorough` retries with a border for tight close-ups."""
        det = self.get_analyser(det_size).det_model
        bboxes, kpss = det.detect(frame, max_num=0, metric="default")
        shift = 0
        if thorough and (bboxes is None or len(bboxes) == 0):
            shift = int(max(frame.shape[:2]) * 0.35)
            padded = cv2.copyMakeBorder(frame, shift, shift, shift, shift, cv2.BORDER_CONSTANT, value=(127, 127, 127))
            bboxes, kpss = det.detect(padded, max_num=0, metric="default")
        if bboxes is None or len(bboxes) == 0:
            return []
        faces = [FaceObs((b[:4] - shift).astype(np.float32), (k - shift).astype(np.float32), float(b[4]))
                 for b, k in zip(bboxes, kpss)]
        if shift:  # the retry exists for faces that fill the picture; anything smaller is a half-covered face
            faces = [f for f in faces if f.bbox[3] - f.bbox[1] > 0.5 * min(frame.shape[:2])]
        return sorted(faces, key=lambda f: f.area, reverse=True)

    def embed_face(self, frame: np.ndarray, face: FaceObs) -> Optional[np.ndarray]:
        """L2-normalised identity vector of one detected face (cached on the face)."""
        if face.embedding is None:
            holder = Face(bbox=face.bbox, kps=face.kps, det_score=face.score)
            self.get_analyser(640).models["recognition"].get(frame, holder)
            vector = holder.normed_embedding
            if vector is not None and np.all(np.isfinite(vector)):
                face.embedding = vector.astype(np.float32)
        return face.embedding

    @staticmethod
    def face_thumb(frame: np.ndarray, bbox: np.ndarray, pad: float = 0.25) -> np.ndarray:
        h, w = frame.shape[:2]
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        half = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * (0.5 + pad)
        x1, y1 = max(0, int(cx - half)), max(0, int(cy - half))
        x2, y2 = min(w, int(cx + half)), min(h, int(cy + half))
        return frame[y1:y2, x1:x2].copy()

    def get_swapper(self):
        with self._lock:
            if self._swapper is None:
                model_path = self._pick_model(
                    "inswapper_128_fp16_coreml.onnx",
                    "inswapper_128_fp16.onnx",
                    "inswapper_128.onnx",
                )
                if not model_path:
                    raise FileNotFoundError(f"未在 {self.models_dir} 找到 inswapper 模型")
                self._swapper = insightface.model_zoo.get_model(
                    model_path, providers=_coreml_providers()
                )
            return self._swapper

    def has_parser(self) -> bool:
        return self._parser_path() is not None

    def _parser_path(self) -> Optional[str]:
        name = "selfie_multiclass_256x256.onnx"
        return self._pick_model(name) or next(
            (p for p in (os.path.join(d, name) for d in PARSER_DIRS) if os.path.isfile(p)), None)

    def get_parser(self) -> Optional[ort.InferenceSession]:
        """The hair / hand / face / clothes model, or None when it is not installed."""
        with self._lock:
            if self._parser is None and not self._parser_missing:
                path = self._parser_path()
                if path is None:
                    self._parser_missing = True
                    return None
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                self._parser = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
            return self._parser

    def visible_face(self, frame: np.ndarray, kps: np.ndarray):
        """How much of each pixel around the face is not covered by a hand, hair or clothes.

        Returns (mask 0-1, matrix from frame to mask), or None without the model.
        """
        parser = self.get_parser()
        if parser is None:
            return None
        # The face fills the middle half of the picture, so hands and collars around it are seen too.
        M = face_align.estimate_norm(kps, 128).astype(np.float64)
        M[:, 2] += 64.0
        crop = _align_crop(frame, M, 256)
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 127.5 - 1.0
        logits = parser.run(None, {parser.get_inputs()[0].name: x})[0][0]
        prob = np.exp(logits - logits.max(axis=2, keepdims=True))
        prob /= prob.sum(axis=2, keepdims=True)
        # Doubtful hair (a temple, a brow) stays with the new face; doubtful cloth and hands do not.
        covered = np.minimum(0.75 * prob[:, :, 1] + 1.1 * (prob[:, :, 2] + prob[:, :, 4]), 1.0)
        shrink = 1.0 / max(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), 1e-6)
        if shrink >= 1.5:  # a big face: follow the real edges at twice the size
            M = _scale_affine(M, 2)
            crop = _align_crop(frame, M, 512)
            covered = cv2.resize(covered, (512, 512), interpolation=cv2.INTER_LINEAR)
        covered = _follow_edges(covered, crop, radius=crop.shape[0] // 64)
        return np.clip(1.0 - (covered - 0.15) / 0.5, 0.0, 1.0), M

    def get_enhancer(self, name: str) -> Optional[ort.InferenceSession]:
        if name == "None":
            return None
        with self._lock:
            if name in self._enhancers:
                return self._enhancers[name]
            if name == "GPEN-512":
                model_path = self._pick_model(
                    "GPEN-BFR-512_coreml_1x3x512x512.onnx", "GPEN-BFR-512.onnx"
                )
            elif name == "GFPGAN-1024":
                model_path = self._pick_model(
                    "gfpgan-1024_coreml_1x3x512x512.onnx", "gfpgan-1024.onnx"
                )
            else:
                return None
            if not model_path:
                return None
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(model_path, sess_options=opts, providers=_coreml_providers())
            self._enhancers[name] = sess
            return sess

    def inspect_photos(self, image_paths: List[str]) -> List[PhotoReport]:
        """Read reference photos and say which ones help, in words the user can act on."""
        reports: List[PhotoReport] = []
        for path in image_paths:
            report = PhotoReport(path)
            reports.append(report)
            img = imread_unicode(path)
            if img is None:
                report.note = "打不开这张照片"
                continue
            faces = self.detect_faces(img, thorough=True)
            if not faces:
                report.note = "没找到人脸"
                continue
            face = faces[0]
            report.embedding = self.embed_face(img, face)
            if report.embedding is None:
                report.note = "没认出人脸特征"
                continue
            report.used = True
            report.yaw = _estimate_yaw_from_kps(face.kps)
            report.thumb_bgr = self.face_thumb(img, face.bbox)
            size = float(face.bbox[3] - face.bbox[1])
            gray = cv2.cvtColor(cv2.resize(report.thumb_bgr, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if size < 110:
                report.note = "人脸太小，换张近一点的"
            elif cv2.Laplacian(gray, cv2.CV_64F).var() < 40:
                report.note = "有点糊，换张清楚的会更像"
            elif len(faces) > 1 and faces[1].area > faces[0].area * 0.6:
                report.note = "照片里不止一个人，用了最大的那张脸"
        # One wrong photo pulls the whole identity off: compare every photo with the others
        usable = [r for r in reports if r.used]
        if len(usable) >= 2:
            vectors = np.stack([r.embedding for r in usable])
            sims = vectors @ vectors.T
            np.fill_diagonal(sims, np.nan)
            typical = np.nanmedian(sims, axis=1)
            for report, value in zip(usable, typical):
                if value < 0.22:
                    report.note = "看起来不是同一个人"
                    if len(usable) >= 3 and np.sum(typical >= 0.22) >= 2:
                        report.used = False
                        report.note += "，没有用它"
        return reports

    @staticmethod
    def fuse_reports(reports: List[PhotoReport]):
        """(fused embedding, thumbnail, per-photo embeddings, per-photo yaws) from inspected photos."""
        usable = [r for r in reports if r.used]
        if not usable:
            return None, None, [], []
        embeddings = [r.embedding for r in usable]
        yaws = [r.yaw for r in usable]
        fused = np.mean(embeddings, axis=0)
        fused = fused / max(float(np.linalg.norm(fused)), 1e-6)
        frontal = min(usable, key=lambda r: (bool(r.note), abs(r.yaw)))
        return fused.astype(np.float32), frontal.thumb_bgr, embeddings, yaws

    def build_character_profile(
        self, image_paths: List[str]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[np.ndarray], List[float]]:
        """Extract embeddings + head yaw angles from 1 or more photos for pose-aware fusion."""
        return self.fuse_reports(self.inspect_photos(image_paths))

    def build_character_embedding(self, image_paths: List[str]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Backward-compatible wrapper returning (fused_embedding, thumb)."""
        fused, thumb, _, _ = self.build_character_profile(image_paths)
        return fused, thumb

    def _get_soft_alpha(self, size: int) -> np.ndarray:
        if size not in self._soft_alpha_cache:
            mask = np.zeros((size, size), dtype=np.uint8)
            cv2.ellipse(
                mask,
                (size // 2, size // 2),
                (int(size * 0.44), int(size * 0.44)),
                0, 0, 360, 255, -1,
            )
            mask = cv2.GaussianBlur(mask, (31, 31), 12).astype(np.float32)
            # fade to exactly nothing at the border of the crop, otherwise its edges show as faint lines
            edge = float(max(mask[0].max(), mask[-1].max(), mask[:, 0].max(), mask[:, -1].max()))
            mask = np.clip((mask - edge) / (mask.max() - edge), 0.0, 1.0)
            self._soft_alpha_cache[size] = np.rint(mask * 255.0).astype(np.uint8)
        return self._soft_alpha_cache[size]

    def _get_enhancer_mask(self, template: np.ndarray, size: int) -> np.ndarray:
        """Where the repair model may help: eyes, brows and mouth fully, skin a little, hair and background never.

        Repairing the whole square is what makes skin look polished and backgrounds flicker.
        """
        key = (size, float(template[0, 0]))
        if key not in self._enh_mask_cache:
            pts = template * (size / 512.0)
            span = float(np.linalg.norm(pts[1] - pts[0]))
            y, x = np.mgrid[0:size, 0:size].astype(np.float32)

            def blob(cx, cy, rx, ry):
                d = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
                return np.clip((1.35 - d) / 0.7, 0.0, 1.0)

            mouth = (pts[3] + pts[4]) / 2
            eyes = (pts[0] + pts[1]) / 2
            m = 0.3 * blob(eyes[0], (eyes[1] + mouth[1]) / 2, span * 0.95, span * 1.25)
            for px, py in pts[:2]:
                m = np.maximum(m, blob(px, py - span * 0.08, span * 0.42, span * 0.34))
            m = np.maximum(m, blob(mouth[0], mouth[1], span * 0.55, span * 0.3))
            self._enh_mask_cache[key] = np.rint(m * 255.0).astype(np.uint8)
        return self._enh_mask_cache[key]

    def _apply_mouth_mask(
        self,
        swapped_frame: np.ndarray,
        original_frame: np.ndarray,
        face,
        strength: float,
    ) -> np.ndarray:
        lmk = getattr(face, "landmark_2d_106", None)
        if lmk is None or len(lmk) < 64:
            return swapped_frame
        lip_pts = lmk[52:64].astype(np.float32)
        if not np.all(np.isfinite(lip_pts)):
            return swapped_frame
        center = np.mean(lip_pts, axis=0)
        scale = 1.0 + strength * 1.4
        expanded = center + (lip_pts - center) * scale
        pts = expanded.astype(np.int32)
        h, w = swapped_frame.shape[:2]
        x1 = max(0, int(pts[:, 0].min()) - 8)
        y1 = max(0, int(pts[:, 1].min()) - 8)
        x2 = min(w, int(pts[:, 0].max()) + 8)
        y2 = min(h, int(pts[:, 1].max()) + 8)
        if x2 <= x1 or y2 <= y1:
            return swapped_frame
        roi_h, roi_w = y2 - y1, x2 - x1
        mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts - [x1, y1]], 255)
        k = max(3, (min(roi_h, roi_w) // 4) | 1)
        mask_f = cv2.GaussianBlur(mask.astype(np.float32), (k, k), 0)
        mx = mask_f.max()
        if mx > 1e-6:
            mask_f /= mx
        m3 = mask_f[:, :, None]
        orig_roi = original_frame[y1:y2, x1:x2].astype(np.float32)
        swap_roi = swapped_frame[y1:y2, x1:x2].astype(np.float32)
        swapped_frame[y1:y2, x1:x2] = np.clip(orig_roi * m3 + swap_roi * (1.0 - m3), 0, 255).astype(np.uint8)
        return swapped_frame

    def _enhance_face_blended(
        self,
        frame: np.ndarray,
        kps: np.ndarray,
        enhancer_name: str,
        strength: float,
    ) -> np.ndarray:
        if enhancer_name == "None" or strength <= 0.01:
            return frame
        sess = self.get_enhancer(enhancer_name)
        if sess is None:
            return frame
        input_info = sess.get_inputs()[0]
        align_size = 512
        template = GPEN_TEMPLATE_512 if enhancer_name == "GPEN-512" else FFHQ_TEMPLATE_512
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), template, method=cv2.LMEDS)
        if M is None:
            return frame
        aligned = cv2.warpAffine(
            frame, M, (align_size, align_size),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        # Preprocess [-1, 1] RGB NCHW
        rgb = aligned[:, :, ::-1]
        blob = np.transpose(rgb, (2, 0, 1)).astype(np.float32) * (1.0 / 127.5) - 1.0
        blob = blob[np.newaxis, ...]
        out = sess.run(None, {input_info.name: blob})[0]
        enh = np.clip((out[0] + 1.0) * 127.5, 0, 255).astype(np.uint8).transpose(1, 2, 0)[:, :, ::-1].copy()
        # Paste from the resolution closest to the face's real size: big faces keep the extra
        # detail of 1024px models, small ones are averaged down instead of shimmering.
        wanted = align_size / max(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), 1e-6)
        paste_size = enh.shape[0]
        while paste_size > 128 and paste_size * 0.5 >= wanted:
            paste_size //= 2
        if enh.shape[0] != paste_size:
            enh = cv2.resize(enh, (paste_size, paste_size), interpolation=cv2.INTER_AREA)
        M = _scale_affine(M, paste_size / align_size)
        align_size = paste_size

        # Paste back on tight ROI with controllable strength (preserves source likeness!)
        h, w = frame.shape[:2]
        inv_M = cv2.invertAffineTransform(M)
        corners = np.array(
            [[0, 0], [align_size, 0], [align_size, align_size], [0, align_size]],
            dtype=np.float32,
        )
        t = (inv_M[:, :2] @ corners.T).T + inv_M[:, 2]
        x1 = max(0, int(np.floor(t[:, 0].min())) - 4)
        x2 = min(w, int(np.ceil(t[:, 0].max())) + 4)
        y1 = max(0, int(np.floor(t[:, 1].min())) - 4)
        y2 = min(h, int(np.ceil(t[:, 1].max())) + 4)
        if x2 <= x1 or y2 <= y1:
            return frame
        cw, ch = x2 - x1, y2 - y1
        inv_crop = inv_M.copy()
        inv_crop[0, 2] -= x1
        inv_crop[1, 2] -= y1
        warped_enh = cv2.warpAffine(enh, inv_crop, (cw, ch), borderValue=(0, 0, 0))
        mask_u8 = self._get_enhancer_mask(template, align_size)
        warped_mask = cv2.warpAffine(mask_u8, inv_crop, (cw, ch), borderValue=0)
        alpha = (warped_mask.astype(np.float32) / 255.0) * float(np.clip(strength, 0.0, 1.0))
        a3 = alpha[:, :, None]
        tgt_crop = frame[y1:y2, x1:x2].astype(np.float32)
        blended = warped_enh.astype(np.float32) * a3 + tgt_crop * (1.0 - a3)
        frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return frame

    def _run_swapper_crop(self, swapper, aimg: np.ndarray, latent: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aimg,
            1.0 / swapper.input_std,
            swapper.input_size,
            (swapper.input_mean,) * 3,
            swapRB=True,
        )
        pred = swapper.session.run(
            swapper.output_names,
            {swapper.input_names[0]: blob, swapper.input_names[1]: latent},
        )[0]
        bgr_fake = np.clip(255.0 * pred.transpose((0, 2, 3, 1))[0], 0, 255).astype(np.uint8)
        return np.ascontiguousarray(bgr_fake[:, :, ::-1])

    def swap_frame(
        self,
        frame: np.ndarray,
        source_embedding: Optional[np.ndarray],
        settings: RenderSettings,
        smoother: Optional[TemporalKeypointSmoother] = None,
        character: Optional[CharacterProfile] = None,
        targets: Optional[List[Tuple[np.ndarray, CharacterProfile]]] = None,
        seen: Optional[list] = None,
    ) -> np.ndarray:
        """Swap faces in `frame`; returns the very same array when nothing was swapped.

        With `targets` (landmarks + character per face) detection is skipped. Without it the
        largest face becomes `character` / `source_embedding`. `seen` may hold a ready
        `visible_face` result per target.
        """
        if frame is None:
            return frame
        if targets is None:
            if source_embedding is None and character is None:
                return frame
            faces = self.detect_faces(frame, settings.det_size)
            if not faces:
                if smoother is not None:
                    smoother.reset()
                return frame
            kps = faces[0].kps
            if smoother is not None and settings.temporal_smooth:
                kps = smoother.smooth(kps)
            if character is None:
                character = CharacterProfile(embedding=source_embedding)
            targets = [(kps, character)]
        out = frame
        ready = seen
        for index, (kps, char) in enumerate(targets):
            vector = char.resolve_embedding(_estimate_yaw_from_kps(kps))
            if vector is None:
                continue
            seen = None
            if settings.occlusion:
                seen = ready[index] if ready is not None else self.visible_face(frame, kps)
            if seen is None:
                out = self._swap_one(frame, out, kps, vector, settings)
                continue
            mask, M = seen
            inv = cv2.invertAffineTransform(M)
            n = mask.shape[0]
            box = cv2.transform(np.array([[[0, 0], [n, 0], [n, n], [0, n]]], np.float64), inv)[0]
            x1, y1 = np.maximum(np.floor(box.min(axis=0)).astype(int), 0)
            x2, y2 = np.minimum(np.ceil(box.max(axis=0)).astype(int), (frame.shape[1], frame.shape[0]))
            before = out[y1:y2, x1:x2].copy()
            out = self._swap_one(frame, out, kps, vector, settings, seen)
            if x2 > x1 and y2 > y1:
                inv[:, 2] -= (x1, y1)
                keep = cv2.warpAffine(mask, inv, (int(x2 - x1), int(y2 - y1)), borderValue=1.0)
                region = out[y1:y2, x1:x2]
                out[y1:y2, x1:x2] = cv2.blendLinear(region, before, keep, 1.0 - keep)
        if out is not frame and settings.opacity < 0.99:
            out = cv2.addWeighted(frame, 1.0 - settings.opacity, out, settings.opacity, 0)
        return out

    def _swap_one(self, frame: np.ndarray, base: np.ndarray, kps: np.ndarray,
                  active_emb: np.ndarray, settings: RenderSettings, seen=None) -> np.ndarray:
        """Swap one face of `frame`, painting onto `base` (which may hold earlier swaps)."""
        swapper = self.get_swapper()

        # Align 128x128 face crop
        input_size = swapper.input_size[0]
        M = face_align.estimate_norm(kps, input_size)
        shrink = 1.0 / max(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), 1e-6)
        fine = max(1, int(settings.detail)) if shrink >= 1.2 else 1
        if fine > 1:
            M = _scale_affine(M, fine)
        aimg = _align_crop(frame, M, input_size * fine)

        # Run inswapper ONNX session
        latent = active_emb.reshape((1, -1))
        latent = np.dot(latent, swapper.emap)
        latent /= max(float(np.linalg.norm(latent)), 1e-6)
        if fine > 1:
            # Interleaved samples: each pass sees the whole face, together they keep the fine detail.
            bgr_fake = np.empty_like(aimg)
            for oy in range(fine):
                for ox in range(fine):
                    bgr_fake[oy::fine, ox::fine] = self._run_swapper_crop(
                        swapper, np.ascontiguousarray(aimg[oy::fine, ox::fine]), latent)
            bgr_fake = _settle_interleave(bgr_fake, aimg)
            input_size *= fine
        else:
            bgr_fake = self._run_swapper_crop(swapper, aimg, latent)

        # Subtle LAB color/lighting transfer on aligned crop
        if settings.color_match > 0.01:
            visible = None
            if seen is not None:
                to_mask = np.vstack([seen[1], [0, 0, 1]]) @ np.vstack([cv2.invertAffineTransform(M), [0, 0, 1]])
                visible = cv2.warpAffine(seen[0], to_mask[:2], (input_size, input_size),
                                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            bgr_fake = _apply_lab_color_match(bgr_fake, aimg, settings.color_match, visible)

        if settings.texture > 0.01 and shrink / fine >= 1.2:
            grow = 4 if shrink / fine >= 2.5 else 2
            M = _scale_affine(M, grow)
            bgr_fake = _restore_texture(bgr_fake, aimg, _align_crop(frame, M, input_size * grow), settings.texture,
                                        crispness=0.45 if fine == 1 else 0.25)
            input_size *= grow

        # Paste back onto frame using clean feathered elliptical mask
        out = frame.copy() if base is frame else base
        h, w = out.shape[:2]
        IM = cv2.invertAffineTransform(M)
        corners = np.array(
            [[0, 0], [input_size, 0], [input_size, input_size], [0, input_size]],
            dtype=np.float32,
        )
        t = (IM[:, :2] @ corners.T).T + IM[:, 2]
        x1 = max(0, int(np.floor(t[:, 0].min())) - 2)
        x2 = min(w, int(np.ceil(t[:, 0].max())) + 3)
        y1 = max(0, int(np.floor(t[:, 1].min())) - 2)
        y2 = min(h, int(np.ceil(t[:, 1].max())) + 3)
        if x2 > x1 and y2 > y1:
            IM_crop = IM.copy()
            IM_crop[0, 2] -= x1
            IM_crop[1, 2] -= y1
            cw, ch = x2 - x1, y2 - y1
            soft_alpha = self._get_soft_alpha(swapper.input_size[0])
            if soft_alpha.shape[0] != input_size:
                soft_alpha = cv2.resize(soft_alpha, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
            fake_crop = cv2.warpAffine(bgr_fake, IM_crop, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
            alpha_crop = cv2.warpAffine(soft_alpha, IM_crop, (cw, ch), borderValue=0)
            a3 = cv2.merge([alpha_crop, alpha_crop, alpha_crop])
            inv_a3 = 255 - a3
            tgt_crop = out[y1:y2, x1:x2]
            out[y1:y2, x1:x2] = cv2.add(
                cv2.multiply(fake_crop, a3, scale=1.0 / 255.0),
                cv2.multiply(tgt_crop, inv_a3, scale=1.0 / 255.0),
            )

        # Optional face enhancer with controllable likeness blend
        if settings.enhancer != "None" and settings.enhance_strength > 0.01:
            out = self._enhance_face_blended(out, kps, settings.enhancer, settings.enhance_strength)

        # Optional mouth mask (106-pt landmark computed only when enabled)
        if settings.mouth_mask > 0.02:
            size = max(float(np.linalg.norm(kps[0] - kps[1])), 8.0)
            centre = kps.mean(axis=0)
            box = np.array([centre[0] - size * 1.2, centre[1] - size * 1.5,
                            centre[0] + size * 1.2, centre[1] + size * 1.5], dtype=np.float32)
            face_obj = Face(bbox=box, kps=kps, det_score=1.0)
            lmk_model = self.get_analyser(settings.det_size).models.get("landmark_2d_106")
            if lmk_model is not None:
                lmk_model.get(frame, face_obj)
                out = self._apply_mouth_mask(out, frame, face_obj, settings.mouth_mask)

        # Optional subtle sharpening on face ROI
        if settings.sharpness > 0.05 and x2 > x1 and y2 > y1:
            roi = out[y1:y2, x1:x2]
            blur = cv2.GaussianBlur(roi, (0, 0), 1.5)
            out[y1:y2, x1:x2] = cv2.addWeighted(roi, 1.0 + settings.sharpness * 0.6, blur, -settings.sharpness * 0.6, 0)

        return out

    def likeness(self, frame: np.ndarray, kps: np.ndarray, character: CharacterProfile) -> Optional[float]:
        """How much the finished face still reads as the character (cosine, about 0-1)."""
        span = max(float(np.linalg.norm(kps[0] - kps[1])), 1.0)
        centre = kps.mean(axis=0)
        box = np.concatenate([centre - span * 1.3, centre + span * 1.3]).astype(np.float32)
        vector = self.embed_face(frame, FaceObs(box, kps))
        if vector is None or character.embedding is None:
            return None
        return float(vector @ character.embedding)

    def choose_targets(
        self,
        faces: List[TrackedFace],
        t_sec: float,
        characters: Dict[str, CharacterProfile],
        segments: List[TimelineSegment],
        default_char_id: Optional[str],
        rules: Optional[List[PersonRule]] = None,
    ) -> List[Tuple[np.ndarray, CharacterProfile]]:
        """Which face becomes whom at this moment."""
        timeline_id = self.resolve_character_at_time(t_sec, segments, default_char_id)
        targets = []
        for face in faces:
            if rules:
                if face.rule < 0:
                    continue
                rule = rules[face.rule]
                char_id = timeline_id if rule.follow_timeline else rule.character_id
            elif face.primary:
                char_id = timeline_id
            else:
                continue
            char = characters.get(char_id) if char_id else None
            if char is not None and char.embedding is not None:
                targets.append((face.kps, char))
        return targets

    def identify(self, frame: np.ndarray, faces: List[FaceObs],
                 rules: Optional[List[PersonRule]] = None) -> List[TrackedFace]:
        """Single-frame version of the tracker, for previews and still images."""
        tracker = FaceTracker(self.embed_face, [r.embedding for r in rules or []])
        return tracker.update(0, frame, faces, cut=True)

    def resolve_character_at_time(
        self,
        t_sec: float,
        segments: List[TimelineSegment],
        default_char_id: Optional[str],
    ) -> Optional[str]:
        if not segments:
            return default_char_id
        for seg in segments:
            end = seg.end_sec if seg.end_sec > 0 else 1e12
            if seg.start_sec <= t_sec < end:
                return seg.character_id
        return default_char_id

    def _analyse_stream(self, stream, shape, det_size: int, tracker: FaceTracker,
                        out_q: queue.Queue, stop: threading.Event, failure: list) -> None:
        """Reader thread: decode → detect → track, a few frames ahead of the swapper."""
        def put(item) -> bool:
            while not stop.is_set():
                try:
                    out_q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        height, width = shape
        size = height * width * 3
        prev_small, index, last_face = None, 0, -10_000
        try:
            while not stop.is_set():
                raw = stream.read(size)
                if not raw or len(raw) < size:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
                small = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                cut = is_scene_cut(prev_small, small)
                prev_small = small
                # The slower close-up retry only runs right after a face went missing
                found = self.detect_faces(frame, det_size, thorough=cut or index == 0 or index - last_face <= 12)
                if found:
                    last_face = index
                if not put(AnalysedFrame(index, frame, tracker.update(index, frame, found, cut), cut)):
                    return
                index += 1
        except Exception as exc:  # reported by the render loop
            failure.append(exc)
        finally:
            put(None)

    def render_video_timeline(
        self,
        video_path: str,
        output_path: str,
        characters: Dict[str, CharacterProfile],
        segments: List[TimelineSegment],
        default_char_id: Optional[str],
        settings: RenderSettings,
        stop_event: threading.Event,
        progress_cb: Optional[Callable[[int, int, float, Optional[np.ndarray], str], None]] = None,
        rules: Optional[List[PersonRule]] = None,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
        audio_path: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Render the clip (or just start_sec..end_sec) in one pass.

        `audio_path` is a finished soundtrack for exactly that range, used instead of the source audio.
        """
        info = probe_video_info(video_path)
        width, height = int(info["width"]), int(info["height"])
        if width <= 0 or height <= 0:
            return False, "无法读取视频分辨率"
        rate = fc_media.output_rate(info["rate"], settings.cap_30fps)
        fps = float(rate)
        total_sec = float(info["duration"])
        clip_len = None
        if end_sec is not None:
            clip_len = max(1.0 / fps, (min(end_sec, total_sec) if total_sec > 0 else end_sec) - start_sec)
        est_total = max(1, int(round((clip_len if clip_len is not None else total_sec - start_sec) * fps)))

        # Preload models before spawning FFmpeg pipes so pipes don't idle/timeout
        self.get_analyser(settings.det_size)
        self.get_swapper()
        if settings.enhancer != "None":
            self.get_enhancer(settings.enhancer)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        temp_video = os.path.join(tempfile.gettempdir(), f"facecraft_{uuid.uuid4().hex[:8]}.mp4")
        hold = max(2, int(round(fps * 0.25)))
        look = LookAhead(radius=3 if fps < 40 else 5, hold_frames=hold, smooth=settings.temporal_smooth)
        tracker = FaceTracker(self.embed_face, [r.embedding for r in rules or []], hold_frames=hold)

        halt = threading.Event()  # stops the helper threads on cancel *and* on errors
        analysed: queue.Queue = queue.Queue(maxsize=4)
        encoded: queue.Queue = queue.Queue(maxsize=4)
        failure: list = []
        frame_idx = 0
        t0 = time.perf_counter()

        def _write(pipe) -> None:
            try:
                while True:
                    item = encoded.get()
                    if item is None:
                        return
                    pipe.write(memoryview(np.ascontiguousarray(item)).cast("B"))
            except Exception as exc:
                failure.append(exc)
                halt.set()

        with tempfile.TemporaryFile() as dec_log, tempfile.TemporaryFile() as enc_log:
            dec_proc = subprocess.Popen(
                fc_media.decode_command(video_path, info, rate, start_sec, clip_len),
                stdout=subprocess.PIPE, stderr=dec_log)
            enc_proc = subprocess.Popen(
                fc_media.encode_command(temp_video, width, height, rate),
                stdin=subprocess.PIPE, stderr=enc_log)
            reader = threading.Thread(target=self._analyse_stream, daemon=True, args=(
                dec_proc.stdout, (height, width), settings.det_size, tracker, analysed, halt, failure))
            writer = threading.Thread(target=_write, args=(enc_proc.stdin,), daemon=True)
            reader.start()
            writer.start()

            def _ready_frames():
                while not (stop_event.is_set() or halt.is_set()):
                    try:
                        item = analysed.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item is None:
                        yield from look.flush()
                        return
                    yield from look.push(item)

            try:
                for item in _ready_frames():
                    if stop_event.is_set() or halt.is_set():
                        break
                    targets = self.choose_targets(item.faces, start_sec + item.index / fps, characters,
                                                  segments, default_char_id, rules)
                    out_frame = item.frame
                    if targets:
                        out_frame = self.swap_frame(item.frame, None, settings, targets=targets)
                    while not halt.is_set():
                        try:
                            encoded.put(out_frame, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    frame_idx += 1
                    if progress_cb and (frame_idx == 1 or frame_idx % 3 == 0):
                        speed = frame_idx / max(time.perf_counter() - t0, 1e-3)
                        preview = out_frame if (frame_idx == 1 or frame_idx % 9 == 0) else None
                        names = "、".join(dict.fromkeys(c.name for _, c in targets)) or "原脸"
                        progress_cb(frame_idx, max(est_total, frame_idx), speed, preview, names)
            finally:
                aborted = stop_event.is_set() or halt.is_set()
                halt.set()
                if aborted:
                    enc_proc.kill()
                while writer.is_alive():
                    try:
                        encoded.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                writer.join(timeout=60)
                dec_proc.kill()
                reader.join(timeout=10)
                dec_proc.stdout.close()
                dec_proc.wait()
                try:
                    enc_proc.stdin.close()
                except OSError:
                    pass
                enc_proc.wait()
            enc_log.seek(0)
            dec_log.seek(0)
            details = (enc_log.read() or dec_log.read()).decode("utf-8", "replace").strip()[-300:]

        def _discard() -> None:
            if os.path.isfile(temp_video):
                os.remove(temp_video)

        if stop_event.is_set():
            _discard()
            return False, "已取消渲染"
        if failure:
            _discard()
            return False, f"渲染中断：{failure[0]} {details}".strip()
        if enc_proc.returncode != 0 or frame_idx == 0 or not os.path.isfile(temp_video):
            _discard()
            return False, f"视频编码失败 {details}".strip()

        note = ""
        if settings.keep_audio and info["audio_codecs"]:
            if (fc_media.mux_audio(temp_video, audio_path, output_path, {}) if audio_path
                    else fc_media.mux_audio(temp_video, video_path, output_path, info, start_sec, clip_len)):
                _discard()
            else:
                shutil.move(temp_video, output_path)
                note = "，但原声没能合进去"
        else:
            shutil.move(temp_video, output_path)
        total_s = time.perf_counter() - t0
        return True, f"导出完成（共 {frame_idx} 帧，耗时 {total_s:.1f} 秒）{note}"
