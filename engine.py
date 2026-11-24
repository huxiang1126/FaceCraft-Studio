"""FaceCraft Studio — High-Fidelity Face Swap Engine for Apple Silicon.

Key improvements over stock Deep-Live-Cam:
1. Multi-photo identity fusion (average & L2-normalize multiple reference angles).
2. Adaptive temporal keypoint smoothing (eliminates frame-to-frame face wobble).
3. Controllable LAB color/lighting transfer + enhancer blend weight (preserves likeness).
4. Single-pass multi-character timeline rendering (swap 3+ people in one render pass).
5. CoreML CPUAndGPU + persistent compile cache (0.13s load, zero ANE hang).
6. macOS VideoToolbox hardware H.264 encoding + smart 30fps cap + audio preservation.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import insightface
import numpy as np
import onnxruntime as ort
from insightface.utils import face_align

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
COREML_CACHE_DIR = os.path.join(DEFAULT_MODELS_DIR, ".coreml_cache")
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
class RenderSettings:
    enhancer: str = "GPEN-512"  # "None", "GPEN-512", "GFPGAN-1024"
    enhance_strength: float = 0.72  # 0.0-1.0 blend (preserves likeness vs sharpness)
    color_match: float = 0.40  # 0.0-1.0 spatial lighting + LAB color transfer
    mouth_mask: float = 0.0  # 0.0-1.0 preserve original mouth
    sharpness: float = 0.0  # 0.0-1.0 subtle unsharp mask
    temporal_smooth: bool = True  # adaptive keypoint smoothing
    adaptive_mask: bool = True  # 106-pt contour-adaptive face mask
    multiband_blend: bool = True  # 3-level Laplacian pyramid seamless blending
    identity_boost: bool = True  # post-enhancer lightweight identity re-injection
    cap_30fps: bool = True  # downsample >30fps sources to 30fps for 2x faster render
    det_size: int = 640  # 320 or 640
    keep_audio: bool = True
    opacity: float = 1.0  # 0.0-1.0 overall swap strength


def imread_unicode(path: str) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: str, img: np.ndarray) -> bool:
    try:
        ext = os.path.splitext(path)[1] or ".png"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False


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


def probe_video_info(video_path: str) -> Dict[str, float]:
    """Return width, height, fps, duration, frame_count via OpenCV + ffprobe."""
    info = {"width": 0, "height": 0, "fps": 30.0, "duration": 0.0, "frames": 0}
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps and fps > 0:
            info["fps"] = float(fps)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frames > 0:
            info["frames"] = frames
            info["duration"] = frames / info["fps"]
        cap.release()
    # Refine duration with ffprobe if available
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            text=True,
            timeout=5,
        ).strip()
        if out:
            dur = float(out)
            if dur > 0:
                info["duration"] = dur
                if info["frames"] <= 0:
                    info["frames"] = int(round(dur * info["fps"]))
    except Exception:
        pass
    return info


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


def _apply_lab_color_match(fake_bgr: np.ndarray, target_bgr: np.ndarray, strength: float) -> np.ndarray:
    """Spatial low-frequency illumination transfer (L) + inner-face chromaticity match (A/B)."""
    if strength <= 0.01:
        return fake_bgr
    try:
        src_lab = cv2.cvtColor(fake_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        tgt_lab = cv2.cvtColor(target_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        h, w = fake_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.36), int(h * 0.36)), 0, 0, 360, 255, -1)

        # 1. Spatial illumination transfer on L channel (preserves side-lighting / shadows)
        k = max(15, (int(min(h, w) * 0.25) | 1))
        sigma = max(6.0, min(h, w) * 0.095)
        src_L = src_lab[:, :, 0]
        tgt_L = tgt_lab[:, :, 0]
        src_L_low = cv2.GaussianBlur(src_L, (k, k), sigma)
        tgt_L_low = cv2.GaussianBlur(tgt_L, (k, k), sigma)
        # Keep high-frequency facial structure from swapped face, inherit spatial lighting gradient
        delta_L = np.clip(tgt_L_low - src_L_low, -28.0, 28.0)
        matched_L = np.clip(src_L + delta_L, 0.0, 100.0)

        # 2. Inner-face A/B chromaticity & skin tone match
        s_mean, s_std = cv2.meanStdDev(src_lab, mask=mask)
        t_mean, t_std = cv2.meanStdDev(tgt_lab, mask=mask)
        s_mean = s_mean.reshape((1, 1, 3))
        s_std = np.maximum(s_std.reshape((1, 1, 3)), 1e-4)
        t_mean = t_mean.reshape((1, 1, 3))
        t_std = np.maximum(t_std.reshape((1, 1, 3)), 1e-4)
        ratio = np.clip(t_std / s_std, 0.75, 1.30)
        matched_lab = (src_lab - s_mean) * ratio + t_mean
        matched_lab[:, :, 0] = matched_L

        blended_lab = src_lab * (1.0 - strength) + matched_lab * strength
        out_bgr = cv2.cvtColor(blended_lab.astype(np.float32), cv2.COLOR_LAB2BGR)
        return np.clip(out_bgr * 255.0, 0, 255).astype(np.uint8)
    except Exception:
        return fake_bgr


def _multiband_blend_roi(
    fake_crop: np.ndarray,
    tgt_crop: np.ndarray,
    alpha_u8: np.ndarray,
    levels: int = 3,
) -> np.ndarray:
    """3-level Laplacian pyramid multi-band blending on a tight face ROI.

    Low frequencies transition smoothly across the seam (no color halo), while
    high frequencies stay crisp on eyes, brows, nose, and lips.
    """
    h, w = fake_crop.shape[:2]
    if min(h, w) < 24:
        a3 = (alpha_u8.astype(np.float32) / 255.0)[:, :, None]
        return np.clip(fake_crop.astype(np.float32) * a3 + tgt_crop.astype(np.float32) * (1.0 - a3), 0, 255).astype(np.uint8)

    div = 1 << (levels - 1)
    pad_h = (div - (h % div)) % div
    pad_w = (div - (w % div)) % div
    if pad_h or pad_w:
        f_img = cv2.copyMakeBorder(fake_crop, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE).astype(np.float32)
        t_img = cv2.copyMakeBorder(tgt_crop, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE).astype(np.float32)
        m_img = cv2.copyMakeBorder(alpha_u8, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE).astype(np.float32) / 255.0
    else:
        f_img = fake_crop.astype(np.float32)
        t_img = tgt_crop.astype(np.float32)
        m_img = alpha_u8.astype(np.float32) / 255.0

    gp_f, gp_t, gp_m = [f_img], [t_img], [m_img]
    for _ in range(levels - 1):
        gp_f.append(cv2.pyrDown(gp_f[-1]))
        gp_t.append(cv2.pyrDown(gp_t[-1]))
        gp_m.append(cv2.pyrDown(gp_m[-1]))

    lp_f = [gp_f[-1]]
    lp_t = [gp_t[-1]]
    for i in range(levels - 1, 0, -1):
        size_wh = (gp_f[i - 1].shape[1], gp_f[i - 1].shape[0])
        lp_f.append(gp_f[i - 1] - cv2.pyrUp(gp_f[i], dstsize=size_wh))
        lp_t.append(gp_t[i - 1] - cv2.pyrUp(gp_t[i], dstsize=size_wh))

    # Blend coarsest level first, then reconstruct upward
    blended_levels = []
    for idx, (lf, lt) in enumerate(zip(lp_f, lp_t)):
        m = gp_m[levels - 1 - idx][:, :, None]
        blended_levels.append(lf * m + lt * (1.0 - m))

    out = blended_levels[0]
    for i in range(1, levels):
        size_wh = (blended_levels[i].shape[1], blended_levels[i].shape[0])
        out = cv2.pyrUp(out, dstsize=size_wh) + blended_levels[i]

    if pad_h or pad_w:
        out = out[:h, :w]
    return np.clip(out, 0, 255).astype(np.uint8)


class FaceCraftEngine:
    """Thread-safe face detection, multi-photo fusion, swapping, and enhancement engine."""

    def __init__(self, models_dir: str = DEFAULT_MODELS_DIR):
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._analysers: Dict[int, insightface.app.FaceAnalysis] = {}
        self._swapper = None
        self._enhancers: Dict[str, ort.InferenceSession] = {}
        self._soft_alpha_cache: Dict[int, np.ndarray] = {}
        self._enh_mask_cache: Dict[int, np.ndarray] = {}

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
                # buffalo_l (det_10g) has dynamic input shapes that fail under CoreML MLProgram
                # on non-square/320px webcam frames; CPUExecutionProvider is fast & rock-solid.
                fa = insightface.app.FaceAnalysis(
                    name="buffalo_l",
                    providers=["CPUExecutionProvider"],
                    allowed_modules=["detection", "recognition", "landmark_2d_106"],
                )
                fa.prepare(ctx_id=0, det_size=(det_size, det_size))
                self._analysers[det_size] = fa
            return self._analysers[det_size]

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

    def build_character_profile(
        self, image_paths: List[str]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[np.ndarray], List[float]]:
        """Extract embeddings + head yaw angles from 1 or more photos for pose-aware fusion."""
        fa = self.get_analyser(640)
        embeddings: List[np.ndarray] = []
        yaws: List[float] = []
        thumb: Optional[np.ndarray] = None
        for p in image_paths:
            img = imread_unicode(p)
            if img is None:
                continue
            bboxes, kpss = fa.det_model.detect(img, max_num=0, metric="default")
            if bboxes is None or bboxes.shape[0] == 0:
                continue
            areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
            best = int(np.argmax(areas))
            from insightface.app.common import Face
            face = Face(bbox=bboxes[best, :4], kps=kpss[best], det_score=bboxes[best, 4])
            rec = fa.models.get("recognition")
            if rec is not None:
                rec.get(img, face)
            if getattr(face, "normed_embedding", None) is not None:
                embeddings.append(face.normed_embedding.astype(np.float32))
                yaws.append(_estimate_yaw_from_kps(kpss[best]))
                if thumb is None:
                    h, w = img.shape[:2]
                    x1, y1, x2, y2 = bboxes[best, :4].astype(int)
                    pad_x = int((x2 - x1) * 0.25)
                    pad_y = int((y2 - y1) * 0.25)
                    x1 = max(0, x1 - pad_x)
                    y1 = max(0, y1 - pad_y)
                    x2 = min(w, x2 + pad_x)
                    y2 = min(h, y2 + pad_y)
                    thumb = img[y1:y2, x1:x2].copy()
        if not embeddings:
            return None, None, [], []
        fused = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(fused)
        if norm > 1e-6:
            fused = fused / norm
        return fused.astype(np.float32), thumb, embeddings, yaws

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
            mask = cv2.GaussianBlur(mask, (31, 31), 12)
            self._soft_alpha_cache[size] = mask
        return self._soft_alpha_cache[size]

    def _build_adaptive_face_mask(self, lmk_106: np.ndarray, M: np.ndarray, size: int) -> np.ndarray:
        """Build a 106-pt contour-adaptive soft mask in aligned crop space."""
        try:
            if lmk_106 is None or len(lmk_106) < 68:
                return self._get_soft_alpha(size)
            pts = (M[:, :2] @ lmk_106.astype(np.float32).T).T + M[:, 2]
            if not np.all(np.isfinite(pts)):
                return self._get_soft_alpha(size)
            # Slightly expand brow/forehead top points upward for natural hairline blending
            min_y = float(np.min(pts[:, 1]))
            max_y = float(np.max(pts[:, 1]))
            face_h = max(max_y - min_y, 20.0)
            top_mask = pts[:, 1] < (min_y + face_h * 0.22)
            pts_adj = pts.copy()
            pts_adj[top_mask, 1] -= face_h * 0.08

            hull = cv2.convexHull(pts_adj.astype(np.int32))
            poly_mask = np.zeros((size, size), dtype=np.uint8)
            cv2.fillConvexPoly(poly_mask, hull, 255)
            # Slight erosion keeps seam cleanly inside the real jawline/hair boundary
            erode_k = max(3, int(size * 0.03) | 1)
            poly_mask = cv2.erode(poly_mask, np.ones((erode_k, erode_k), np.uint8), iterations=1)
            blur_k = max(15, int(size * 0.17) | 1)
            poly_mask = cv2.GaussianBlur(poly_mask, (blur_k, blur_k), blur_k * 0.35)
            # Bound by a safe outer border so crop edges never show hard lines
            border = np.zeros((size, size), dtype=np.uint8)
            pad = max(4, int(size * 0.05))
            border[pad:size - pad, pad:size - pad] = 255
            border = cv2.GaussianBlur(border, (15, 15), 5)
            combined = (poly_mask.astype(np.float32) * (border.astype(np.float32) / 255.0))
            return np.clip(combined, 0, 255).astype(np.uint8)
        except Exception:
            return self._get_soft_alpha(size)

    def _get_enhancer_mask(self, size: int) -> np.ndarray:
        """Zoned enhancer weight mask: full clarity on skin, gentler (~78%) on eyes/nose to preserve identity."""
        if size not in self._enh_mask_cache:
            m = np.ones((size, size), dtype=np.float32)
            b = max(1, int(size * 0.08))
            ru = np.linspace(0.0, 1.0, b, dtype=np.float32)
            rd = np.linspace(1.0, 0.0, b, dtype=np.float32)
            m[:b, :] *= ru[:, None]
            m[-b:, :] *= rd[:, None]
            m[:, :b] *= ru[None, :]
            m[:, -b:] *= rd[None, :]
            # Attenuate enhancer strength slightly over core eye-nose identity zone
            id_zone = np.zeros((size, size), dtype=np.float32)
            cv2.ellipse(
                id_zone,
                (int(size * 0.50), int(size * 0.50)),
                (int(size * 0.24), int(size * 0.16)),
                0, 0, 360, 1.0, -1,
            )
            k = max(31, int(size * 0.15) | 1)
            id_zone = cv2.GaussianBlur(id_zone, (k, k), k * 0.35)
            m *= (1.0 - 0.22 * id_zone)
            self._enh_mask_cache[size] = np.clip(m * 255.0, 0, 255).astype(np.uint8)
        return self._enh_mask_cache[size]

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
        if enh.shape[0] != align_size:
            enh = cv2.resize(enh, (align_size, align_size), interpolation=cv2.INTER_LANCZOS4)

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
        mask_u8 = self._get_enhancer_mask(align_size)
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
        source_embedding: np.ndarray,
        settings: RenderSettings,
        smoother: Optional[TemporalKeypointSmoother] = None,
        character: Optional[CharacterProfile] = None,
    ) -> np.ndarray:
        """Swap the primary face in `frame` using `source_embedding` (or pose-aware `character`)."""
        if frame is None or (source_embedding is None and character is None):
            return frame

        fa = self.get_analyser(settings.det_size)
        swapper = self.get_swapper()

        bboxes, kpss = fa.det_model.detect(frame, max_num=0, metric="default")
        if bboxes is None or bboxes.shape[0] == 0:
            if smoother is not None:
                smoother.reset()
            return frame

        # Select the largest face (most reliable for single-speaker videos)
        areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        best = int(np.argmax(areas))
        raw_kps = kpss[best].astype(np.float32)
        kps = smoother.smooth(raw_kps) if (smoother is not None and settings.temporal_smooth) else raw_kps

        # Pose-aware multi-photo embedding routing when character has multiple reference angles
        active_emb = source_embedding
        if character is not None:
            frame_yaw = _estimate_yaw_from_kps(kps)
            resolved = character.resolve_embedding(frame_yaw)
            if resolved is not None:
                active_emb = resolved
        if active_emb is None:
            return frame

        # Align 128x128 face crop
        input_size = swapper.input_size[0]
        aimg, M = face_align.norm_crop2(frame, kps, input_size)

        # Compute 106-pt landmarks once if needed for adaptive face mask or mouth preservation
        face_obj = None
        if settings.adaptive_mask or settings.mouth_mask > 0.02:
            from insightface.app.common import Face
            face_obj = Face(bbox=bboxes[best, :4], kps=kps, det_score=bboxes[best, 4])
            lmk_model = fa.models.get("landmark_2d_106")
            if lmk_model is not None:
                lmk_model.get(frame, face_obj)

        # Run inswapper ONNX session
        latent = active_emb.reshape((1, -1))
        latent = np.dot(latent, swapper.emap)
        latent /= max(float(np.linalg.norm(latent)), 1e-6)
        bgr_fake = self._run_swapper_crop(swapper, aimg, latent)

        # Spatial illumination gradient + LAB chromaticity match
        if settings.color_match > 0.01:
            bgr_fake = _apply_lab_color_match(bgr_fake, aimg, settings.color_match)

        # Paste back onto frame using contour-adaptive mask + optional multi-band pyramid blend
        out = frame.copy()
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
        soft_alpha = (
            self._build_adaptive_face_mask(getattr(face_obj, "landmark_2d_106", None), M, input_size)
            if (settings.adaptive_mask and face_obj is not None)
            else self._get_soft_alpha(input_size)
        )
        if x2 > x1 and y2 > y1:
            IM_crop = IM.copy()
            IM_crop[0, 2] -= x1
            IM_crop[1, 2] -= y1
            cw, ch = x2 - x1, y2 - y1
            fake_crop = cv2.warpAffine(bgr_fake, IM_crop, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
            alpha_crop = cv2.warpAffine(soft_alpha, IM_crop, (cw, ch), borderValue=0)
            tgt_crop = out[y1:y2, x1:x2]
            if settings.multiband_blend:
                out[y1:y2, x1:x2] = _multiband_blend_roi(fake_crop, tgt_crop, alpha_crop, levels=3)
            else:
                a3 = cv2.merge([alpha_crop, alpha_crop, alpha_crop])
                inv_a3 = 255 - a3
                out[y1:y2, x1:x2] = cv2.add(
                    cv2.multiply(fake_crop, a3, scale=1.0 / 255.0),
                    cv2.multiply(tgt_crop, inv_a3, scale=1.0 / 255.0),
                )

        # Optional zoned face enhancer (preserves eye/nose identity while sharpening skin)
        if settings.enhancer != "None" and settings.enhance_strength > 0.01:
            out = self._enhance_face_blended(out, kps, settings.enhancer, settings.enhance_strength)

            # Optional lightweight identity re-injection to recover likeness smoothed by enhancer
            if settings.identity_boost and x2 > x1 and y2 > y1:
                aimg2, _ = face_align.norm_crop2(out, kps, input_size)
                bgr_fake2 = self._run_swapper_crop(swapper, aimg2, latent)
                if settings.color_match > 0.01:
                    bgr_fake2 = _apply_lab_color_match(bgr_fake2, aimg2, min(settings.color_match, 0.5))
                IM_crop = IM.copy()
                IM_crop[0, 2] -= x1
                IM_crop[1, 2] -= y1
                cw, ch = x2 - x1, y2 - y1
                # Focus re-injection gently (20%) on inner facial features
                core_mask = np.zeros((input_size, input_size), dtype=np.uint8)
                cv2.ellipse(
                    core_mask,
                    (input_size // 2, int(input_size * 0.48)),
                    (int(input_size * 0.30), int(input_size * 0.24)),
                    0, 0, 360, 255, -1,
                )
                core_mask = cv2.GaussianBlur(core_mask, (25, 25), 9)
                fake_crop2 = cv2.warpAffine(bgr_fake2, IM_crop, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
                alpha_core = cv2.warpAffine(core_mask, IM_crop, (cw, ch), borderValue=0).astype(np.float32) * (0.20 / 255.0)
                ac3 = alpha_core[:, :, None]
                roi_enh = out[y1:y2, x1:x2].astype(np.float32)
                out[y1:y2, x1:x2] = np.clip(fake_crop2.astype(np.float32) * ac3 + roi_enh * (1.0 - ac3), 0, 255).astype(np.uint8)

        # Optional mouth mask (reuses already-computed 106-pt landmarks)
        if settings.mouth_mask > 0.02 and face_obj is not None:
            out = self._apply_mouth_mask(out, frame, face_obj, settings.mouth_mask)

        # Optional subtle sharpening on face ROI
        if settings.sharpness > 0.05 and x2 > x1 and y2 > y1:
            roi = out[y1:y2, x1:x2]
            blur = cv2.GaussianBlur(roi, (0, 0), 1.5)
            out[y1:y2, x1:x2] = cv2.addWeighted(roi, 1.0 + settings.sharpness * 0.6, blur, -settings.sharpness * 0.6, 0)

        # Overall opacity blend
        if settings.opacity < 0.99:
            out = cv2.addWeighted(frame, 1.0 - settings.opacity, out, settings.opacity, 0)

        return out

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
    ) -> Tuple[bool, str]:
        """Single-pass video render with multi-character timeline & VideoToolbox hardware encode."""
        info = probe_video_info(video_path)
        width, height = int(info["width"]), int(info["height"])
        src_fps = float(info["fps"]) or 30.0
        duration = float(info["duration"])
        if width <= 0 or height <= 0:
            return False, "无法读取视频分辨率"

        out_fps = 30.0 if (settings.cap_30fps and src_fps > 31.0) else src_fps
        est_total = max(1, int(round(duration * out_fps))) if duration > 0 else max(1, int(info["frames"]))

        # Preload models before spawning FFmpeg pipes so pipes don't idle/timeout
        self.get_analyser(settings.det_size)
        self.get_swapper()
        if settings.enhancer != "None":
            self.get_enhancer(settings.enhancer)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        temp_video = os.path.join(
            tempfile.gettempdir(), f"facecraft_{uuid.uuid4().hex[:8]}.mp4"
        )

        # Decode pipe (applies fps filter cleanly if capping 60 -> 30fps)
        decode_cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", video_path]
        if out_fps < src_fps - 0.5:
            decode_cmd.extend(["-vf", f"fps={out_fps:.4f}"])
        decode_cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])

        # Hardware VideoToolbox encoder on Mac (fast, high quality), fallback to libx264
        def _start_encoder(use_vt: bool):
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{width}x{height}",
                "-pix_fmt", "bgr24",
                "-r", f"{out_fps:.4f}",
                "-i", "pipe:0",
            ]
            if use_vt and platform.system() == "Darwin":
                cmd.extend(["-c:v", "h264_videotoolbox", "-q:v", "72", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
            else:
                cmd.extend(["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
            cmd.append(temp_video)
            return subprocess.Popen(cmd, stdin=subprocess.PIPE)

        dec_proc = subprocess.Popen(decode_cmd, stdout=subprocess.PIPE)
        enc_proc = _start_encoder(use_vt=True)

        frame_bytes = width * height * 3
        smoother = TemporalKeypointSmoother()
        last_char_id = "__init__"
        frame_idx = 0
        t0 = time.perf_counter()

        try:
            while not stop_event.is_set():
                raw = dec_proc.stdout.read(frame_bytes)
                if not raw or len(raw) < frame_bytes:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
                t_sec = frame_idx / out_fps
                char_id = self.resolve_character_at_time(t_sec, segments, default_char_id)

                if char_id != last_char_id:
                    smoother.reset()
                    last_char_id = char_id

                char = characters.get(char_id) if char_id else None
                if char is not None and char.embedding is not None:
                    out_frame = self.swap_frame(frame, char.embedding, settings, smoother=smoother, character=char)
                    active_name = char.name
                else:
                    out_frame = frame
                    active_name = "原脸（不换脸）"

                enc_proc.stdin.write(out_frame.tobytes())
                frame_idx += 1

                if progress_cb and (frame_idx == 1 or frame_idx % 3 == 0):
                    elapsed = max(time.perf_counter() - t0, 1e-3)
                    fps_speed = frame_idx / elapsed
                    preview = out_frame if (frame_idx == 1 or frame_idx % 8 == 0) else None
                    progress_cb(frame_idx, max(est_total, frame_idx), fps_speed, preview, active_name)
        finally:
            try:
                if dec_proc.stdout:
                    dec_proc.stdout.close()
                dec_proc.terminate()
                dec_proc.wait(timeout=3)
            except Exception:
                pass
            try:
                if enc_proc.stdin:
                    enc_proc.stdin.close()
                enc_proc.wait(timeout=30)
            except Exception:
                pass

        if stop_event.is_set():
            if os.path.isfile(temp_video):
                os.remove(temp_video)
            return False, "已取消渲染"

        if not os.path.isfile(temp_video) or os.path.getsize(temp_video) == 0:
            return False, "视频编码失败（未生成有效输出）"

        # Mux original audio cleanly
        if settings.keep_audio:
            mux_cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", temp_video,
                "-i", video_path,
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-shortest",
                "-movflags", "+faststart",
                output_path,
            ]
            res = subprocess.run(mux_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode != 0 or not os.path.isfile(output_path):
                shutil.move(temp_video, output_path)
            else:
                try:
                    os.remove(temp_video)
                except OSError:
                    pass
        else:
            shutil.move(temp_video, output_path)

        total_s = time.perf_counter() - t0
        return True, f"导出完成（共 {frame_idx} 帧，耗时 {total_s:.1f} 秒）"
