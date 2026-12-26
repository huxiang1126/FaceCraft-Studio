"""Background threads, so the window never freezes while models work."""

from __future__ import annotations

import os
import queue
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

import fc_media
import fc_store
import fc_voice
from engine import (
    CharacterProfile, FaceCraftEngine, PersonRule, RenderSettings, TemporalKeypointSmoother,
    TimelineSegment, imread_unicode, imwrite_unicode, probe_video_info,
)


@dataclass
class Media:
    path: str
    is_image: bool
    info: Dict[str, object]

    @property
    def duration(self) -> float:
        return 0.0 if self.is_image else float(self.info["duration"])

    @property
    def fps(self) -> float:
        return float(self.info["fps"])


@dataclass
class Plan:
    """Who becomes whom, with which settings. A snapshot that threads can read safely."""
    characters: Dict[str, CharacterProfile]
    segments: List[TimelineSegment]
    default_char_id: Optional[str]
    rules: List[PersonRule]
    settings: RenderSettings
    swap_voice: bool = False

    def copy(self) -> "Plan":
        return Plan(dict(self.characters), [replace(s) for s in self.segments], self.default_char_id,
                    [replace(r) for r in self.rules], replace(self.settings), self.swap_voice)


@dataclass
class PreviewRequest:
    media: Media
    sec: float
    plan: Plan
    swap: bool = True
    token: int = 0


@dataclass
class PreviewResult:
    token: int
    sec: float
    frame: np.ndarray
    faces: list = field(default_factory=list)    # FaceObs, largest first
    matches: list = field(default_factory=list)  # TrackedFace, same order
    swapped: Optional[np.ndarray] = None
    likeness: Optional[float] = None


class StudioWorker(QThread):
    """Previews (only the newest request matters) and photo reading (every request matters)."""
    frameReady = Signal(object)
    previewReady = Signal(object)
    photosReady = Signal(object, object)  # context, reports
    looksReady = Signal(object)  # {look key: face crop}
    failed = Signal(str)

    def __init__(self, engine: FaceCraftEngine):
        super().__init__()
        self.engine = engine
        self._wake = threading.Condition()
        self._preview: Optional[PreviewRequest] = None
        self._photos: deque = deque()
        self._quit = False
        self._cache_key = None
        self._cache_frame = None
        self._cache_faces: Optional[list] = None
        self.looks: Dict[str, RenderSettings] = {}  # shown as pictures to choose from
        self._looks_key = None

    def request_preview(self, request: PreviewRequest) -> None:
        with self._wake:
            self._preview = request
            self._wake.notify()

    def request_photos(self, context, paths: List[str]) -> None:
        with self._wake:
            self._photos.append((context, list(paths)))
            self._wake.notify()

    def quit_soon(self) -> None:
        with self._wake:
            self._quit = True
            self._wake.notify()

    def _superseded(self) -> bool:
        return self._preview is not None or self._quit

    def run(self) -> None:
        while True:
            with self._wake:
                while not (self._quit or self._photos or self._preview):
                    self._wake.wait()
                if self._quit:
                    return
                photos = self._photos.popleft() if self._photos else None
                request = None
                if photos is None:
                    request, self._preview = self._preview, None
            try:
                if photos is not None:
                    self.photosReady.emit(photos[0], self.engine.inspect_photos(photos[1]))
                else:
                    self._run_preview(request)
            except Exception as exc:
                self.failed.emit(f"处理失败：{exc}")

    def _run_preview(self, req: PreviewRequest) -> None:
        key = (req.media.path, round(req.sec, 3))
        if key != self._cache_key:
            frame = (imread_unicode(req.media.path) if req.media.is_image
                     else fc_media.grab_frame(req.media.path, req.media.info, req.sec))
            if frame is None:
                self.failed.emit("这一帧读不出来")
                return
            self._cache_key, self._cache_frame, self._cache_faces = key, frame, None
        frame = self._cache_frame
        self.frameReady.emit(PreviewResult(req.token, req.sec, frame))
        if not req.swap or self._superseded():
            return
        if self._cache_faces is None:
            self._cache_faces = self.engine.detect_faces(frame, req.plan.settings.det_size, thorough=True)
            self._cache_faces.sort(key=lambda f: f.area, reverse=True)
        faces, plan = self._cache_faces, req.plan
        matches = self.engine.identify(frame, faces, plan.rules)
        result = PreviewResult(req.token, req.sec, frame, faces, matches)
        targets = self.engine.choose_targets(matches, req.sec, plan.characters, plan.segments,
                                             plan.default_char_id, plan.rules)
        if targets and not self._superseded():
            result.swapped = self.engine.swap_frame(frame, None, plan.settings, targets=targets)
            if not self._superseded():
                result.likeness = self.engine.likeness(result.swapped, *targets[0])
        self.previewReady.emit(result)
        if targets and self.looks:
            self._run_looks(key, frame, *targets[0])

    def _run_looks(self, key, frame, kps, char) -> None:
        """The same face in every look. Only redone when the face or the character changes."""
        looks_key = (key, char.id, len(char.ref_embeddings), tuple(np.round(kps.ravel()).astype(int)))
        if looks_key == self._looks_key:
            return
        centre = kps.mean(axis=0)
        # eyes sit close together in profile, the distance down to the mouth does not shrink
        size = max(float(np.linalg.norm(kps[0] - kps[1])),
                   float(np.linalg.norm(kps[:2].mean(axis=0) - kps[3:].mean(axis=0))), 12.0)
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(centre[0] - size * 3)), max(0, int(centre[1] - size * 3))
        x2, y2 = min(w, int(centre[0] + size * 3)), min(h, int(centre[1] + size * 3))
        crop, local = frame[y1:y2, x1:x2], kps - np.array([x1, y1], dtype=kps.dtype)
        shown = {}
        for name, settings in self.looks.items():
            if self._superseded():
                return
            image = self.engine.swap_frame(crop, None, settings, targets=[(local, char)])
            cx, cy = local.mean(axis=0)
            r = size * 1.6
            shown[name] = image[max(0, int(cy - r)):int(cy + r), max(0, int(cx - r)):int(cx + r)].copy()
        self._looks_key = looks_key
        self.looksReady.emit(shown)


class StripWorker(QThread):
    """Thumbnails behind the timeline."""
    ready = Signal(str, object)
    wave = Signal(str, object)  # loudness 0..1, evenly spaced

    def __init__(self, media: Media, count: int = 16):
        super().__init__()
        self.media, self.count = media, count

    def run(self) -> None:
        w, h = int(self.media.info["width"]), int(self.media.info["height"])
        th = 120
        tw = max(2, int(round(w * th / max(h, 1) / 2)) * 2)
        images = []
        for i in range(self.count):
            if self.isInterruptionRequested():
                return
            at = self.media.duration * (i + 0.5) / self.count
            cmd = ["ffmpeg", "-loglevel", "error", "-nostdin", "-noaccurate_seek", "-ss", f"{at:.3f}",
                   "-i", self.media.path, "-map", "0:v:0", "-frames:v", "1", "-vf", f"scale={tw}:{th}",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
            try:
                raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20).stdout
            except (OSError, subprocess.SubprocessError):
                return
            if len(raw) == tw * th * 3:
                images.append(np.frombuffer(raw, np.uint8).reshape(th, tw, 3))
        self.ready.emit(self.media.path, images)
        if not self.media.info.get("audio_codecs"):
            return
        # 2 kHz mono is plenty for drawing, and an hour of it is only 14 MB
        cmd = ["ffmpeg", "-loglevel", "error", "-nostdin", "-i", self.media.path, "-map", "0:a:0", "-ac", "1",
               "-ar", "2000", "-f", "s16le", "pipe:1"]
        try:
            raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            return
        sound = np.abs(np.frombuffer(raw[:len(raw) // 2 * 2], np.int16).astype(np.float32))
        if self.isInterruptionRequested() or sound.size < 400:
            return
        peaks = np.array([part.max() for part in np.array_split(sound, 400)])
        self.wave.emit(self.media.path, peaks / max(float(peaks.max()), 1.0))


class RenderWorker(QThread):
    progress = Signal(int, int, float, object, str)
    done = Signal(bool, str, str)
    voiceProgress = Signal(float, str)

    def __init__(self, engine: FaceCraftEngine, media: Media, output_path: str, plan: Plan,
                 start_sec: float = 0.0, end_sec: Optional[float] = None):
        super().__init__()
        self.engine, self.media, self.output_path = engine, media, output_path
        self.plan, self.start_sec, self.end_sec = plan.copy(), start_sec, end_sec
        self.stop_event = threading.Event()

    def cancel(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        try:
            ok, message = self._render_image() if self.media.is_image else self._render_video()
        except Exception as exc:
            ok, message = False, f"渲染出错：{exc}"
        self.done.emit(ok, message, self.output_path if ok else "")

    def _render_image(self):
        frame = imread_unicode(self.media.path)
        if frame is None:
            return False, "图片打不开"
        plan = self.plan
        matches = self.engine.identify(frame, self.engine.detect_faces(frame, 640, thorough=True), plan.rules)
        targets = self.engine.choose_targets(matches, 0.0, plan.characters, [], plan.default_char_id, plan.rules)
        if not targets:
            return False, "图片里没有找到要换的脸"
        out = self.engine.swap_frame(frame, None, plan.settings, targets=targets)
        return (True, "图片已导出") if imwrite_unicode(self.output_path, out) else (False, "图片保存失败")

    def _render_video(self):
        plan, info = self.plan, self.media.info
        end = min(self.end_sec or self.media.duration, self.media.duration)
        spans = (fc_voice.plan_spans(plan.characters, plan.segments, plan.default_char_id, plan.rules,
                                     self.start_sec, end)
                 if plan.swap_voice and plan.settings.keep_audio and info.get("audio_codecs") else [])
        audio, note = None, ""
        try:
            if spans:  # the voice goes first: if it cannot work, say so before the long render
                audio = os.path.join(tempfile.gettempdir(), f"facecraft_voice_{uuid.uuid4().hex[:8]}.wav")
                ok, note = fc_voice.convert(self.media.path, spans, audio, self.start_sec, end - self.start_sec,
                                            self.stop_event, self.voiceProgress.emit)
                if not ok:
                    return False, note
                if not os.path.isfile(audio):
                    audio = None
            ok, message = self.engine.render_video_timeline(
                self.media.path, self.output_path, plan.characters, plan.segments, plan.default_char_id,
                plan.settings, self.stop_event, self.progress.emit, rules=plan.rules,
                start_sec=self.start_sec, end_sec=self.end_sec, audio_path=audio)
            return ok, f"{message}。{note}" if ok and note else message
        finally:
            if audio and os.path.isfile(audio):
                os.remove(audio)


class VoiceSampleWorker(QThread):
    """Cleans up a recording and attaches it to a character."""
    ready = Signal(str, str, list)  # character id, problem ('' = fine), advice

    def __init__(self, char: CharacterProfile, files: List[str], add: bool, throw_away: bool = False):
        super().__init__()
        self.char, self.files, self.add, self.throw_away = char, files, add, throw_away
        self.stop_event = threading.Event()

    def run(self) -> None:
        problem, notes = fc_store.set_voice(self.char, self.files, self.add, self.stop_event)
        if self.throw_away:  # a recording made in the app; its original now lives with the character
            for path in self.files:
                if os.path.isfile(path):
                    os.remove(path)
        self.ready.emit(self.char.id, problem, notes)


class VoicePreviewWorker(QThread):
    """Only the sound of a few seconds, without waiting for pictures."""
    ready = Signal(str, str)  # wav path or '', problem

    def __init__(self, path: str, spans, start: float, duration: float):
        super().__init__()
        self.path, self.spans, self.start_sec, self.duration = path, spans, start, duration
        self.stop_event = threading.Event()

    def run(self) -> None:
        out = os.path.join(tempfile.gettempdir(), f"facecraft_hear_{uuid.uuid4().hex[:8]}.wav")
        ok, note = fc_voice.convert(self.path, self.spans, out, self.start_sec, self.duration,
                                    self.stop_event, lambda *_: None)
        self.ready.emit(out if ok and os.path.isfile(out) else "", note)


class ProbeWorker(QThread):
    ready = Signal(object)

    def __init__(self, path: str, is_image: bool):
        super().__init__()
        self.path, self.is_image = path, is_image

    def run(self) -> None:
        if self.is_image:
            image = imread_unicode(self.path)
            h, w = image.shape[:2] if image is not None else (0, 0)
            info = {"width": w, "height": h, "fps": 0.0, "duration": 0.0}
        else:
            info = probe_video_info(self.path)
        self.ready.emit(Media(self.path, self.is_image, info))


class CameraWorker(QThread):
    """Live preview. Capturing, finding the face and swapping overlap, so the slowest step alone sets the pace.

    Recording keeps the untouched camera picture: the film is then swapped in full quality afterwards.
    """
    frameReady = Signal(object, float, float)  # image, fps, delay in ms
    error = Signal(str)
    snapped = Signal(str)          # path of the saved photo, '' = failed
    recorded = Signal(str, bool)   # path of the film ('' = failed), has sound

    def __init__(self, engine: FaceCraftEngine, camera_index: int):
        super().__init__()
        self.engine, self.camera_index = engine, camera_index
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._character: Optional[CharacterProfile] = None
        self._settings = RenderSettings(enhancer="None", det_size=320, color_match=0.25, texture=1.0)
        self._mirror = True
        self._snap: Optional[tuple] = None
        self._recorder: Optional[CameraRecorder] = None

    def configure(self, character: Optional[CharacterProfile], settings: RenderSettings, mirror: bool) -> None:
        with self._lock:
            self._character = character
            self._settings = replace(settings, det_size=320, mouth_mask=0.0, sharpness=0.0)
            self._mirror = mirror

    def snap(self, path: str, settings: RenderSettings) -> None:
        with self._lock:
            self._snap = (path, settings)

    def start_recording(self, path: str, sound: bool = True) -> None:
        with self._lock:
            if self._recorder is None:
                self._recorder = CameraRecorder(path, sound)

    def stop_recording(self) -> None:
        with self._lock:
            recorder, self._recorder = self._recorder, None
        if recorder is not None:
            self.recorded.emit(*recorder.finish())

    def stop(self) -> None:
        self.stop_event.set()

    @staticmethod
    def _replace(box: queue.Queue, item) -> None:
        """Keep only the newest item."""
        try:
            box.get_nowait()
        except queue.Empty:
            pass
        try:
            box.put_nowait(item)
        except queue.Full:
            pass

    def run(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error.emit("摄像头打不开。到「系统设置 → 隐私与安全性 → 摄像头」里允许后再试")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        captured: queue.Queue = queue.Queue(maxsize=1)
        located: queue.Queue = queue.Queue(maxsize=1)
        problem: List[str] = []

        def _capture() -> None:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue
                with self._lock:
                    recorder = self._recorder
                if recorder is not None:
                    recorder.write(frame)
                self._replace(captured, (time.perf_counter(), frame))

        def _locate() -> None:
            smoother, flipped = TemporalKeypointSmoother(min_alpha=0.55, max_alpha=0.95), None
            while not self.stop_event.is_set():
                try:
                    stamp, frame = captured.get(timeout=0.2)
                    with self._lock:
                        character, mirror, careful = self._character, self._mirror, self._settings.occlusion
                    if mirror != flipped:
                        smoother.reset()
                        flipped = mirror
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    kps = seen = None
                    if character is not None:
                        faces = self.engine.detect_faces(frame, 320)
                        if faces:
                            kps = smoother.smooth(faces[0].kps)
                            if careful:  # done here, while the previous picture is being swapped
                                seen = [self.engine.visible_face(frame, kps)]
                        else:
                            smoother.reset()
                    self._replace(located, (stamp, frame, kps, seen))
                except queue.Empty:
                    continue
                except Exception as exc:
                    problem.append(str(exc))
                    return

        helpers = [threading.Thread(target=f, daemon=True) for f in (_capture, _locate)]
        for helper in helpers:
            helper.start()
        fps, last = 0.0, time.perf_counter()
        try:
            while not self.stop_event.is_set():
                if problem:
                    raise RuntimeError(problem[0])
                try:
                    stamp, frame, kps, seen = located.get(timeout=0.2)
                except queue.Empty:
                    continue
                with self._lock:
                    character, settings, snap, self._snap = self._character, self._settings, self._snap, None
                targets = [(kps, character)] if character is not None and kps is not None else []
                shown = self.engine.swap_frame(frame, None, settings, targets=targets, seen=seen) if targets else frame
                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now - last, 1e-3) if fps else 1.0 / max(now - last, 1e-3)
                last = now
                self.frameReady.emit(shown, fps, (now - stamp) * 1000.0)
                if snap is not None:
                    best = self.engine.swap_frame(frame, None, snap[1], targets=targets) if targets else frame
                    self.snapped.emit(snap[0] if imwrite_unicode(snap[0], best) else "")
                    last = time.perf_counter()
        except Exception as exc:
            self.error.emit(f"实时换脸出错：{exc}")
        finally:
            self.stop_event.set()
            for helper in helpers:
                helper.join(timeout=2)
            self.stop_recording()
            cap.release()


class CameraRecorder:
    """Untouched camera picture plus microphone, timed by the clock because cameras are never exactly 30 fps."""
    SOUND = ["-f", "avfoundation", "-i", ":default"]

    def __init__(self, path: str, sound: bool):
        self.path, self.sound = path, sound
        self._process: Optional[subprocess.Popen] = None
        self._frames: queue.Queue = queue.Queue(maxsize=90)
        self._thread: Optional[threading.Thread] = None
        self._written = 0

    def _open(self, shape) -> None:
        h, w = shape[:2]
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-nostats", "-use_wallclock_as_timestamps", "1",
               "-thread_queue_size", "256", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "30",
               "-i", "pipe:0"]
        if self.sound:
            cmd += ["-thread_queue_size", "1024", *self.SOUND, "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-map", "0:v:0", *(["-map", "1:a:0"] if self.sound else []), "-fps_mode", "vfr",
                "-c:v", "h264_videotoolbox", "-b:v", "16M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.path]
        self._process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def write(self, frame: np.ndarray) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._pump, daemon=True)
            self._thread.start()
        try:
            self._frames.put_nowait(frame)
        except queue.Full:
            pass  # a lost frame is better than a frozen preview

    def _pump(self) -> None:
        while True:
            frame = self._frames.get()
            if frame is None:
                return
            try:
                if self._process is None:
                    self._open(frame.shape)
                self._process.stdin.write(frame.tobytes())
                self._written += 1
            except (OSError, ValueError):
                if not self.sound:
                    return
                # no microphone permission: carry on without sound instead of losing the take
                self._process.wait()
                self._process, self.sound, self._written = None, False, 0

    def finish(self):
        if self._thread is None:
            return "", False
        self._frames.put(None)
        self._thread.join(timeout=10)
        try:
            self._process.stdin.close()
            self._process.wait(timeout=15)
        except (AttributeError, OSError, subprocess.SubprocessError):
            if self._process is not None:
                self._process.kill()
            return "", False
        good = self._process.returncode == 0 and self._written > 0 and os.path.isfile(self.path)
        return (self.path if good else ""), self.sound
