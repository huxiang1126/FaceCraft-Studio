"""Voice side of the app: prepares voice samples and drives the separate voice process."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
from typing import Callable, Dict, List, Optional, Tuple

from engine import CharacterProfile, PersonRule, TimelineSegment

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get("FACECRAFT_VOICE_DIR") or os.path.join(os.path.dirname(HERE), "FaceCraftVoice")
PYTHON = os.path.join(HOME, "venv", "bin", "python")
MODELS = os.path.join(HOME, "models")
SAMPLES = os.path.join(HOME, "samples")
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".aac", ".flac", ".aiff", ".aif", ".caf", ".ogg")

Span = Tuple[float, float, str]


def available() -> bool:
    return os.access(PYTHON, os.X_OK) and all(os.path.isfile(os.path.join(MODELS, *p)) for p in (
        ("chatterbox", "s3gen.safetensors"), ("chatterbox", "conds.pt"), ("demucs", "955717e8-8726e21a.th")))


def builtin_samples() -> List[Tuple[str, str]]:
    """(label, path) of the voices that ship next to the models."""
    if not os.path.isdir(SAMPLES):
        return []
    return [(os.path.splitext(f)[0].replace("_", " "), os.path.join(SAMPLES, f))
            for f in sorted(os.listdir(SAMPLES)) if f.lower().endswith(AUDIO_EXTS) and not f.startswith(".")]


def store_original(source: str, target: str) -> bool:
    """Keep the recording as it was (first 2 minutes), so the voice can be rebuilt better later."""
    os.makedirs(os.path.dirname(target), exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", source, "-vn", "-map", "0:a:0", "-t", "120",
           "-ar", "44100", "-ac", "2", "-c:a", "flac", target]
    try:
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def prepare_sample(sources: List[str], target: str, stop: Optional[threading.Event] = None) -> Tuple[str, List[str]]:
    """Build a target voice from one or more recordings. Returns (problem or '', advice)."""
    draft = os.path.splitext(target)[0] + ".new.wav"
    draft_print, final_print = (os.path.splitext(p)[0] + ".npy" for p in (draft, target))
    with tempfile.TemporaryDirectory(prefix="facecraft_voice_") as folder:
        waves = []
        for i, source in enumerate(sources):
            wav = os.path.join(folder, f"{i}.wav")
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", source, "-ar", "44100", "-ac", "2",
                            "-c:a", "pcm_s16le", wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.isfile(wav):
                waves.append(wav)
        if not waves:
            return "这个文件里没有能用的声音", []
        try:
            last = _run_worker({"prepare": waves, "output": draft, "models": MODELS}, folder,
                               stop or threading.Event(), lambda *_: None)
            if not last.get("ok"):
                return str(last.get("error") or "这段声音整理不出来"), []
            os.replace(draft, target)
            if os.path.isfile(draft_print):
                os.replace(draft_print, final_print)
            elif os.path.isfile(final_print):
                os.remove(final_print)
            return "", list(last.get("notes", []))
        finally:
            for path in (draft, draft_print):
                if os.path.isfile(path):
                    os.remove(path)


def plan_spans(characters: Dict[str, CharacterProfile], segments: List[TimelineSegment],
               default_id: Optional[str], rules: List[PersonRule],
               start: float, end: float) -> List[Span]:
    """Whose voice when, in seconds from `start`. The voice follows the timeline.

    With people picked by hand nobody can tell who is speaking, so the voice only
    changes when everybody who was picked speaks with the same one.
    """
    def voice(char_id: Optional[str]) -> Optional[str]:
        char = characters.get(char_id) if char_id else None
        path = getattr(char, "voice_path", None)
        return path if path and os.path.isfile(path) else None

    parts = segments or [TimelineSegment(0.0, 0.0, default_id)]
    if rules and not any(r.follow_timeline for r in rules):
        voices = {voice(r.character_id) for r in rules}
        only = voices.pop() if len(voices) == 1 else None
        return [(0.0, end - start, only)] if only else []
    spans: List[Span] = []
    for i, part in enumerate(parts):
        a = max(start, part.start_sec if i else 0.0)
        b = min(end, parts[i + 1].start_sec if i + 1 < len(parts) else end)
        path = voice(part.character_id)
        if path and b - a > 0.05:
            if spans and spans[-1][2] == path and abs(spans[-1][1] - (a - start)) < 1e-3:
                spans[-1] = (spans[-1][0], b - start, path)
            else:
                spans.append((a - start, b - start, path))
    return spans


def _run_worker(job: dict, folder: str, stop: threading.Event, progress: Callable[[float, str], None]) -> dict:
    """Run one job in the voice environment; returns its last message."""
    job_file = os.path.join(folder, "job.json")
    with open(job_file, "w", encoding="utf-8") as handle:
        json.dump(job, handle)
    last: dict = {}
    with open(os.path.join(folder, "log.txt"), "w+", encoding="utf-8") as log:
        proc = subprocess.Popen([PYTHON, "-I", os.path.join(HERE, "voice_worker.py"), job_file],
                                stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8")
        finished = threading.Event()

        def _watch() -> None:
            while not finished.wait(0.2):
                if stop.is_set():
                    proc.kill()
                    return

        threading.Thread(target=_watch, daemon=True).start()
        try:
            for line in proc.stdout:
                try:
                    last = json.loads(line)
                except ValueError:
                    continue
                if "p" in last:
                    progress(float(last["p"]), str(last["t"]))
            proc.wait()
        finally:
            finished.set()
            if proc.poll() is None:
                proc.kill()
            proc.stdout.close()
    return last


def convert(video: str, spans: List[Span], output: str, start: float, duration: float,
            stop: threading.Event, progress: Callable[[float, str], None]) -> Tuple[bool, str]:
    """Write `output` (wav): the clip's sound with the voices in `spans` replaced."""
    if not available():
        return False, "变声组件没装好"
    with tempfile.TemporaryDirectory(prefix="facecraft_voice_") as folder:
        source = os.path.join(folder, "in.wav")
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{start:.4f}", "-t", f"{duration:.4f}", "-i", video,
               "-map", "0:a:0", "-af", "aresample=44100:async=1:first_pts=0,apad", "-t", f"{duration:.4f}",
               "-ac", "2", "-c:a", "pcm_s16le", source]
        if subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
            return False, "读不出这段视频的声音"
        last = _run_worker({"input": source, "output": output, "models": MODELS, "spans": spans},
                           folder, stop, progress)
        if stop.is_set():
            return False, "已取消渲染"
        if last.get("ok"):
            return (True, "") if last.get("spoken") else (True, "没听到有人说话，声音没有改")
        return False, f"变声没成功：{last.get('error', '进程意外退出')}"
