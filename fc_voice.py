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
MIN_SECONDS = 4.0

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


def _seconds(path: str) -> float:
    try:
        return float(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            stderr=subprocess.DEVNULL, timeout=20))
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def prepare_sample(source: str, target: str) -> str:
    """Level the recording, drop long pauses, keep the first 15 s. Returns a problem text or ''."""
    chain = ("loudnorm=I=-20:TP=-2,aresample=24000,"
             "silenceremove=start_periods=1:start_threshold=-45dB:stop_periods=-1:stop_duration=0.5:"
             "stop_silence=0.25:stop_threshold=-45dB")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    draft = target + ".tmp.wav"
    try:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-t", "90", "-i", source, "-vn", "-map", "0:a:0",
             "-ac", "1", "-af", chain, "-t", "15", "-ar", "24000", "-c:a", "pcm_s16le", draft],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        if result.returncode != 0:
            return "这个文件里没有能用的声音"
        length = _seconds(draft)
        if length < MIN_SECONDS:
            return f"说话的部分只有 {length:.0f} 秒，太短了，录 10 秒左右"
        os.replace(draft, target)
        return ""
    except (OSError, subprocess.SubprocessError):
        return "这段声音读不出来"
    finally:
        if os.path.isfile(draft):
            os.remove(draft)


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


def convert(video: str, spans: List[Span], output: str, start: float, duration: float,
            stop: threading.Event, progress: Callable[[float, str], None]) -> Tuple[bool, str]:
    """Write `output` (wav): the clip's sound with the voices in `spans` replaced."""
    if not available():
        return False, "变声组件没装好"
    with tempfile.TemporaryDirectory(prefix="facecraft_voice_") as folder:
        source, job_file = os.path.join(folder, "in.wav"), os.path.join(folder, "job.json")
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{start:.4f}", "-t", f"{duration:.4f}", "-i", video,
               "-map", "0:a:0", "-af", "aresample=44100:async=1:first_pts=0,apad", "-t", f"{duration:.4f}",
               "-ac", "2", "-c:a", "pcm_s16le", source]
        if subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
            return False, "读不出这段视频的声音"
        with open(job_file, "w", encoding="utf-8") as handle:
            json.dump({"input": source, "output": output, "models": MODELS, "spans": spans}, handle)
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
            last: dict = {}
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
        if stop.is_set():
            return False, "已取消渲染"
        if last.get("ok"):
            return (True, "") if last.get("spoken") else (True, "没听到有人说话，声音没有改")
        return False, f"变声没成功：{last.get('error', '进程意外退出')}"
