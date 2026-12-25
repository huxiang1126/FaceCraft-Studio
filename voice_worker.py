"""Runs in the separate voice environment: replaces who is speaking, keeps music and timing.

python voice_worker.py job.json
job: {"input": wav 44.1 kHz stereo, "output": wav, "models": dir, "spans": [[start, end, voice wav], ...]}
Prints one JSON object per line: {"p": 0-1, "t": text} while working, then {"ok": true, ...} or {"error": text}.
"""
import json
import os
import sys
import warnings

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")

import numpy as np

SR = 44100
S3_SR = 16000
MAX_CHUNK = 20.0  # seconds; the speech tokenizer is most reliable on short stretches
LEAD = 0.4  # seconds of silence in front of each stretch: the model fades in its first moments


def say(**fields):
    sys.__stdout__.write(json.dumps(fields, ensure_ascii=False) + "\n")
    sys.__stdout__.flush()


def speech_chunks(mono, sr, max_len=MAX_CHUNK):
    """Find where somebody speaks. Returns [(start, end)] in seconds, cut only inside pauses."""
    hop = int(sr * 0.02)
    count = len(mono) // hop
    if count == 0:
        return []
    rms = np.sqrt(np.mean(mono[:count * hop].reshape(count, hop) ** 2, axis=1) + 1e-12)
    level = 20 * np.log10(rms)
    top = float(np.percentile(level, 99))
    if top < -50:
        return []
    loud = np.flatnonzero(level > max(-52.0, top - 36.0))
    if len(loud) == 0:
        return []
    regions = []
    begin = prev = int(loud[0])
    for i in map(int, loud[1:]):
        if i - prev > 17:  # a pause of 0.34 s or more
            regions.append([begin, prev + 1])
            begin = i
        prev = i
    regions.append([begin, prev + 1])
    limit = int(max_len / 0.02)
    split = []
    for a, b in regions:  # nobody pauses for a long time: cut at the quietest moment
        while b - a > limit:
            lo, hi = a + limit // 2, a + limit
            cut = lo + int(np.argmin(level[lo:hi]))
            split.append([a, cut])
            a = cut
        split.append([a, b])
    merged = [split[0]]
    for a, b in split[1:]:  # longer stretches sound steadier than isolated words
        if a - merged[-1][1] < 50 and b - merged[-1][0] <= limit:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    total = len(mono) / sr
    out = []
    for i, (a, b) in enumerate(merged):  # breathe a little on both sides without overlapping
        left = merged[i - 1][1] if i else 0
        right = merged[i + 1][0] if i + 1 < len(merged) else count
        start = max(a - 6, (a + left) / 2 if i else 0)
        end = min(b + 8, (b + right) / 2 if i + 1 < len(merged) else count)
        out.append((max(0.0, start * 0.02), min(total, end * 0.02)))
    return out


def match_level(new, old):
    def loudness(x):
        x = np.abs(x)
        gate = x > 0.05 * (float(x.max()) if len(x) else 0.0)
        return float(np.sqrt(np.mean(x[gate] ** 2))) if gate.any() else 0.0
    a, b = loudness(new), loudness(old)
    return new * float(np.clip(b / a, 0.2, 5.0)) if a > 1e-5 and b > 1e-5 else new


def separate(mix, model_path, device):
    """Split into (voice, everything else). Works through long files in blocks to save memory."""
    import torch
    from demucs.apply import apply_model
    from demucs.states import load_model
    model = load_model(model_path).to(device).eval()
    index = model.sources.index("vocals")
    ref = mix.mean(axis=0)
    mean, std = float(ref.mean()), float(ref.std()) + 1e-8
    voice = np.zeros_like(mix)
    block, margin, total = 120 * SR, 2 * SR, mix.shape[1]
    for start in range(0, total, block):
        end = min(total, start + block)
        a, b = max(0, start - margin), min(total, end + margin)
        part = torch.from_numpy((mix[:, a:b] - mean) / std)[None]
        with torch.inference_mode():
            out = apply_model(model, part, device=device, shifts=0, split=True, overlap=0.25)[0, index]
        voice[:, start:end] = (out.cpu().numpy() * std)[:, start - a:start - a + end - start]
        say(p=0.05 + 0.3 * end / total, t="正在分开人声和配乐")
    return voice, mix - voice


def main(job):
    import librosa
    import soundfile
    import torch
    from pathlib import Path

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    mix, sr = soundfile.read(job["input"], dtype="float32", always_2d=True)
    assert sr == SR
    mix = mix.T
    if mix.shape[0] == 1:
        mix = np.repeat(mix, 2, axis=0)
    say(p=0.02, t="正在分开人声和配乐")
    stems = os.path.join(job["models"], "demucs", "955717e8-8726e21a.th")
    try:
        voice, rest = separate(mix, stems, device)
    except (RuntimeError, NotImplementedError, TypeError):
        if device == "cpu":
            raise
        voice, rest = separate(mix, stems, "cpu")
    if device == "mps":
        torch.mps.empty_cache()

    pieces = []
    for start, end, sample in job["spans"]:
        a, b = int(start * SR), min(mix.shape[1], int(round(end * SR)))
        for s, e in speech_chunks(voice[:, a:b].mean(axis=0), SR):
            pieces.append((a + int(s * SR), min(b, a + int(e * SR)), sample))
    if not pieces:
        say(ok=True, spoken=0.0)
        return

    say(p=0.37, t="正在换声音")
    from chatterbox.vc import ChatterboxVC
    vc = ChatterboxVC.from_local(Path(job["models"]) / "chatterbox", device)
    out = mix.copy()
    for start, end, _ in job["spans"]:  # inside a changed span the old voice is gone entirely
        a, b = int(start * SR), min(mix.shape[1], int(round(end * SR)))
        out[:, a:b] = rest[:, a:b]
    done, total = 0, sum(b - a for a, b, _ in pieces)
    current = None
    for a, b, sample in sorted(pieces, key=lambda p: (p[2], p[0])):
        if sample != current:
            vc.set_target_voice(sample)
            current = sample
        old = voice[:, a:b].mean(axis=0)
        heard = librosa.resample(old, orig_sr=SR, target_sr=S3_SR)
        size = max(int(np.ceil(len(heard) / 640)) * 640, S3_SR)  # whole 40 ms tokens, at least 1 s
        heard = np.pad(heard, (int(LEAD * S3_SR), size - len(heard)))
        with torch.inference_mode():
            tokens, _ = vc.s3gen.tokenizer(torch.from_numpy(heard).float().to(device)[None])
            wav, _ = vc.s3gen.inference(speech_tokens=tokens, ref_dict=vc.ref_dict)
        wav = vc.watermarker.apply_watermark(wav.squeeze(0).cpu().numpy(), sample_rate=vc.sr)
        new = librosa.resample(np.asarray(wav, np.float32), orig_sr=vc.sr, target_sr=SR)[int(LEAD * SR):]
        new = np.pad(new, (0, max(0, b - a - len(new))))[:b - a]
        new = match_level(new, old)
        fade = min(len(new) // 2, int(0.012 * SR))
        if fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            new[:fade] *= ramp
            new[-fade:] *= ramp[::-1]
        out[:, a:b] += new
        done += b - a
        say(p=0.4 + 0.58 * done / total, t="正在换声音")
    peak = float(np.abs(out).max())
    if peak > 0.99:
        out *= 0.99 / peak
    soundfile.write(job["output"], out.T, SR, subtype="PCM_16")
    say(ok=True, spoken=round(total / SR, 2), chunks=len(pieces), device=device)


if __name__ == "__main__":
    sys.stdout = sys.stderr  # libraries print progress bars; keep our channel clean
    try:
        with open(sys.argv[1], encoding="utf-8") as handle:
            main(json.load(handle))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        say(error=f"{type(exc).__name__}: {exc}"[:300])
        sys.exit(1)
