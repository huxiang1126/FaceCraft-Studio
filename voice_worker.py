"""Runs in the separate voice environment: replaces who is speaking, keeps music and timing.

python voice_worker.py job.json
job: {"input": wav 44.1 kHz stereo, "output": wav, "models": dir, "spans": [[start, end, voice wav], ...]}
or, to turn recordings into a target voice: {"prepare": [wav, ...], "output": voice wav, "models": dir}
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


def load_mix(path):
    import soundfile
    mix, sr = soundfile.read(path, dtype="float32", always_2d=True)
    assert sr == SR
    mix = mix.T
    return np.repeat(mix, 2, axis=0) if mix.shape[0] == 1 else mix


def split_voice(mix, models, device):
    import torch
    stems = os.path.join(models, "demucs", "955717e8-8726e21a.th")
    try:
        return separate(mix, stems, device)
    except (RuntimeError, NotImplementedError, TypeError):
        if device == "cpu":
            raise
        return separate(mix, stems, "cpu")
    finally:
        if device == "mps":
            torch.mps.empty_cache()


def prepare(job):
    """Recordings -> the cleanest 10 s as a prompt, plus a voice print averaged over everything that was said."""
    import librosa
    import soundfile
    import torch
    from pathlib import Path
    from chatterbox.vc import ChatterboxVC

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    notes, chunks, music = [], [], False
    for path in job["prepare"]:
        mix = load_mix(path)
        if float(np.abs(mix).max()) < 1e-3:
            continue
        voice, rest = split_voice(mix, job["models"], device)
        mono, clean, other = mix.mean(axis=0), voice.mean(axis=0), rest.mean(axis=0)
        found = speech_chunks(clean, SR, 10.0)
        if not found:
            continue
        spoken = np.concatenate([clean[int(a * SR):int(b * SR)] for a, b in found])
        behind = np.concatenate([other[int(a * SR):int(b * SR)] for a, b in found])
        ratio = 20 * np.log10((np.sqrt(np.mean(spoken ** 2)) + 1e-9) / (np.sqrt(np.mean(behind ** 2)) + 1e-9))
        use = clean if ratio < 26 else mono  # an already clean recording is better left alone
        music = music or ratio < 14
        if float(np.mean(np.abs(mono) > 0.985)) > 2e-4:
            notes.append("录得太响，有破音")
        for a, b in found:
            part = use[int(a * SR):int(b * SR)]
            hop = int(0.02 * SR)
            level = 20 * np.log10(np.sqrt(np.mean(part[:len(part) // hop * hop].reshape(-1, hop) ** 2, axis=1)) + 1e-6)
            chunks.append((part, float(np.percentile(level, 90) - np.percentile(level, 5)), float(np.mean(np.abs(part) > 0.985))))
    seconds = sum(len(c[0]) for c in chunks) / SR
    if seconds < 4.0:
        say(error=f"只听到 {seconds:.0f} 秒说话，太短了，录 10 秒以上")
        return
    if music:
        notes.append("里面有配乐或杂音，已经去掉了，换一段干净的会更像")
    if float(np.median([c[1] for c in chunks])) < 18:
        notes.append("环境有点吵")

    say(p=0.6, t="正在记住这个声音")
    vc = ChatterboxVC.from_local(Path(job["models"]) / "chatterbox", device)
    prints, weights = [], []
    for part, _, _ in chunks:
        heard = librosa.resample(part, orig_sr=SR, target_sr=S3_SR)
        for i in range(0, max(1, len(heard) - 2 * S3_SR), 4 * S3_SR):
            bit = heard[i:i + 6 * S3_SR]
            if len(bit) < 1.5 * S3_SR:
                continue
            with torch.inference_mode():
                v = vc.s3gen.speaker_encoder.inference(torch.from_numpy(bit).float().to(device)[None])
            prints.append(v.float().cpu().numpy()[0])
            weights.append(len(bit))
    order = list(range(len(chunks)))
    if len(prints) >= 2:
        unit = np.stack(prints) / np.linalg.norm(np.stack(prints), axis=1, keepdims=True)
        sims = unit @ unit.T
        if float(np.percentile(sims[np.triu_indices(len(unit), 1)], 10)) < 0.65:
            notes.append("好像不止一个人在说话，最好只留一个人")

    # the prompt: clean, lively chunks first until 10 seconds are full, joined with short pauses
    order.sort(key=lambda i: (chunks[i][2] > 1e-4, len(chunks[i][0]) < 2 * SR, -min(chunks[i][1], 45)))
    prompt, room = [], 10.0 * SR
    for i in order:
        part = chunks[i][0][:int(room)].copy()
        if len(part) < 0.8 * SR and prompt:
            continue
        fade = int(0.01 * SR)
        part[:fade] *= np.linspace(0, 1, fade)
        part[-fade:] *= np.linspace(1, 0, fade)
        prompt += [part, np.zeros(int(0.2 * SR), np.float32)]
        room -= len(part) + 0.2 * SR
        if room < 0.8 * SR:
            break
    prompt = np.concatenate(prompt[:-1])
    loud = np.sqrt(np.mean(prompt[np.abs(prompt) > 0.05 * np.abs(prompt).max()] ** 2))
    prompt = prompt * min(0.16 / max(float(loud), 1e-6), 0.95 / max(float(np.abs(prompt).max()), 1e-6))
    prompt = librosa.resample(prompt.astype(np.float32), orig_sr=SR, target_sr=vc.sr)[:10 * vc.sr]
    soundfile.write(job["output"], prompt, vc.sr, subtype="PCM_16")
    if prints:
        np.save(os.path.splitext(job["output"])[0] + ".npy", np.average(np.stack(prints), axis=0, weights=weights))
    say(ok=True, seconds=round(seconds, 1), notes=list(dict.fromkeys(notes)))


def main(job):
    import librosa
    import soundfile
    import torch
    from pathlib import Path
    from scipy.signal import butter, sosfiltfilt

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    mix = load_mix(job["input"])
    say(p=0.02, t="正在分开人声和配乐")
    voice, rest = split_voice(mix, job["models"], device)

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
    keep = np.ones(mix.shape[1], np.float32)  # how much of the old voice stays: all of it between sentences
    for a, b, _ in pieces:
        fade = min((b - a) // 2, int(0.012 * SR))
        keep[a:b] = 0.0
        keep[a:a + fade] = np.linspace(1, 0, fade, dtype=np.float32)
        keep[b - fade:b] = np.linspace(0, 1, fade, dtype=np.float32)
    out = rest + voice * keep
    # the model stops at 12 kHz; the hiss of s and sh above that belongs to nobody in particular
    air = sosfiltfilt(butter(6, 11500, "highpass", fs=SR, output="sos"), voice, axis=1).astype(np.float32)
    out += air * (1.0 - keep) * 0.8
    done, total = 0, sum(b - a for a, b, _ in pieces)
    current = None
    for a, b, sample in sorted(pieces, key=lambda p: (p[2], p[0])):
        if sample != current:
            vc.set_target_voice(sample)
            voice_print = os.path.splitext(sample)[0] + ".npy"
            if os.path.isfile(voice_print):
                mean = torch.from_numpy(np.load(voice_print)).float()[None]
                vc.ref_dict["embedding"] = mean.to(vc.ref_dict["embedding"])
            current = sample
        old = voice[:, a:b].mean(axis=0)
        heard = librosa.resample(old, orig_sr=SR, target_sr=S3_SR)
        size = max(int(np.ceil(len(heard) / 640)) * 640, S3_SR)  # whole 40 ms tokens, at least 1 s
        heard = np.pad(heard, (int(LEAD * S3_SR), size - len(heard)))
        with torch.inference_mode():
            tokens, _ = vc.s3gen.tokenizer(torch.from_numpy(heard).float().to(device)[None])
            torch.manual_seed(1000)  # the same input always sounds the same: what you preview is what you export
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
            task = json.load(handle)
        (prepare if "prepare" in task else main)(task)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        say(error=f"{type(exc).__name__}: {exc}"[:300])
        sys.exit(1)
