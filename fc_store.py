"""Remembers characters and settings between launches (on this Mac only)."""

from __future__ import annotations

import json
import os
import shutil
from typing import Dict, List, Optional

import numpy as np

import fc_voice
from engine import CharacterProfile, FaceCraftEngine, PhotoReport, imread_unicode, imwrite_unicode

DATA_DIR = os.environ.get("FACECRAFT_DATA_DIR") or os.path.expanduser(
    "~/Library/Application Support/FaceCraft Studio")
CHARACTERS_DIR = os.path.join(DATA_DIR, "characters")
SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")


def _write_json(path: str, value) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def voice_file(char_id: str) -> str:
    return os.path.join(CHARACTERS_DIR, char_id, "voice.wav")


def _existing_voice(char_id: str) -> Optional[str]:
    path = voice_file(char_id)
    return path if os.path.isfile(path) else None


def set_voice(char: CharacterProfile, source: Optional[str]) -> str:
    """Give a character a voice (None removes it). Returns a problem text or ''."""
    if source is None:
        if os.path.isfile(voice_file(char.id)):
            os.remove(voice_file(char.id))
        char.voice_path = None
        return ""
    problem = fc_voice.prepare_sample(source, voice_file(char.id))
    if not problem:
        char.voice_path = voice_file(char.id)
    return problem


def load_settings() -> Dict[str, object]:
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(value: Dict[str, object]) -> None:
    try:
        _write_json(SETTINGS_FILE, value)
    except OSError:
        pass


def character_from_reports(name: str, reports: List[PhotoReport],
                           char_id: Optional[str] = None) -> Optional[CharacterProfile]:
    """Build a character and keep private copies of its photos so moving the originals is harmless."""
    fused, thumb, embeddings, yaws = FaceCraftEngine.fuse_reports(reports)
    if fused is None:
        return None
    char = CharacterProfile(name=name, embedding=fused, thumb_bgr=thumb, ref_embeddings=embeddings, ref_yaws=yaws)
    if char_id:
        char.id = char_id
        char.voice_path = _existing_voice(char_id)
    folder = os.path.join(CHARACTERS_DIR, char.id)
    os.makedirs(folder, exist_ok=True)
    for report in reports:
        if not report.used:
            continue
        if os.path.dirname(os.path.abspath(report.path)) == folder:
            char.image_paths.append(report.path)
            continue
        ext = os.path.splitext(report.path)[1].lower() or ".jpg"
        number = 1
        while os.path.exists(os.path.join(folder, f"{number}{ext}")):
            number += 1
        target = os.path.join(folder, f"{number}{ext}")
        shutil.copyfile(report.path, target)
        char.image_paths.append(target)
    save_character(char)
    return char


def save_character(char: CharacterProfile) -> None:
    folder = os.path.join(CHARACTERS_DIR, char.id)
    os.makedirs(folder, exist_ok=True)
    np.savez(os.path.join(folder, "identity.npz"), embedding=char.embedding,
             refs=np.stack(char.ref_embeddings), yaws=np.array(char.ref_yaws, np.float32))
    if char.thumb_bgr is not None:
        imwrite_unicode(os.path.join(folder, "thumb.png"), char.thumb_bgr)
    _write_json(os.path.join(folder, "character.json"), {
        "name": char.name, "photos": [os.path.basename(p) for p in char.image_paths]})


def load_character(char_id: str) -> Optional[CharacterProfile]:
    folder = os.path.join(CHARACTERS_DIR, char_id)
    try:
        with open(os.path.join(folder, "character.json"), encoding="utf-8") as handle:
            meta = json.load(handle)
        with np.load(os.path.join(folder, "identity.npz")) as data:
            return CharacterProfile(
                id=char_id, name=meta["name"], embedding=data["embedding"],
                image_paths=[os.path.join(folder, p) for p in meta["photos"]],
                thumb_bgr=imread_unicode(os.path.join(folder, "thumb.png")),
                ref_embeddings=list(data["refs"]), ref_yaws=[float(y) for y in data["yaws"]],
                voice_path=_existing_voice(char_id))
    except (OSError, ValueError, KeyError):
        return None


def load_characters(order: List[str]) -> List[CharacterProfile]:
    if not os.path.isdir(CHARACTERS_DIR):
        return []
    found = [d for d in sorted(os.listdir(CHARACTERS_DIR)) if os.path.isdir(os.path.join(CHARACTERS_DIR, d))]
    found.sort(key=lambda d: order.index(d) if d in order else len(order))
    return [c for c in map(load_character, found) if c is not None]


def delete_character(char_id: str) -> None:
    """Removes only this app's copies; the user's original photos are never touched."""
    if char_id and os.path.basename(char_id) == char_id:
        shutil.rmtree(os.path.join(CHARACTERS_DIR, char_id), ignore_errors=True)
