"""Face tracking and look-ahead smoothing for offline renders.

The webcam can only smooth with past frames, which always lags. A file render can look a few
frames ahead, so landmarks are smoothed with a centred window (no lag, no floating) and short
detector drop-outs are bridged instead of flashing the original face.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Sequence

import cv2
import numpy as np


@dataclass
class FaceObs:
    """One detected face in one frame."""
    bbox: np.ndarray
    kps: np.ndarray
    score: float = 1.0
    embedding: Optional[np.ndarray] = None

    @property
    def area(self) -> float:
        return float((self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1]))


@dataclass
class TrackedFace:
    track_id: int
    bbox: np.ndarray
    kps: np.ndarray
    rule: int = -1        # index into the person rules, -1 = nobody in particular
    primary: bool = False  # the one face that is swapped when there are no rules


@dataclass
class _Track:
    id: int
    bbox: np.ndarray
    kps: np.ndarray
    last_seen: int
    rule: int = -1
    rule_score: float = 0.0
    checked_at: int = -10_000


@dataclass
class AnalysedFrame:
    index: int
    frame: np.ndarray
    faces: List[TrackedFace]
    cut: bool


def is_scene_cut(prev_small: Optional[np.ndarray], small: np.ndarray, threshold: float = 30.0) -> bool:
    return prev_small is not None and float(np.mean(cv2.absdiff(prev_small, small))) > threshold


class FaceTracker:
    """Keeps following the same person instead of whichever face is largest right now.

    `embed(frame, face)` returns an L2-normalised identity vector; it is the slow part, so it
    only runs when a new face shows up, when an answer is still unclear, or occasionally while
    several people share the frame (they may cross).
    """

    MATCH_THRESHOLD = 0.32

    def __init__(self, embed: Callable[[np.ndarray, FaceObs], Optional[np.ndarray]],
                 rule_embeddings: Sequence[np.ndarray] = (), hold_frames: int = 8):
        self.embed = embed
        self.rules = [np.asarray(e, dtype=np.float32) for e in rule_embeddings]
        self.hold = max(1, hold_frames)
        self._tracks: Dict[int, _Track] = {}
        self._next_id = 1
        self._primary_id: Optional[int] = None
        self._primary_embedding: Optional[np.ndarray] = None

    def update(self, index: int, frame: np.ndarray, detections: List[FaceObs], cut: bool) -> List[TrackedFace]:
        if cut:
            self._tracks.clear()
            self._primary_id = None
        self._tracks = {k: t for k, t in self._tracks.items() if index - t.last_seen <= self.hold}
        pairs = self._associate(index, detections)
        if self.rules:
            self._resolve_rules(index, frame, pairs)
        else:
            self._resolve_primary(frame, pairs)
        return [TrackedFace(t.id, obs.bbox, obs.kps, t.rule, t.id == self._primary_id) for obs, t in pairs]

    def _associate(self, index: int, detections: List[FaceObs]):
        candidates = []
        for di, obs in enumerate(detections):
            centre = (obs.bbox[:2] + obs.bbox[2:]) * 0.5
            height = max(float(obs.bbox[3] - obs.bbox[1]), 1.0)
            for track in self._tracks.values():
                other = (track.bbox[:2] + track.bbox[2:]) * 0.5
                other_h = max(float(track.bbox[3] - track.bbox[1]), 1.0)
                distance = float(np.linalg.norm(centre - other)) / max(height, other_h)
                ratio = height / other_h
                if distance < 0.6 and 0.55 < ratio < 1.8:
                    candidates.append((distance + abs(np.log(ratio)) * 0.3, di, track.id))
        used_d, used_t, chosen = set(), set(), {}
        for _, di, tid in sorted(candidates):
            if di not in used_d and tid not in used_t:
                used_d.add(di)
                used_t.add(tid)
                chosen[di] = self._tracks[tid]
        pairs = []
        for di, obs in enumerate(detections):
            track = chosen.get(di)
            if track is None:
                track = _Track(self._next_id, obs.bbox, obs.kps, index)
                self._tracks[track.id] = track
                self._next_id += 1
            track.bbox, track.kps, track.last_seen = obs.bbox, obs.kps, index
            pairs.append((obs, track))
        return pairs

    def _resolve_rules(self, index: int, frame: np.ndarray, pairs) -> None:
        for obs, track in pairs:
            wait = 8 if track.rule < 0 else (24 if len(pairs) > 1 else 10_000)
            if index - track.checked_at < wait:
                continue
            track.checked_at = index
            vector = self.embed(frame, obs)
            if vector is None:
                continue
            scores = [float(vector @ rule) for rule in self.rules]
            best = int(np.argmax(scores))
            if scores[best] >= self.MATCH_THRESHOLD:
                track.rule, track.rule_score = best, scores[best]
            elif scores[best] < 0.15:
                track.rule, track.rule_score = -1, 0.0
            # in between: blurry or turned away, keep the previous answer
        # One person cannot be in the frame twice: the better match keeps the rule
        owner: Dict[int, _Track] = {}
        for _, track in pairs:
            if track.rule < 0:
                continue
            rival = owner.get(track.rule)
            if rival is None:
                owner[track.rule] = track
                continue
            loser = rival if track.rule_score > rival.rule_score else track
            owner[track.rule] = track if loser is rival else rival
            loser.rule, loser.rule_score = -1, 0.0

    def _resolve_primary(self, frame: np.ndarray, pairs) -> None:
        if not pairs:
            return
        locked = next(((o, t) for o, t in pairs if t.id == self._primary_id), None)
        if locked is None:
            if self._primary_id in self._tracks:
                return  # briefly missed; the gap is bridged, do not jump to somebody else
            locked = max(pairs, key=lambda p: p[0].area)
            if len(pairs) > 1 and self._primary_embedding is not None:
                scored = []
                for obs, track in pairs:
                    vector = self.embed(frame, obs)
                    if vector is not None:
                        scored.append((float(vector @ self._primary_embedding), obs, track))
                best = max(scored, key=lambda s: s[0], default=None)
                if best is not None and best[0] >= self.MATCH_THRESHOLD:
                    locked = (best[1], best[2])
            self._primary_id = locked[1].id
        if self._primary_embedding is None and len(pairs) > 1:
            self._primary_embedding = self.embed(frame, locked[0])


def smooth_landmarks(offsets: np.ndarray, points: np.ndarray, current: np.ndarray,
                     sigma: float = 1.6) -> np.ndarray:
    """Local linear fit through neighbouring frames, evaluated at the current frame.

    Neighbours that have really moved get little weight, so only detector jitter is removed.
    """
    eye = max(float(np.linalg.norm(current[0] - current[1])), 8.0)
    moved = np.mean(np.linalg.norm(points - current[None], axis=2), axis=1) / eye
    w = np.exp(-(offsets ** 2) / (2 * sigma ** 2)) * np.exp(-((moved / 0.10) ** 2))
    s0, s1, s2 = float(w.sum()), float((w * offsets).sum()), float((w * offsets ** 2).sum())
    flat = points.reshape(len(points), -1)
    wy = (w[:, None] * flat).sum(0)
    det = s0 * s2 - s1 * s1
    if det < 1e-3 * max(s0 * s0, 1e-9):
        fit = wy / max(s0, 1e-9)
    else:
        fit = (s2 * wy - s1 * (w[:, None] * offsets[:, None] * flat).sum(0)) / det
    return fit.reshape(current.shape).astype(np.float32)


MAX_BRIDGE = 3  # detector slips last a frame or two; longer means the face really is covered


class LookAhead:
    """Delays frames by a few steps so each one can be finished knowing what comes next."""

    def __init__(self, radius: int = 3, hold_frames: int = 8, smooth: bool = True):
        self.radius, self.hold, self.smooth = radius, max(1, hold_frames), smooth
        self.span = max(self.radius, self.hold)
        self._future: Deque[AnalysedFrame] = deque()
        self._past: Deque[AnalysedFrame] = deque(maxlen=self.span)

    def push(self, item: AnalysedFrame):
        self._future.append(item)
        if len(self._future) > self.span:
            yield self._finish()

    def flush(self):
        while self._future:
            yield self._finish()

    def _finish(self):
        item = self._future.popleft()
        past, future = [], []
        cut = item.cut
        for other in reversed(self._past):
            if cut:
                break
            past.append(other)
            cut = other.cut
        for other in self._future:
            if other.cut:
                break
            future.append(other)
        faces = [self._smooth_face(item, f, past, future) if self.smooth else f for f in item.faces]
        faces += self._bridge(item, past, future)
        # `past` only needs the landmarks; dropping the pixels keeps 4K renders light
        self._past.append(AnalysedFrame(item.index, item.frame[:0], item.faces, item.cut))
        return AnalysedFrame(item.index, item.frame, faces, item.cut)

    @staticmethod
    def _find(entry: AnalysedFrame, track_id: int) -> Optional[TrackedFace]:
        return next((f for f in entry.faces if f.track_id == track_id), None)

    def _smooth_face(self, item, face, past, future) -> TrackedFace:
        offsets, points = [0.0], [face.kps]
        for side in (past[: self.radius], future[: self.radius]):
            for other in side:
                match = self._find(other, face.track_id)
                if match is None:
                    break
                offsets.append(float(other.index - item.index))
                points.append(match.kps)
        if len(points) < 3:
            return face
        kps = smooth_landmarks(np.array(offsets, np.float32), np.stack(points).astype(np.float32),
                               face.kps.astype(np.float32))
        return TrackedFace(face.track_id, face.bbox, kps, face.rule, face.primary)

    def _bridge(self, item, past, future) -> List[TrackedFace]:
        """Fill a short gap when the same face is seen both before and after it."""
        here = {f.track_id for f in item.faces}
        filled = []
        for back in past:
            for before in back.faces:
                if before.track_id in here:
                    continue
                here.add(before.track_id)  # nearest past sighting wins
                ahead = next((e for e in future if self._find(e, before.track_id)), None)
                if ahead is None or ahead.index - back.index > min(self.hold, MAX_BRIDGE) + 1:
                    continue
                after = self._find(ahead, before.track_id)
                eye = max(float(np.linalg.norm(before.kps[0] - before.kps[1])), 8.0)
                travel = float(np.mean(np.linalg.norm(after.kps - before.kps, axis=1))) / eye
                if travel > 1.2:
                    continue
                t = (item.index - back.index) / (ahead.index - back.index)
                filled.append(TrackedFace(
                    before.track_id, before.bbox * (1 - t) + after.bbox * t,
                    (before.kps * (1 - t) + after.kps * t).astype(np.float32), after.rule, after.primary))
        return filled
