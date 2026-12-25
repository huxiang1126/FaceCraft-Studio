"""Voice planning and speech finding, without loading any model."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fc_voice
import voice_worker
from engine import CharacterProfile, PersonRule, TimelineSegment


class Spans(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.people = {}
        for key in "ab":
            path = os.path.join(self.folder.name, key + ".wav")
            open(path, "wb").close()
            self.people[key] = CharacterProfile(id=key, name=key, voice_path=path)
        self.people["mute"] = CharacterProfile(id="mute", name="mute")

    def plan(self, segments, default="a", rules=(), start=0.0, end=10.0):
        spans = fc_voice.plan_spans(self.people, segments, default, list(rules), start, end)
        return [(round(a, 2), round(b, 2), os.path.basename(v)[0]) for a, b, v in spans]

    def test_whole_clip(self):
        self.assertEqual(self.plan([]), [(0, 10, "a")])
        self.assertEqual(self.plan([], default="mute"), [])
        self.assertEqual(self.plan([], default=None), [])

    def test_timeline_and_sample_window(self):
        parts = [TimelineSegment(0, 4, "a"), TimelineSegment(4, 6, "mute"), TimelineSegment(6, 0, "b")]
        self.assertEqual(self.plan(parts), [(0, 4, "a"), (6, 10, "b")])
        self.assertEqual(self.plan(parts, start=3, end=7), [(0, 1, "a"), (3, 4, "b")])

    def test_neighbours_with_one_voice_join(self):
        parts = [TimelineSegment(0, 4, "a"), TimelineSegment(4, 0, "a")]
        self.assertEqual(self.plan(parts), [(0, 10, "a")])

    def test_people_picked_by_hand(self):
        who = np.zeros(4, np.float32)
        one, two = PersonRule(who, "a"), PersonRule(who, "b")
        self.assertEqual(self.plan([], rules=[one]), [(0, 10, "a")])
        self.assertEqual(self.plan([], rules=[one, two]), [])
        self.assertEqual(self.plan([], rules=[one, PersonRule(who, "mute")]), [])
        self.assertEqual(self.plan([], rules=[one, PersonRule(who, None)]), [])
        self.assertEqual(self.plan([], default="b", rules=[PersonRule(who, follow_timeline=True)]), [(0, 10, "b")])


class Speech(unittest.TestCase):
    SR = 16000

    def tone(self, *spans, length=10.0):
        t = np.arange(int(length * self.SR)) / self.SR
        x = np.zeros_like(t)
        for a, b in spans:
            x[(t >= a) & (t < b)] = 0.3 * np.sin(2 * np.pi * 180 * t[(t >= a) & (t < b)])
        return x.astype(np.float32)

    def test_silence(self):
        self.assertEqual(voice_worker.speech_chunks(self.tone(), self.SR), [])

    def test_far_apart_sentences_stay_apart(self):
        found = voice_worker.speech_chunks(self.tone((1, 3), (6, 8)), self.SR)
        self.assertEqual(len(found), 2)
        for (a, b), (x, y) in zip(found, [(1, 3), (6, 8)]):
            self.assertTrue(x - 0.2 <= a <= x and y <= b <= y + 0.25, (a, b))

    def test_long_talk_is_cut_without_gaps_or_overlap(self):
        found = voice_worker.speech_chunks(self.tone((0.5, 58), length=60), self.SR)
        self.assertTrue(all(b - a <= 20.5 for a, b in found))
        self.assertTrue(all(abs(p[1] - n[0]) < 0.03 for p, n in zip(found, found[1:])), found)

    def test_level_match(self):
        a = self.tone((0, 10))
        self.assertAlmostEqual(float(np.abs(voice_worker.match_level(a * 0.3, a)).max()), 0.3, places=2)


if __name__ == "__main__":
    unittest.main()
