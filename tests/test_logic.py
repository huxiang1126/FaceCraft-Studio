"""Fast checks without any model: python -m unittest discover tests"""
import os
import sys
import unittest
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fc_media
from fc_tracking import AnalysedFrame, FaceObs, FaceTracker, LookAhead, TrackedFace, smooth_landmarks

SHAPE = np.array([[-20, -15], [20, -15], [0, 5], [-15, 25], [15, 25]], np.float32)
BLANK = np.zeros((4, 4, 3), np.uint8)


def face(x, y=200.0, scale=1.0, who=None):
    centre = np.array([x, y], np.float32)
    half = np.array([45, 60], np.float32) * scale
    return FaceObs(np.concatenate([centre - half, centre + half]), SHAPE * scale + centre, embedding=who)


def person(i):
    v = np.zeros(8, np.float32)
    v[i] = 1
    return v


def embed(_frame, obs):
    return obs.embedding


class Tracking(unittest.TestCase):
    def test_primary_stays_when_someone_bigger_walks_in(self):
        tracker = FaceTracker(embed)
        first = tracker.update(0, BLANK, [face(200, who=person(0))], True)[0].track_id
        faces = tracker.update(1, BLANK, [face(600, scale=1.6, who=person(1)), face(202, who=person(0))], False)
        self.assertEqual([f.track_id for f in faces if f.primary], [first])

    def test_primary_found_again_after_cut(self):
        tracker = FaceTracker(embed)
        two = [face(200, who=person(0)), face(600, scale=0.8, who=person(1))]
        tracker.update(0, BLANK, two, True)
        faces = tracker.update(1, BLANK, [face(300, scale=2, who=person(1)), face(700, who=person(0))], True)
        self.assertAlmostEqual(next(f for f in faces if f.primary).kps[:, 0].mean(), 700, delta=1)

    def test_rules_follow_people_and_ignore_strangers(self):
        tracker = FaceTracker(embed, [person(0), person(1)])
        faces = tracker.update(0, BLANK, [face(100, who=person(1)), face(400, who=person(0)), face(700, who=person(2))], True)
        self.assertEqual([f.rule for f in faces], [1, 0, -1])

    def test_one_rule_never_paints_two_faces(self):
        tracker = FaceTracker(embed, [person(0)])
        near = person(0) * 0.6 + person(3) * 0.8
        faces = tracker.update(0, BLANK, [face(100, who=near), face(500, who=person(0))], True)
        self.assertEqual([f.rule for f in faces], [-1, 0])


class Smoothing(unittest.TestCase):
    @staticmethod
    def run_look(entries, **kw):
        look, out = LookAhead(**kw), []
        for entry in entries:
            out += list(look.push(entry))
        return out + list(look.flush())

    @staticmethod
    def entry(i, x, cut=False, seen=True):
        faces = [TrackedFace(1, face(x).bbox, face(x).kps, primary=True)] if seen else []
        return AnalysedFrame(i, BLANK, faces, cut)

    def test_keeps_every_frame_in_order(self):
        out = self.run_look([self.entry(i, 100) for i in range(30)])
        self.assertEqual([f.index for f in out], list(range(30)))

    def test_removes_jitter(self):
        noise = np.random.default_rng(1).normal(0, 0.8, 80)
        out = self.run_look([self.entry(i, 100 + n) for i, n in enumerate(noise)])
        self.assertLess(np.std([f.faces[0].kps[2, 0] for f in out]), np.std(noise) * 0.65)

    def test_no_lag_on_steady_motion(self):
        out = self.run_look([self.entry(i, 100 + 3 * i) for i in range(40)])
        self.assertLess(max(abs(f.faces[0].kps[2, 0] - (100 + 3 * f.index)) for f in out), 0.05)

    def test_short_gap_is_bridged_long_gap_is_not(self):
        short = self.run_look([self.entry(i, 100 + i, seen=not 10 <= i < 13) for i in range(30)])
        self.assertTrue(all(f.faces for f in short))
        self.assertAlmostEqual(short[11].faces[0].kps[2, 0], 111, delta=0.5)
        long = self.run_look([self.entry(i, 100, seen=not 8 <= i < 22) for i in range(30)])
        self.assertFalse(any(f.faces for f in long[8:22]))

    def test_nothing_crosses_a_cut(self):
        out = self.run_look([self.entry(i, 100 if i < 10 else 130, cut=i == 10) for i in range(20)])
        self.assertAlmostEqual(out[9].faces[0].kps[2, 0], 100, delta=0.01)
        self.assertAlmostEqual(out[10].faces[0].kps[2, 0], 130, delta=0.01)

    def test_fast_motion_is_left_alone(self):
        pts = np.stack([SHAPE, SHAPE + 60, SHAPE - 60])
        np.testing.assert_allclose(smooth_landmarks(np.array([0., 1, -1], np.float32), pts, SHAPE), SHAPE, atol=0.01)


class Media(unittest.TestCase):
    def test_rates(self):
        pick = lambda a, r: fc_media._nominal_rate(Fraction(a), Fraction(r))
        self.assertEqual(pick("24000/1001", "24000/1001"), (Fraction(24000, 1001), False))
        self.assertEqual(pick("15", "15"), (Fraction(15), False))
        self.assertEqual(pick("28.4", "120"), (Fraction(30000, 1001), True))
        self.assertEqual(fc_media.output_rate(Fraction(60000, 1001), True), Fraction(30000, 1001))
        self.assertEqual(fc_media.output_rate(Fraction(120), True), Fraction(30))
        self.assertEqual(fc_media.output_rate(Fraction(60), False), Fraction(60))

    def test_hdr_curve_is_sane(self):
        grey = np.repeat(np.linspace(0, 1, 50)[:, None], 3, axis=1)
        for kind in ("hlg", "pq"):
            out = fc_media._hdr_to_sdr(grey, kind)
            self.assertTrue(np.all(np.diff(out[:, 1]) >= -1e-6))
            self.assertTrue(0 <= out.min() and out.max() <= 1)


if __name__ == "__main__":
    unittest.main()
