"""What stays in front of the face, without loading any model."""
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine
from engine import CharacterProfile, FaceCraftEngine, RenderSettings

KPS = np.array([[100, 100], [140, 100], [120, 122], [104, 142], [136, 142]], np.float32)


class Occlusion(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((240, 240, 3), 60, np.uint8)
        self.engine = FaceCraftEngine(tempfile.mkdtemp())
        # A stand-in for the swap: paint the whole picture white.
        self.engine._swap_one = lambda frame, base, *a, **k: np.full_like(frame, 255)
        self.targets = [(KPS, CharacterProfile(embedding=np.ones(512, np.float32)))]

    def swap(self, mask=None):
        self.engine.visible_face = lambda *a: mask
        return self.engine.swap_frame(self.frame, None, RenderSettings(occlusion=True), targets=self.targets)

    def test_covered_half_keeps_the_original(self):
        mask = np.ones((240, 240), np.float32)
        mask[120:] = 0
        out = self.swap((mask, np.array([[1.0, 0, 0], [0, 1.0, 0]])))
        self.assertTrue((out[10:110, 10:230] == 255).all())
        self.assertTrue((out[130:230, 10:230] == 60).all())
        self.assertTrue((self.frame == 60).all())

    def test_without_the_model_nothing_changes(self):
        self.assertTrue((self.swap(None) == 255).all())

    def test_missing_model_is_reported_as_missing(self):
        dirs, engine.PARSER_DIRS = engine.PARSER_DIRS, []
        try:
            fresh = FaceCraftEngine(tempfile.mkdtemp())
            self.assertFalse(fresh.has_parser())
            self.assertIsNone(fresh.visible_face(self.frame, KPS))
        finally:
            engine.PARSER_DIRS = dirs

    def test_rough_mask_snaps_to_the_outline(self):
        picture = np.zeros((128, 128, 3), np.uint8)
        picture[:, 64:] = 255
        rough = cv2.blur((picture[:, :, 0] / 255.0).astype(np.float32), (9, 9))
        fine = engine._follow_edges(rough, picture, 8)
        # The step from one side of the outline to the other must get steeper, and stay on the outline.
        self.assertGreater((fine[64, 64] - fine[64, 63]), 3 * (rough[64, 64] - rough[64, 63]))
        self.assertLess(fine[64, 63], 0.5)
        self.assertGreater(fine[64, 64], 0.5)


if __name__ == "__main__":
    unittest.main()
