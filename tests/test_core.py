"""
tests/test_core.py
===================
Unit tests for Urban Road Monitor core modules.
Run with:  pytest tests/
"""

import pytest
import numpy as np
import cv2
import sys
import os

# Allow importing from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from noise_filter   import gaussian_dft_filter
from lane_analytics import LaneMonitor
from velocity_calc  import VelocityEstimator
from perspective    import RoadHomography
from person_detect  import _iou, _nms


# ── noise_filter ──────────────────────────────────────────────────────

class TestGaussianDFTFilter:

    def test_output_shape_preserved(self):
        gray = np.random.randint(0, 256, (360, 640), dtype=np.uint8)
        out  = gaussian_dft_filter(gray, cutoff=40)
        assert out.shape == gray.shape

    def test_output_dtype_uint8(self):
        gray = np.random.randint(0, 256, (240, 320), dtype=np.uint8)
        out  = gaussian_dft_filter(gray)
        assert out.dtype == np.uint8

    def test_uniform_image_unchanged(self):
        """A flat grey image should remain flat after filtering."""
        gray = np.full((100, 100), 128, dtype=np.uint8)
        out  = gaussian_dft_filter(gray, cutoff=30)
        # Output may not be exactly 128 due to normalisation, but should be uniform
        assert out.std() < 5


# ── lane_analytics ────────────────────────────────────────────────────

class TestLaneMonitor:

    def setup_method(self):
        cfg = {"count": 3, "congestion_threshold": 2}
        self.lm = LaneMonitor(cfg)

    def test_returns_correct_lane_count(self):
        stats = self.lm.evaluate([], 900, 600)
        assert len(stats) == 3

    def test_vehicle_assigned_to_correct_lane(self):
        # Frame is 900 px wide → each lane is 300 px
        centroids = [np.array([150.0, 300.0])]  # should go to lane 1
        stats = self.lm.evaluate(centroids, 900, 600)
        assert stats[0]["count"] == 1
        assert stats[1]["count"] == 0

    def test_congestion_flag_triggered(self):
        # Put 3 vehicles all in lane 0 (threshold = 2)
        centroids = [np.array([50.0, 300.0]),
                     np.array([80.0, 300.0]),
                     np.array([100.0, 300.0])]
        stats = self.lm.evaluate(centroids, 900, 600)
        assert stats[0]["congested"] is True
        assert stats[0]["label"] == "CONGESTED"

    def test_no_vehicles_all_clear(self):
        stats = self.lm.evaluate([], 900, 600)
        for s in stats:
            assert s["congested"] is False


# ── perspective / homography ──────────────────────────────────────────

SRC = [[312, 480], [620, 480], [750, 600], [180, 600]]
DST = [[0.0, 0.0], [3.5, 0.0], [3.5, 10.0], [0.0, 10.0]]


class TestRoadHomography:

    def setup_method(self):
        self.rh = RoadHomography(SRC, DST)

    def test_src_point_maps_near_dst(self):
        """Check that a source corner maps close to its known ground coord."""
        g = self.rh.pixel_to_ground(np.array([312.0, 480.0]))
        assert abs(g[0]) < 0.5 and abs(g[1]) < 0.5

    def test_batch_output_shape(self):
        pts = np.array([[312, 480], [620, 480]], dtype=np.float32)
        out = self.rh.batch_pixel_to_ground(pts)
        assert out.shape == (2, 2)


# ── pedestrian detector helpers ───────────────────────────────────────

class TestNMS:

    def test_single_box_kept(self):
        boxes   = np.array([[10, 10, 50, 100]])
        weights = np.array([0.9])
        keep    = _nms(boxes, weights, 0.4)
        assert list(keep) == [0]

    def test_overlapping_boxes_suppressed(self):
        boxes   = np.array([[10, 10, 50, 100],
                             [12, 12, 50, 100]])   # almost identical
        weights = np.array([0.9, 0.8])
        keep    = _nms(boxes, weights, 0.4)
        assert len(keep) == 1

    def test_non_overlapping_boxes_both_kept(self):
        boxes   = np.array([[0,  0,  50, 100],
                             [200, 0, 50, 100]])
        weights = np.array([0.9, 0.85])
        keep    = _nms(boxes, weights, 0.4)
        assert len(keep) == 2

    def test_iou_identical_boxes(self):
        a = np.array([10, 10, 50, 100])
        assert _iou(a, a) == pytest.approx(1.0)

    def test_iou_non_overlapping(self):
        a = np.array([0, 0, 10, 10])
        b = np.array([20, 20, 10, 10])
        assert _iou(a, b) == pytest.approx(0.0)
