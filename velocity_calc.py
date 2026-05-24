"""
velocity_calc.py
=================
Speed estimation from successive centroid positions.

This module tracks centroid positions across consecutive frames and
converts pixel displacement to real-world speed (km/h) using the
ground-plane homography.

Design note
-----------
Because BackgroundTracker produces unordered centroid lists (no IDs),
we use a greedy nearest-neighbour match between the previous and current
centroid sets — sufficient for sparse, moderate-traffic scenarios.
"""

import numpy as np
from typing import List
from perspective import RoadHomography


class VelocityEstimator:
    """
    Maintains previous centroid positions and computes per-vehicle speed
    estimates by matching to the current frame's centroids.
    """

    def __init__(self, road_H: RoadHomography,
                 max_match_dist_px: float = 80.0,
                 max_plausible_kmh: float = 130.0,
                 min_disp_px: float = 3.0):
        """
        Parameters
        ----------
        road_H            : the RoadHomography instance
        max_match_dist_px : max pixel distance to consider two centroids
                            the same vehicle across consecutive frames
        max_plausible_kmh : hard upper limit — discard physics impossibilities
        min_disp_px       : ignore displacements smaller than this (noise /
                            stationary vehicles)
        """
        self.H               = road_H
        self.max_dist        = max_match_dist_px
        self.max_speed       = max_plausible_kmh
        self.min_disp        = min_disp_px
        self._prev_centroids: List[np.ndarray] = []

    # ----------------------------------------------------------------
    def compute(self, centroids: List[np.ndarray], fps: float) -> List[float]:
        """
        Estimate speed for each new centroid by matching it to the
        closest centroid from the previous frame.

        Parameters
        ----------
        centroids : list of (x, y) arrays — current frame detections
        fps       : frames per second of the source video

        Returns
        -------
        speeds : list of float (km/h), one per matched centroid
        """
        speeds: List[float] = []

        if not self._prev_centroids or not centroids:
            self._prev_centroids = centroids
            return speeds

        prev = np.array(self._prev_centroids, dtype=np.float32)
        curr = np.array(centroids,            dtype=np.float32)

        for c_new in curr:
            # Find nearest previous centroid
            dists = np.linalg.norm(prev - c_new, axis=1)
            idx   = int(np.argmin(dists))

            if dists[idx] < self.max_dist and dists[idx] >= self.min_disp:
                c_old = prev[idx]

                g_old = self.H.pixel_to_ground(c_old)
                g_new = self.H.pixel_to_ground(c_new)

                dist_m  = float(np.linalg.norm(g_new - g_old))
                spd_kmh = dist_m * fps * 3.6

                if 0 < spd_kmh < self.max_speed:
                    speeds.append(spd_kmh)

        self._prev_centroids = centroids
        return speeds
