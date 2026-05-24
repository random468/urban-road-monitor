"""
lane_analytics.py
==================
Divides the frame width into N equal lanes and counts vehicles per lane,
producing a congestion label for each lane.

This module is unique to the Urban Road Monitor — there is no equivalent
in simpler traffic-analysis pipelines.

Lane labelling
--------------
  < congestion_threshold vehicles → "CLEAR"
  >= congestion_threshold         → "CONGESTED"
"""

import numpy as np
from typing import List, Dict


class LaneMonitor:
    """
    Per-lane vehicle counter based on centroid x-coordinates.
    """

    LABELS = {False: "CLEAR", True: "CONGESTED"}
    COLOURS = {False: (0, 200, 0), True: (0, 0, 220)}   # BGR

    def __init__(self, cfg: dict):
        """
        Parameters (from settings.yaml → lanes)
        -----------------------------------------
        count                : number of lanes to model
        congestion_threshold : vehicles-per-lane to flag congestion
        """
        self.n_lanes   = max(1, cfg.get("count", 3))
        self.threshold = cfg.get("congestion_threshold", 4)

    # ----------------------------------------------------------------
    def evaluate(self,
                 centroids: List[np.ndarray],
                 frame_w: int,
                 frame_h: int) -> List[Dict]:
        """
        Count vehicles in each lane and decide congestion status.

        Parameters
        ----------
        centroids : list of (x, y) float arrays — vehicle positions
        frame_w   : frame width in pixels
        frame_h   : frame height (unused; reserved for ROI extension)

        Returns
        -------
        list of dicts, one per lane:
            {
                "lane"       : 1-indexed int,
                "x_start"    : left boundary (px),
                "x_end"      : right boundary (px),
                "count"      : vehicle count,
                "congested"  : bool,
                "label"      : "CLEAR" | "CONGESTED",
                "colour"     : BGR tuple
            }
        """
        lane_w  = frame_w / self.n_lanes
        counts  = [0] * self.n_lanes

        for c in centroids:
            lane_idx = int(c[0] / lane_w)
            lane_idx = min(lane_idx, self.n_lanes - 1)
            counts[lane_idx] += 1

        stats = []
        for i, cnt in enumerate(counts):
            congested = cnt >= self.threshold
            stats.append({
                "lane":      i + 1,
                "x_start":   int(i * lane_w),
                "x_end":     int((i + 1) * lane_w),
                "count":     cnt,
                "congested": congested,
                "label":     self.LABELS[congested],
                "colour":    self.COLOURS[congested]
            })

        return stats
