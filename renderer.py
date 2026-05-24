"""
renderer.py
============
Frame annotation and overlay rendering for Urban Road Monitor.

Visual elements
---------------
- Vehicle centroids (filled circles + trail-like dot)
- Pedestrian bounding boxes with "PED" label
- Per-lane congestion bar at the bottom of the frame
- Semi-transparent dashboard panel (top-left) with statistics
- Cumulative motion heatmap blended into the frame
- Frame counter (bottom-right)
"""

import cv2
import numpy as np
from typing import List, Dict


class FrameRenderer:
    """
    Stateful renderer that accumulates a heatmap across calls.
    """

    def __init__(self, cfg: dict):
        self.track_col   = tuple(cfg.get("track_colour",       [0, 220, 0]))
        self.ped_col     = tuple(cfg.get("ped_colour",         [0, 80, 255]))
        self.text_col    = tuple(cfg.get("text_colour",        [255, 255, 0]))
        self.hm_alpha    = cfg.get("heatmap_alpha",       0.35)
        self.dash_alpha  = cfg.get("dashboard_bg_alpha",  0.5)
        self._heatmap:   np.ndarray | None = None

    # ----------------------------------------------------------------
    def _ensure_heatmap(self, h: int, w: int):
        if self._heatmap is None or self._heatmap.shape != (h, w):
            self._heatmap = np.zeros((h, w), dtype=np.float32)

    # ----------------------------------------------------------------
    def render(self,
               frame:       np.ndarray,
               fg_mask:     np.ndarray,
               centroids:   List[np.ndarray],
               speeds:      List[float],
               ped_boxes:   np.ndarray,
               lane_stats:  List[Dict],
               frame_idx:   int) -> np.ndarray:
        """
        Compose all visual layers and return the annotated frame.
        """
        out = frame.copy()
        h, w = out.shape[:2]
        self._ensure_heatmap(h, w)

        # ── Heatmap accumulation ─────────────────────────────────────
        # Add foreground activity to the running heatmap
        fg_float = fg_mask.astype(np.float32) / 255.0
        self._heatmap += fg_float * 0.04          # slow accumulation
        self._heatmap  = np.clip(self._heatmap, 0, 1)

        hm_norm  = cv2.normalize(self._heatmap, None, 0, 255, cv2.NORM_MINMAX)
        hm_color = cv2.applyColorMap(np.uint8(hm_norm), cv2.COLORMAP_TURBO)
        out      = cv2.addWeighted(out, 1.0, hm_color, self.hm_alpha, 0)

        # ── Vehicle centroids ─────────────────────────────────────────
        for pt in centroids:
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(out, (x, y), 8,  self.track_col, -1)
            cv2.circle(out, (x, y), 12, self.track_col,  2)

        # ── Pedestrian boxes ─────────────────────────────────────────
        for box in (ped_boxes if len(ped_boxes) > 0 else []):
            x, y, bw, bh = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cv2.rectangle(out, (x, y), (x+bw, y+bh), self.ped_col, 2)
            cv2.putText(out, "PED", (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.ped_col, 2)

        # ── Lane congestion bar ───────────────────────────────────────
        bar_h = 28
        for ls in lane_stats:
            bx1, bx2 = ls["x_start"], ls["x_end"]
            by1, by2 = h - bar_h, h
            cv2.rectangle(out, (bx1, by1), (bx2, by2), ls["colour"], -1)
            cv2.rectangle(out, (bx1, by1), (bx2, by2), (30, 30, 30), 1)
            label = f"L{ls['lane']}: {ls['label']}"
            cv2.putText(out, label, (bx1 + 4, by2 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        # ── Dashboard panel ───────────────────────────────────────────
        panel_w, panel_h = 280, 120
        overlay = out.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h),
                      (20, 20, 20), -1)
        cv2.addWeighted(overlay, self.dash_alpha, out, 1 - self.dash_alpha,
                        0, out)

        avg_spd = float(np.mean(speeds)) if speeds else 0.0
        lines   = [
            f"Vehicles detected : {len(centroids)}",
            f"Avg speed         : {avg_spd:.1f} km/h",
            f"Pedestrians       : {len(ped_boxes) if len(ped_boxes) else 0}",
            f"Frame             : {frame_idx:06d}",
        ]
        for i, line in enumerate(lines):
            cv2.putText(out, line, (18, 34 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.text_col, 1,
                        cv2.LINE_AA)

        # ── Title watermark ───────────────────────────────────────────
        cv2.putText(out, "URBAN ROAD MONITOR",
                    (w - 280, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (200, 200, 200), 1, cv2.LINE_AA)

        return out
