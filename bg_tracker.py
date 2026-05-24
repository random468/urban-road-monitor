"""
bg_tracker.py
==============
Vehicle detection and tracking via MOG2 background subtraction.

Instead of sparse optical-flow feature tracking, this module maintains
a statistical background model (Gaussian Mixture) and extracts moving
foreground blobs on each frame.  Centroids of valid blobs are the
"vehicle positions" passed downstream.

Advantages over pure optical flow for this use-case
----------------------------------------------------
- Naturally handles multiple simultaneous vehicles without needing to
  seed feature points.
- Blob area gives a rough proxy for vehicle size.
- Shadow suppression is available via MOG2's built-in shadow model.
"""

import cv2
import numpy as np
from typing import List, Tuple


class BackgroundTracker:
    """
    Wraps cv2.BackgroundSubtractorMOG2 and provides clean foreground
    blobs + centroid positions.
    """

    def __init__(self, cfg: dict):
        """
        Parameters (read from settings.yaml → bg_subtractor)
        -------------------------------------------------------
        history         : frames used to build the background model
        var_threshold   : Mahalanobis distance threshold
        detect_shadows  : enable/disable shadow suppression
        min_contour_area: minimum blob area in pixels²
        morph_kernel    : side length of the erosion/dilation kernel
        """
        self.mog = cv2.createBackgroundSubtractorMOG2(
            history=cfg.get("history", 300),
            varThreshold=cfg.get("var_threshold", 25),
            detectShadows=cfg.get("detect_shadows", False)
        )
        self.min_area     = cfg.get("min_contour_area", 600)
        k                 = cfg.get("morph_kernel", 5)
        self.kernel       = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (k, k)
        )
        self._prev_cents: List[np.ndarray] = []

    # ----------------------------------------------------------------
    def update(self,
               gray: np.ndarray,
               bgr:  np.ndarray
               ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Run one frame through the pipeline.

        Parameters
        ----------
        gray : filtered grayscale frame
        bgr  : original colour frame (unused here; kept for future use)

        Returns
        -------
        fg_mask   : binary uint8 foreground mask
        centroids : list of (x, y) ndarray — one per detected vehicle
        """
        raw_mask = self.mog.apply(gray)

        # Morphological clean-up: remove noise & fill gaps
        cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN,  self.kernel)
        cleaned = cv2.morphologyEx(cleaned,  cv2.MORPH_CLOSE, self.kernel)

        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        centroids: List[np.ndarray] = []
        for cnt in contours:
            if cv2.contourArea(cnt) < self.min_area:
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            centroids.append(np.array([cx, cy], dtype=np.float32))

        prev         = self._prev_cents
        self._prev_cents = centroids
        return cleaned, centroids

    @property
    def prev_centroids(self) -> List[np.ndarray]:
        return self._prev_cents
