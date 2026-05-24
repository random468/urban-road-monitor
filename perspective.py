"""
perspective.py
===============
Perspective-to-ground-plane mapping using a planar homography.

The RoadHomography class wraps OpenCV's findHomography and exposes a
simple pixel_to_ground() method so the rest of the pipeline doesn't
need to know any linear-algebra details.
"""

import cv2
import numpy as np


class RoadHomography:
    """
    Precomputes and stores the 3×3 homography matrix that maps image-plane
    pixel coordinates to real-world ground-plane coordinates (metres).

    Usage
    -----
    >>> rh = RoadHomography(src_pts, dst_pts_metres)
    >>> ground_pos = rh.pixel_to_ground(np.array([320.0, 480.0]))
    """

    def __init__(self, src_pts: list, dst_pts: list):
        """
        Parameters
        ----------
        src_pts   : 4 pixel coordinates [[x,y], …] of the road trapezoid
        dst_pts   : corresponding real-world coords in metres [[X,Y], …]
        """
        src = np.array(src_pts, dtype=np.float32)
        dst = np.array(dst_pts, dtype=np.float32)

        self.H, status = cv2.findHomography(src, dst)
        if self.H is None:
            raise ValueError("Homography estimation failed — check src/dst points.")
        print("[RoadHomography] H matrix computed successfully.")

    # ----------------------------------------------------------------
    def pixel_to_ground(self, pt: np.ndarray) -> np.ndarray:
        """
        Map a single pixel point to the ground plane.

        Parameters
        ----------
        pt : array-like (x, y) in pixel coords

        Returns
        -------
        (X, Y) in metres (float32)
        """
        ph = np.array([float(pt[0]), float(pt[1]), 1.0])
        gp = self.H @ ph
        gp /= gp[2]
        return gp[:2].astype(np.float32)

    def batch_pixel_to_ground(self,
                               pts: np.ndarray) -> np.ndarray:
        """
        Vectorised mapping for an array of pixel points (N, 2).

        Returns (N, 2) array of ground coords.
        """
        ones = np.ones((len(pts), 1), dtype=np.float32)
        ph   = np.hstack([pts.astype(np.float32), ones])   # (N, 3)
        gp   = (self.H @ ph.T).T                            # (N, 3)
        gp  /= gp[:, 2:3]
        return gp[:, :2]
