"""
person_detect.py
=================
Pedestrian detection using OpenCV's built-in HOG + linear SVM descriptor.

Improvements over a naive implementation
-----------------------------------------
- Manual non-maximum suppression with configurable IoU threshold
  (OpenCV's groupRectangles is too aggressive for sparse scenes).
- Minimum bounding-box height filter to suppress false positives from
  road markings and small objects.
"""

import cv2
import numpy as np
from typing import List, Tuple


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Intersection over Union for two XYWH boxes."""
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0]+a[2], a[1]+a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0]+b[2], b[1]+b[3]

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter  = iw * ih
    union  = a[2]*a[3] + b[2]*b[3] - inter
    return inter / union if union > 0 else 0.0


def _nms(boxes: np.ndarray,
         weights: np.ndarray,
         iou_thresh: float) -> np.ndarray:
    """
    Greedy NMS: keep the highest-confidence box, suppress overlapping ones.
    """
    if len(boxes) == 0:
        return np.array([], dtype=int)

    order   = np.argsort(weights)[::-1]
    keep    = []

    while len(order) > 0:
        i = order[0]
        keep.append(i)
        rest      = order[1:]
        suppress  = [j for j in rest if _iou(boxes[i], boxes[j]) > iou_thresh]
        order     = np.array([j for j in rest if j not in suppress])

    return np.array(keep, dtype=int)


class PedestrianScanner:
    """
    Wraps cv2.HOGDescriptor and applies post-processing for cleaner
    pedestrian detections.
    """

    def __init__(self, cfg: dict):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        self.win_stride = tuple(cfg.get("win_stride", [8, 8]))
        self.padding    = tuple(cfg.get("padding",    [4, 4]))
        self.scale      = cfg.get("scale",      1.05)
        self.nms_thresh = cfg.get("nms_thresh",  0.35)
        self.min_height = cfg.get("min_height",  60)

    # ----------------------------------------------------------------
    def scan(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect pedestrians in a BGR frame.

        Returns
        -------
        boxes : (N, 4) int array in XYWH format — may be empty
        """
        boxes, weights = self.hog.detectMultiScale(
            frame,
            winStride=self.win_stride,
            padding=self.padding,
            scale=self.scale
        )

        if len(boxes) == 0:
            return np.array([])

        boxes   = np.array(boxes)
        weights = np.array(weights).ravel()

        # Height filter
        tall_enough = boxes[:, 3] >= self.min_height
        boxes   = boxes[tall_enough]
        weights = weights[tall_enough]

        if len(boxes) == 0:
            return np.array([])

        keep  = _nms(boxes, weights, self.nms_thresh)
        return boxes[keep]
