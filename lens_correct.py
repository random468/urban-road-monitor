"""
lens_correct.py
================
Camera calibration loader and lens-distortion correction utilities.

Uses OpenCV's undistort pipeline with an optimised camera matrix
so that the full corrected image is retained (alpha=1).
"""

import cv2
import numpy as np


def load_calibration(npz_path: str):
    """
    Load camera intrinsic matrix K and distortion coefficients dist
    from a pre-saved NumPy archive.

    Returns
    -------
    K    : (3, 3) float64 — camera matrix
    dist : (1, 5) float64 — distortion coefficients [k1 k2 p1 p2 k3]
    """
    data = np.load(npz_path)
    K    = data["K"]
    dist = data["dist"]
    print(f"[LensCorrect] Calibration loaded from '{npz_path}'")
    return K, dist


def correct_lens(frame: np.ndarray,
                 K: np.ndarray,
                 dist: np.ndarray,
                 alpha: float = 0.8) -> np.ndarray:
    """
    Undistort a single BGR frame using the supplied camera parameters.

    Parameters
    ----------
    frame : BGR image (H, W, 3)
    K     : camera matrix
    dist  : distortion coefficients
    alpha : 0 → crop to valid pixels; 1 → retain all pixels (may have
            black border); intermediate values blend between the two.

    Returns
    -------
    Undistorted BGR frame (same shape as input).
    """
    h, w = frame.shape[:2]
    refined_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h),
                                                   alpha, (w, h))
    corrected = cv2.undistort(frame, K, dist, None, refined_K)
    return corrected


def calibrate_from_images(image_dir: str,
                           board_cols: int = 9,
                           board_rows: int = 6,
                           save_path: str = "calibration/camera_params.npz"):
    """
    Run a full chessboard calibration from a folder of JPEG images and
    save the result to *save_path*.

    Returns K, dist (same as load_calibration).
    """
    import glob

    pattern_size = (board_cols, board_rows)
    objp = np.zeros((board_cols * board_rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_cols, 0:board_rows].T.reshape(-1, 2)

    obj_pts, img_pts = [], []
    images = sorted(glob.glob(f"{image_dir}/*.jpg"))

    if not images:
        raise FileNotFoundError(f"No JPEG images found in '{image_dir}'")

    gray_shape = None
    for fname in images:
        img  = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if ret:
            obj_pts.append(objp)
            img_pts.append(corners)
            gray_shape = gray.shape

    if not obj_pts:
        raise RuntimeError("No chessboard patterns detected in any image.")

    _, K, dist, _, _ = cv2.calibrateCamera(
        obj_pts, img_pts, gray_shape[::-1], None, None
    )

    np.savez(save_path, K=K, dist=dist)
    print(f"[LensCorrect] Calibration saved to '{save_path}'")
    return K, dist
