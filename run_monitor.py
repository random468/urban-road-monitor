"""
Urban Road Monitor — Entry Point
=================================
Processes road/intersection video and produces an annotated output
with vehicle tracking, speed estimation, pedestrian alerts, and
per-lane congestion metrics.
"""

import cv2
import yaml
import json
import time
import os
import numpy as np

from lens_correct import load_calibration, correct_lens
from noise_filter import gaussian_dft_filter
from bg_tracker import BackgroundTracker
from perspective import RoadHomography
from velocity_calc import VelocityEstimator
from person_detect import PedestrianScanner
from renderer import FrameRenderer
from lane_analytics import LaneMonitor
from session_log import SessionLogger


def load_config(path="settings.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def run(cfg):
    K, dist = load_calibration(cfg["calibration_file"])

    road_H = RoadHomography(cfg["road_zone"]["src_pts"],
                            cfg["road_zone"]["dst_pts_metres"])

    velocity_est = VelocityEstimator(road_H)
    ped_scanner  = PedestrianScanner(cfg["pedestrian"])
    renderer     = FrameRenderer(cfg["display"])
    lane_mon     = LaneMonitor(cfg["lanes"])
    bg_tracker   = BackgroundTracker(cfg["bg_subtractor"])
    logger       = SessionLogger(cfg["session_log"])

    cap = cv2.VideoCapture(cfg["input_video"])
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {cfg['input_video']}")

    fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(cfg["output_video"]), exist_ok=True)

    writer = cv2.VideoWriter(
        cfg["output_video"],
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (W, H_px)
    )

    frame_idx   = 0
    session_data = []

    print(f"[URM] Processing: {cfg['input_video']}")
    print(f"[URM] Resolution: {W}x{H_px}  FPS: {fps:.1f}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── 1. Lens correction ───────────────────────────────────────
        frame = correct_lens(frame, K, dist)

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── 2. Frequency-domain noise reduction ──────────────────────
        gray = gaussian_dft_filter(gray, cutoff=cfg["filter_cutoff"])

        # ── 3. Background subtraction → moving regions ───────────────
        fg_mask, centroids = bg_tracker.update(gray, frame)

        # ── 4. Velocity estimation per centroid ──────────────────────
        speeds = velocity_est.compute(centroids, fps)

        # ── 5. Pedestrian scan ───────────────────────────────────────
        ped_boxes = ped_scanner.scan(frame)

        # ── 6. Lane congestion metrics ───────────────────────────────
        lane_stats = lane_mon.evaluate(centroids, W, H_px)

        # ── 7. Render annotated frame ────────────────────────────────
        annotated = renderer.render(
            frame, fg_mask, centroids,
            speeds, ped_boxes, lane_stats, frame_idx
        )

        writer.write(annotated)

        # ── 8. Log frame data ────────────────────────────────────────
        if frame_idx % cfg["log_every_n_frames"] == 0:
            session_data.append({
                "frame": frame_idx,
                "timestamp_s": round(frame_idx / fps, 2),
                "vehicle_count": len(centroids),
                "avg_speed_kmh": round(float(np.mean(speeds)) if speeds else 0, 2),
                "pedestrians": len(ped_boxes),
                "lane_congestion": lane_stats
            })

        cv2.imshow("Urban Road Monitor", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[URM] Interrupted by user.")
            break

        frame_idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    logger.save(session_data)
    print(f"[URM] Done. Frames processed: {frame_idx}")
    print(f"[URM] Output saved to: {cfg['output_video']}")


if __name__ == "__main__":
    cfg = load_config("settings.yaml")
    run(cfg)
