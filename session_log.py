"""
session_log.py
===============
Records per-frame analytics to a JSON file for post-session review.

Each logged entry contains:
    - frame index
    - timestamp in seconds
    - vehicle count
    - average speed (km/h)
    - pedestrian count
    - lane congestion states

The JSON output can be loaded into pandas, plotted, or fed into
downstream analytics dashboards.
"""

import json
import os
from typing import List, Dict


class SessionLogger:
    """
    Accumulates frame-level statistics and writes them to JSON on save().
    """

    def __init__(self, cfg: dict):
        self.output_path = cfg.get("output_path", "reports/session_log.json")

    # ----------------------------------------------------------------
    def save(self, records: List[Dict]) -> None:
        """
        Persist all records to disk.

        Parameters
        ----------
        records : list of per-frame dicts built in run_monitor.py
        """
        if not records:
            print("[SessionLogger] No data to save.")
            return

        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)

        summary = self._summarise(records)

        payload = {
            "summary": summary,
            "frames":  records
        }

        with open(self.output_path, "w") as f:
            json.dump(payload, f, indent=2)

        print(f"[SessionLogger] Log saved → {self.output_path}")
        print(f"[SessionLogger] Frames logged : {summary['total_frames']}")
        print(f"[SessionLogger] Peak vehicles  : {summary['peak_vehicles']}")
        print(f"[SessionLogger] Global avg spd : {summary['avg_speed_kmh']:.1f} km/h")

    # ----------------------------------------------------------------
    @staticmethod
    def _summarise(records: List[Dict]) -> Dict:
        vehicle_counts = [r["vehicle_count"]  for r in records]
        speeds         = [r["avg_speed_kmh"]  for r in records if r["avg_speed_kmh"] > 0]
        ped_counts     = [r["pedestrians"]    for r in records]

        return {
            "total_frames":    len(records),
            "peak_vehicles":   max(vehicle_counts, default=0),
            "avg_speed_kmh":   round(sum(speeds) / len(speeds), 2) if speeds else 0.0,
            "total_pedestrian_detections": sum(ped_counts),
            "duration_s":      records[-1]["timestamp_s"] if records else 0.0
        }
