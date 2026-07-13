from __future__ import annotations

import json
import csv
from pathlib import Path
from datetime import datetime
from typing import Optional


class IterationLog:
    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.entries: list[dict] = []
        self._init_csv()

    def _init_csv(self):
        self.csv_path = self.log_dir / f"session_{self.session_id}.csv"
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "iter", "strategy", "prompt", "seed",
                "mask_type", "score_before", "score_after",
                "score_diff", "output_path", "timestamp"
            ])

    def log(self, entry: dict):
        entry["timestamp"] = datetime.now().isoformat()
        self.entries.append(entry)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                entry.get("iter", ""),
                entry.get("strategy", ""),
                entry.get("prompt", ""),
                entry.get("seed", ""),
                entry.get("mask_type", ""),
                entry.get("score_before", ""),
                entry.get("score_after", ""),
                entry.get("score_diff", ""),
                entry.get("output_path", ""),
                entry.get("timestamp", ""),
            ])
        # also save full json log
        json_path = self.log_dir / f"session_{self.session_id}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=2, ensure_ascii=False)
