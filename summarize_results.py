"""Summarize the archived intracranial measurements using the manuscript units."""
from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent / "focusing" / "intracranial_results"
data = pd.read_csv(folder / "focusing_metrics.csv")
if data.duplicated(["sample_id", "focal_index", "case_name"]).any():
    raise ValueError("Duplicate slice, target and condition combination")

data["pressure_pct_GT"] = 100 * data["target_ratio_to_GT"]
data["distance_mm"] = 1000 * data["focal_error_m"]
metrics = ["pressure_pct_GT", "distance_mm", "focal_area_mm2", "focal_iou_GT"]
slices = data.groupby(["case_name", "sample_id"])[metrics].mean()
summary = slices.groupby(level="case_name").agg(["count", "mean", "std"])
print(summary.round(4).to_string())
reconstruction = pd.read_csv(folder / "skull_sos_metrics.csv")
print(reconstruction[["rmse_m_s", "mae_m_s", "r2"]].agg(["count", "mean", "std"]))
