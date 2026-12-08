"""Evaluate real 24-hour model predictions, including seasonal alert metrics.

The prediction CSV is produced by a teammate's *trained* model. This script
never invents predictions or presents a simulated number as achieved accuracy.

Required prediction CSV columns:
    timestamp_est, pred_h01_mw, ..., pred_h24_mw

Example:
    python evaluate_forecasts.py --predictions lstm_test_predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SEASON_BY_MONTH = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "fall", 10: "fall", 11: "fall",
}


def regression_metrics(frame: pd.DataFrame) -> pd.Series:
    error = frame["predicted_mw"] - frame["actual_mw"]
    return pd.Series({
        "n_forecast_hours": len(frame),
        "mae_mw": float(error.abs().mean()),
        "rmse_mw": float(np.sqrt(np.square(error).mean())),
    })


def alert_metrics(frame: pd.DataFrame, thresholds: pd.DataFrame, policy: str) -> dict:
    if policy == "global":
        t = float(thresholds.loc[thresholds["scope"].eq("global"),
                                 "threshold_mw"].iloc[0])
        applied_threshold = np.full(len(frame), t)
    elif policy == "seasonal":
        by_season = thresholds.loc[thresholds["scope"].eq("seasonal")].set_index("season")
        applied_threshold = frame["season"].map(by_season["threshold_mw"]).to_numpy()
    else:
        raise ValueError(f"Unexpected policy: {policy}")

    # Both predicted and actual demand are judged using one fixed policy,
    # independently of test outcomes. Target dates, not origin dates, set season.
    actual_high = frame["actual_mw"].to_numpy() > applied_threshold
    predicted_high = frame["predicted_mw"].to_numpy() > applied_threshold
    tp = int((actual_high & predicted_high).sum())
    fp = int((~actual_high & predicted_high).sum())
    fn = int((actual_high & ~predicted_high).sum())
    tn = int((~actual_high & ~predicted_high).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "policy": policy, "n_forecast_hours": len(frame),
        "actual_high_hours": int(actual_high.sum()),
        "predicted_high_hours": int(predicted_high.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def evaluate(
    prediction_path: str | Path,
    data_dir: str | Path = "ontario_4nn3_output_2016_2025",
    output_dir: str | Path = "model_evaluation",
    split: str = "test",
) -> dict[str, Path]:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    if split not in ("train", "validation", "test"):
        raise ValueError("split must be train, validation or test")
    actual = pd.read_csv(
        data_dir / "ontario_basic_2016_2025.csv", parse_dates=["timestamp_est"]
    )
    actual = actual.loc[actual["split"].eq(split)].copy()
    predictions = pd.read_csv(prediction_path, parse_dates=["timestamp_est"])
    expected_predictions = [f"pred_h{h:02d}_mw" for h in range(1, 25)]
    missing_cols = set(["timestamp_est", *expected_predictions]) - set(predictions.columns)
    if missing_cols:
        raise ValueError(f"Prediction file missing columns: {sorted(missing_cols)}")
    if predictions["timestamp_est"].duplicated().any():
        raise ValueError("Duplicate prediction origin timestamps")
    if predictions[expected_predictions].isna().any().any():
        raise ValueError("Missing hourly prediction values")
    if not np.isfinite(predictions[expected_predictions].to_numpy()).all():
        raise ValueError("Non-finite prediction values")
    if (predictions[expected_predictions] < 0).any().any():
        raise ValueError("Electricity demand predictions cannot be negative")

    matched = predictions[["timestamp_est", *expected_predictions]].merge(
        actual, on="timestamp_est", how="left", validate="one_to_one", indicator=True
    )
    if not matched["_merge"].eq("both").all():
        invalid = matched.loc[~matched["_merge"].eq("both"), "timestamp_est"].head().tolist()
        raise ValueError(f"Predictions outside the requested {split} split: {invalid}")
    if matched.empty:
        raise ValueError("No predictions to evaluate")

    # Preserve the model's evaluation subset. For fair model comparisons,
    # different models should use the same origin timestamps.
    long_parts = []
    for horizon in range(1, 25):
        valid_time = matched["timestamp_est"] + pd.Timedelta(hours=horizon)
        long_parts.append(pd.DataFrame({
            "timestamp_est": matched["timestamp_est"].to_numpy(),
            "target_timestamp_est": valid_time.to_numpy(),
            "horizon_hours": horizon,
            "season": valid_time.dt.month.map(SEASON_BY_MONTH).to_numpy(),
            "actual_mw": matched[f"target_h{horizon:02d}_mw"].to_numpy(),
            "predicted_mw": matched[f"pred_h{horizon:02d}_mw"].to_numpy(),
        }))
    long = pd.concat(long_parts, ignore_index=True)
    thresholds = pd.read_csv(data_dir / "ontario_high_demand_threshold_2016_2025.csv")
    output_dir.mkdir(parents=True, exist_ok=True)

    overall = regression_metrics(long).to_frame().T
    overall.insert(0, "split", split)
    overall["n_unique_origins"] = len(matched)
    seasonal = (
        long.groupby("season", observed=True)
        .apply(regression_metrics, include_groups=False)
        .reset_index()
    )
    horizon = (
        long.groupby("horizon_hours", observed=True)
        .apply(regression_metrics, include_groups=False)
        .reset_index()
    )
    alerts = pd.DataFrame([
        alert_metrics(long, thresholds, "global"),
        alert_metrics(long, thresholds, "seasonal"),
    ])

    outputs = {
        "overall": output_dir / "overall_metrics.csv",
        "seasonal": output_dir / "seasonal_metrics.csv",
        "horizon": output_dir / "per_horizon_metrics.csv",
        "alerts": output_dir / "high_demand_alert_metrics.csv",
    }
    overall.to_csv(outputs["overall"], index=False)
    seasonal.to_csv(outputs["seasonal"], index=False)
    horizon.to_csv(outputs["horizon"], index=False)
    alerts.to_csv(outputs["alerts"], index=False)
    print(f"Evaluated {len(matched):,} {split} origins ({len(long):,} forecasted hours)")
    print("Overall:\n", overall.to_string(index=False))
    print("Seasonal:\n", seasonal.to_string(index=False))
    print("Warning metrics:\n", alerts.to_string(index=False))
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--data-dir", default="ontario_4nn3_output_2016_2025")
    parser.add_argument("--output-dir", default="model_evaluation")
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    args = parser.parse_args()
    evaluate(args.predictions, args.data_dir, args.output_dir, args.split)
