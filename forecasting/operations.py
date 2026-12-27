"""Build a separate operations forecast from complete RetailRocket days."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/processed/operations_forecast.json"


def predict(counts):
    """Rows are products, columns are consecutive days including zero days."""
    level = counts[:, 0].astype(float)
    for day in counts[:, 1:].T:
        level = .7 * level + .3 * day
    return level * 7


def build(events):
    events = events.drop_duplicates()
    days = (events.timestamp + 19800000) // 86400000
    end = int(days.max())  # exclude partial final local day
    if end - days.min() < 38:
        raise ValueError("Need 37 complete days between the boundary dates")
    recent = events.loc[days >= end - 37].assign(day=days)
    recent = recent[recent.day < end]
    date = lambda d: str(pd.Timestamp(d, unit="D").date())
    output = {"through_ist": date(end - 1), "horizon_days": 7,
              "holdout_start": date(end - 7), "metrics": {}, "items": {}}
    for event, field in (("transaction", "transactions"), ("view", "views")):
        data = recent[recent.event == event]
        daily = data.groupby(["itemid", "day"]).size().unstack(fill_value=0)
        daily = daily.reindex(columns=range(end - 37, end), fill_value=0)
        x = daily.to_numpy()
        history = x[:, :30]
        known = history.sum(axis=1) > 0
        actual = x[known, 30:].sum(axis=1)
        def mae(y):
            return float(np.abs(y - actual).mean()) if len(actual) else None
        output["metrics"][field] = {
            "active_training_items": len(actual),
            "ema_mae": mae(predict(history[known])),
            "previous_week_mae": mae(history[known, -7:].sum(axis=1)),
            "mean30_mae": mae(history[known].mean(axis=1) * 7)}
        final = x[:, -30:]
        forecast = final[:, -7:].sum(axis=1) if field == "transactions" else final.mean(axis=1) * 7
        for item, score, std in zip(daily.index, forecast, final.std(axis=1)):
            if score > 0 or std > 0:
                row = output["items"].setdefault(str(item), {})
                row[field] = float(score)
                if field == "transactions":
                    row["daily_std"] = float(std)
    return output


if __name__ == "__main__":
    report = build(pd.read_csv(ROOT / "data/raw/events.csv"))
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    temp = SNAPSHOT.with_suffix(".tmp")
    temp.write_text(json.dumps(report, allow_nan=False))
    temp.replace(SNAPSHOT)
    print(report["through_ist"], len(report["items"]), report["metrics"])
