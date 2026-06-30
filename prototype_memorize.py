#!/usr/bin/env python3
"""
proto_only_plot.py

Run ProtoObject ONLY and plot:
1) novelty score vs time
2) alert rate over time

Just press Run in PyCharm.
"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from proto_model import ProtoObject


# ---------------- CONFIG ----------------
PATH = "/home/eliran/Desktop/anomalyResults/outResults/realTime/sensor_0/Data/anomaliesData_live.csv"

FEATURE_COLS = [
    "startLocationX",
    "startLocationY",
    "endLocationX",
    "endLocationY",
    "lifeTime",
    "sqrt_area",
]

MAX_PROTOS = 5000
ADD_RADIUS = 1.0
TAU = 1.0
ROLLING_HOURS = 1
REBUILD_EVERY = 50
# ---------------------------------------


def main():
    df = pd.read_csv(PATH)

    for c in ["dateTime"] + FEATURE_COLS:
        if c not in df.columns:
            raise RuntimeError(f"CSV missing column: {c}")

    df["dateTime"] = pd.to_datetime(df["dateTime"], errors="coerce")
    df = df.dropna(subset=["dateTime"] + FEATURE_COLS).sort_values("dateTime").reset_index(drop=True)

    colnames = list(df.columns)

    proto = ProtoObject(
        Features=[colnames.index(c) for c in FEATURE_COLS],
        FeatureLabels=FEATURE_COLS,
        ColNames=colnames,
        RollingHistoryLengthHours=ROLLING_HOURS,
        Type="proto_only",
        per_class_model=False,
        per_polygon_model=False,
        poly_label_to_weight=None,
        max_protos=MAX_PROTOS,
        add_radius=ADD_RADIUS,
        tau=TAU,
        rebuild_every=REBUILD_EVERY,
    )

    N = len(df)
    scores = np.full(N, np.nan, dtype=float)
    alerts = np.zeros(N, dtype=bool)

    rows = df.to_numpy(object)

    t0 = time.perf_counter()
    for i in tqdm(range(N), desc="ProtoObject predict"):
        s, a = proto.predict(rows[i])
        scores[i] = s
        alerts[i] = bool(a)
    t1 = time.perf_counter()

    print(f"[INFO] rows={N} runtime={t1-t0:.3f}s | us/event={(1e6*(t1-t0)/max(N,1)):.1f}")

    # ---------- Plot: Alert rate ----------
    alert_times = df.loc[alerts, "dateTime"]
    if len(alert_times) > 0:
        alert_df = pd.DataFrame({"dateTime": pd.to_datetime(alert_times), "count": 1})
        alert_rate = (
            alert_df.set_index("dateTime")
            .resample("1min")
            .sum()
            .fillna(0)
        )
        alert_rate["rate_5min"] = alert_rate["count"].rolling(10, min_periods=1).mean()

        fig2, ax2 = plt.subplots(figsize=(10, 4))
        ax2.plot(alert_rate.index, alert_rate["count"], alpha=0.4, label="alerts / min")
        ax2.plot(alert_rate.index, alert_rate["rate_5min"], linewidth=2, label="5-min rolling avg")
        ax2.set_title("Alert rate over time (ProtoObject ENTER)")
        ax2.set_ylabel("alerts per minute")
        ax2.set_xlabel("time")
        ax2.grid(True)
        ax2.legend()
        plt.tight_layout()
        plt.show()
    else:
        print("[INFO] No alerts to plot.")


if __name__ == "__main__":
    main()
