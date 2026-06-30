#!/usr/bin/env python3
"""
Analyse per-frame timing CSV produced by the videoPipeline timing profiler.

Usage:
    python analyze_timing.py <path/to/timing_profile.csv>

If no path is given, it searches for the most recent timing_profile.csv under
outResults/.
"""

import sys
import os
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_csv(argv):
    if len(argv) > 1:
        return argv[1]
    # auto-discover
    pattern = os.path.join("outResults", "**", "timing_profile.csv")
    matches = sorted(glob.glob(pattern, recursive=True), key=os.path.getmtime, reverse=True)
    if matches:
        print(f"[auto] Using {matches[0]}")
        return matches[0]
    sys.exit("No timing_profile.csv found. Pass path as argument.")


def main():
    csv_path = find_csv(sys.argv)
    df = pd.read_csv(csv_path)

    n = len(df)
    print(f"\n{'='*60}")
    print(f"Timing profile: {csv_path}  ({n} frames)")
    print(f"{'='*60}\n")

    # --- Summary stats ---
    time_cols = [c for c in df.columns if c.startswith("t_")]
    print("Per-stage timing (ms) — mean / median / max / p99:")
    print(f"{'stage':<22} {'mean':>8} {'median':>8} {'max':>8} {'p99':>8}")
    print("-" * 56)
    for col in time_cols:
        vals = df[col].dropna()
        print(f"{col:<22} {vals.mean():8.2f} {vals.median():8.2f} {vals.max():8.2f} {vals.quantile(0.99):8.2f}")

    # --- Frames exceeding 33ms budget ---
    over = df[df["t_total"] > 33]
    print(f"\nFrames over 33ms (30fps budget): {len(over)}/{n}  ({100*len(over)/n:.1f}%)")
    if len(over) > 0:
        print(f"  Worst frame: {over['t_total'].idxmax()}  ({over['t_total'].max():.1f} ms)")

    # --- Bbox history stats ---
    if "max_bboxlist_len" in df.columns:
        print(f"\nmax_bboxlist_len:  max={df['max_bboxlist_len'].max()}, "
              f"final={df['max_bboxlist_len'].iloc[-1]}")
    if "total_bboxlist_len" in df.columns:
        print(f"total_bboxlist_len: max={df['total_bboxlist_len'].max()}, "
              f"final={df['total_bboxlist_len'].iloc[-1]}")

    # --- Plots ---
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)

    # 1. Frame buffer size
    ax = axes[0]
    ax.plot(df["frameID"], df["frame_buffer_size"], linewidth=0.5)
    ax.set_ylabel("Frame buffer size")
    ax.set_title("Input queue depth over time")
    ax.axhline(20, color="orange", linestyle="--", alpha=0.5, label="path skip threshold")
    ax.axhline(30, color="red", linestyle="--", alpha=0.5, label="pressure threshold")
    ax.legend()

    # 2. Per-stage timing
    ax = axes[1]
    top_stages = ["t_mog2", "t_morphology_cc", "t_tracker_update",
                  "t_live_if_loop", "t_bb_draw_loop", "t_events",
                  "t_display", "t_video_write", "t_waitkey"]
    for col in top_stages:
        if col in df.columns:
            ax.plot(df["frameID"], df[col].rolling(30, min_periods=1).mean(),
                    linewidth=0.7, label=col)
    ax.set_ylabel("Time (ms, 30-frame rolling avg)")
    ax.set_title("Per-stage timing")
    ax.axhline(33, color="red", linestyle="--", alpha=0.3, label="33ms budget")
    ax.legend(fontsize=7, ncol=2)

    # 3. Total frame time
    ax = axes[2]
    ax.plot(df["frameID"], df["t_total"], linewidth=0.3, alpha=0.5, label="per-frame")
    ax.plot(df["frameID"], df["t_total"].rolling(30, min_periods=1).mean(),
            linewidth=1.0, color="red", label="30-frame avg")
    ax.axhline(33, color="orange", linestyle="--", alpha=0.5)
    ax.set_ylabel("Total frame time (ms)")
    ax.set_title("Total processing time per frame")
    ax.legend()

    # 4. Tracked objects & bbox history
    ax = axes[3]
    ax.plot(df["frameID"], df["n_tracked_objects"], linewidth=0.7, label="tracked objects")
    if "max_bboxlist_len" in df.columns:
        ax2 = ax.twinx()
        ax2.plot(df["frameID"], df["max_bboxlist_len"], linewidth=0.7,
                 color="red", label="max bbox list len")
        ax2.set_ylabel("max_bboxlist_len", color="red")
        ax2.legend(loc="upper left")
    ax.set_ylabel("n_tracked_objects")
    ax.set_xlabel("Frame ID")
    ax.set_title("Object count & bbox history growth")
    ax.legend(loc="upper right")

    plt.tight_layout()
    out_path = csv_path.replace(".csv", "_analysis.png")
    plt.savefig(out_path, dpi=120)
    print(f"\nPlot saved to: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
