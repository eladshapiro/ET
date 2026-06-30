import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from sklearn.preprocessing import StandardScaler
import umap.umap_ as umap

cols = [
    "startLocationX",
    "endLocationX",
    "startLocationY",
    "endLocationY",
    # "lifeTime",
    # "sqrt_area",
]

path = "/home/eliran/Desktop/anomalyResults/outResults/realTime/sensor_0/Data/documentedEvents.csv"

# Load data
df = pd.read_csv(path)

# Parse and sort by dateTime
df["dateTime"] = pd.to_datetime(df["dateTime"], errors="coerce")

# ---- IMPORTANT: change this if your column name is different ----
OBJ_ID_COL = "Object ID"

# Keep only rows with required cols
df = df.dropna(subset=cols + ["dateTime", OBJ_ID_COL]).sort_values("dateTime").reset_index(drop=True)

X = df[cols]
dt = df["dateTime"].to_numpy()
obj_id = df[OBJ_ID_COL].to_numpy()

# Normalize
Xn = StandardScaler().fit_transform(X)

# UMAP once (in the same sorted order)
X2 = umap.UMAP(
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    random_state=42
).fit_transform(Xn)

N = len(X2)

# --- Figure + axes ---
fig, ax = plt.subplots(figsize=(8, 6))
plt.subplots_adjust(bottom=0.18)

ax.set_xlabel("UMAP-1")
ax.set_ylabel("UMAP-2")
ax.grid(True)

# Fixed limits so view doesn't jump
ax.set_xlim(X2[:, 0].min() - 1, X2[:, 0].max() + 1)
ax.set_ylim(X2[:, 1].min() - 1, X2[:, 1].max() + 1)

# Start with 1 point (enable picking/hover)
scat = ax.scatter(X2[:1, 0], X2[:1, 1], s=8)
title = ax.set_title(f"UMAP build-up | N=1 | dateTime={pd.Timestamp(dt[0]).strftime('%Y-%m-%d %H:%M:%S')}")

# --- Slider ---
slider_ax = fig.add_axes([0.15, 0.06, 0.7, 0.04])
slider = Slider(
    ax=slider_ax,
    label="Points shown",
    valmin=1,
    valmax=N,
    valinit=1,
    valstep=max(1, N // 500)  # adjust if you want finer control
)

def on_change(val):
    k = int(slider.val)
    scat.set_offsets(X2[:k])

    # show the current (k-th) point's datetime (index k-1)
    cur_dt = pd.Timestamp(dt[k - 1]).strftime("%Y-%m-%d %H:%M:%S")
    title.set_text(f"UMAP build-up | N={k} | dateTime={cur_dt}")

    fig.canvas.draw_idle()

slider.on_changed(on_change)

# --- Hover annotation (shows Object ID of nearest shown point) ---
annot = ax.annotate(
    "",
    xy=(0, 0),
    xytext=(10, 10),
    textcoords="offset points",
    bbox=dict(boxstyle="round", fc="w", alpha=0.9),
    arrowprops=dict(arrowstyle="->"),
)
annot.set_visible(False)

def _update_annot(i):
    annot.xy = (X2[i, 0], X2[i, 1])
    annot.set_text(f"Object ID: {obj_id[i]}")
    annot.get_bbox_patch().set_alpha(0.9)

def on_move(event):
    if event.inaxes != ax:
        if annot.get_visible():
            annot.set_visible(False)
            fig.canvas.draw_idle()
        return

    k = int(slider.val)  # only among currently shown points
    if k <= 0:
        return

    x, y = event.xdata, event.ydata
    if x is None or y is None:
        return

    pts = X2[:k]
    d2 = (pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2
    i = int(np.argmin(d2))

    # threshold in DATA units so it doesn't pop from far away
    xr = ax.get_xlim()[1] - ax.get_xlim()[0]
    yr = ax.get_ylim()[1] - ax.get_ylim()[0]
    thresh2 = (0.015 * max(xr, yr)) ** 2

    if d2[i] < thresh2:
        _update_annot(i)
        annot.set_visible(True)
        fig.canvas.draw_idle()
    else:
        if annot.get_visible():
            annot.set_visible(False)
            fig.canvas.draw_idle()

fig.canvas.mpl_connect("motion_notify_event", on_move)

plt.show()
