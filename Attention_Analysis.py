import pandas as pd
import numpy as np
import torch
import math
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from collections import defaultdict
from itertools import combinations
from tqdm import tqdm

# -------------------------
# Load data including objectID, User Class, and inference_frames
# -------------------------
path = "/home/eliran/Desktop/anomalyResults/outResults/realTime/Dataset/Ch_0/motion_modality.csv"
# and remove Background rows
raw_df = pd.read_csv(path)[["cX", "cY", "instantaneous_vX", "instantaneous_vY", "time_stamp", "User Class"]]
# Drop any "Background" class entries
raw_df = raw_df[raw_df["User Class"] != "Background"]
# Sort by timestamp and reset index
df = raw_df.sort_values("time_stamp").reset_index(drop=True)

# -------------------------
# Compute categorical and time features
# -------------------------
# Encode class labels to integer codes (no normalization)
df["class_id"] = df["User Class"].astype("category").cat.codes
df['delta_t']   = df['time_stamp'].diff().fillna(0)
df['t_rel']     = df['time_stamp'] - df['time_stamp'].iloc[0]

# -------------------------
# Separate and normalize continuous features
# -------------------------
CONT_FEATURES = ["cX", "cY", "instantaneous_vX", "instantaneous_vY"]
cont_cols = CONT_FEATURES + ["delta_t"]
cont_data = df[cont_cols].to_numpy()
cont_means = cont_data.mean(axis=0)
cont_stds  = cont_data.std(axis=0)
cont_stds[cont_stds == 0] = 1.0
cont_norm  = (cont_data - cont_means) / cont_stds

# Extract arrays
class_arr  = df['class_id'].to_numpy()
t_rel_arr  = df['t_rel'].to_numpy()
obj_arr    = df['objectID'].to_numpy()
frame_arr  = df['inference_frames'].to_numpy()

# -------------------------
# Build sliding windows
# -------------------------
window_size = 128
cont_windows   = sliding_window_view(cont_norm, window_shape=(window_size, cont_norm.shape[1]))[:,0,:,:]
class_windows  = sliding_window_view(class_arr, window_shape=window_size)
time_windows   = sliding_window_view(t_rel_arr, window_shape=window_size)
object_windows = sliding_window_view(obj_arr, window_shape=window_size)
frame_windows  = sliding_window_view(frame_arr, window_shape=window_size)
num_windows    = cont_windows.shape[0]
print(f"Constructed {num_windows} windows of length {window_size}")

# -------------------------
# Load pre-trained model
# -------------------------
from motion_bert_pretraining import MotionBertModel
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MotionBertModel().to(device)
try:
    state = torch.load('motion_bert_best.pt', map_location=device, weights_only=True)
except TypeError:
    state = torch.load('motion_bert_best.pt', map_location=device)
model.load_state_dict(state)
model.eval()

# -------------------------
# Helper: compute average attention map for one window
# -------------------------
def extract_avg_attention(cont_feats, class_ids, t_rel):
    x_cont = model.layer_norm(cont_feats.to(device))
    cont_e = model.cont_proj(x_cont)
    cls_e  = model.cls_embed(class_ids.to(device))
    x = torch.cat([cont_e, cls_e], dim=-1)
    x = x + model.sinusoidal_pe(t_rel.to(device))
    attn_maps = []
    for layer in model.transformer.layers:
        attn_out, attn_w = layer.self_attn(
            x, x, x, need_weights=True, average_attn_weights=False
        )
        avg_w = attn_w.mean(dim=1).squeeze(0).detach().cpu().numpy()
        attn_maps.append(avg_w)
        x = layer.dropout1(attn_out) + x
        x = layer.norm1(x)
        ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
        x = layer.dropout2(ff) + x
        x = layer.norm2(x)
    combined = np.mean(np.stack(attn_maps, axis=0), axis=0)
    return combined

# -------------------------
# Compute max-min diff and record frames for each object pair
# -------------------------
stats = defaultdict(lambda: {'max_val': -np.inf, 'min_val': np.inf,
                              'max_loc': None,   'min_loc': None})
# Single-pass over windows
for i in tqdm(range(num_windows), desc="Processing windows"):
    objs = object_windows[i]
    unique_ids = np.unique(objs)
    if unique_ids.size < 2:
        continue
    cf = torch.tensor(cont_windows[i:i+1], dtype=torch.float32)
    cid = torch.tensor(class_windows[i:i+1], dtype=torch.long)
    tr = torch.tensor(time_windows[i:i+1], dtype=torch.float32)
    combined = extract_avg_attention(cf, cid, tr)
    frames = frame_windows[i]
    # For each pair in this window
    for objA, objB in combinations(unique_ids, 2):
        idxA = np.where(objs == objA)[0]
        idxB = np.where(objs == objB)[0]
        cross = combined[np.ix_(idxA, idxB)]
        wmax = cross.max()
        wmin = cross.min()
        # locate positions
        pos_max = np.unravel_index(np.argmax(cross), cross.shape)
        pos_min = np.unravel_index(np.argmin(cross), cross.shape)
        frame_max = (frames[idxA[pos_max[0]]], frames[idxB[pos_max[1]]])
        frame_min = (frames[idxA[pos_min[0]]], frames[idxB[pos_min[1]]])
        key = (objA, objB)
        if wmax > stats[key]['max_val']:
            stats[key].update({'max_val': wmax, 'max_loc': frame_max})
        if wmin < stats[key]['min_val']:
            stats[key].update({'min_val': wmin, 'min_loc': frame_min})

# Find best pair by largest max-min difference
best_pair, best_diff, best_info = None, -np.inf, None
for pair, vals in stats.items():
    if vals['max_val'] > -np.inf:
        diff = vals['max_val'] - vals['min_val']
        if diff > best_diff:
            best_diff = diff
            best_pair = pair
            best_info = vals

# Report the results including inference frame info
print(f"Best pair: {best_pair}")
print(f"Max attention: {best_info['max_val']} at frames {best_info['max_loc']}")
print(f"Min attention: {best_info['min_val']} at frames {best_info['min_loc']}")
