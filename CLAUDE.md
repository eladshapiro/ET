# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**ET** is a real-time video analytics and novelty detection system. It processes video streams (RTSP, files, webcams), detects and tracks objects using background subtraction + optional YOLO, classifies events through a multi-stage ML pipeline (XGBoost → TensorRT CNN → Prototype memory), and outputs novelty alerts with video clips.

## Running the System

```bash
# Activate venv
source venv/bin/activate

# Main entry point — launches multi-process pipeline (one process per sensor)
python main.py

# Label collected event clips (GUI)
python eventsReview.py

# Build training dataset from labeled clips
python buildDatasets.py

# Train CNN + XGBoost models
python trainModels.py

# Evaluate classification performance
python calcClassificationResultsMetrics.py
```

## Configuration

**`config.yml`** is the primary config file. It uses a layered override system:
1. `default:` — global defaults for all sensors
2. `machines: <hostname>:` — per-machine overrides (resolved via `socket.gethostname()`)
3. `videoSources: <sensor_id>:` — per-sensor overrides for any config key

`config_loader.py` handles loading and merging. Use `per_sensor(cfg, key, sensor_id)` to read config values with proper fallback. Any config key can be overridden at the per-sensor level.

**`videoSources.py`** is a legacy video source definition file (gitignored). Video sources are now defined in `config.yml` under `videoSources:`.

**`basePath.txt`** contains the root output path. All results go under `<basePath>/outResults/`.

**`classes.json`** defines classification labels with display colors and keyboard shortcuts for labeling.

## Architecture

### Multi-Process Pipeline

```
main.py (orchestrator)
├── VideoPipeline process (sensor 0)
├── VideoPipeline process (sensor 1)
└── VideoPipeline process (sensor N)
```

Each sensor runs an independent `VideoPipeline` (in `videoPipeline.py`) through these stages:

1. **Video Input** (`videostream.py` → `VideoStream`) — async frame reading with queue, GStreamer for RTSP, crop/rescale, EMA noise reduction
2. **Background Subtraction** — OpenCV MOG2 (optional GPU via CUDA), auto-calibrating varThreshold, morphological cleanup
3. **Object Detection** — `mog2_only` mode uses contour extraction from foreground mask; `yolo_only` mode uses Ultralytics YOLO with a stationarity filter
4. **Tracking** (`ocsort.py`) — Kalman filter tracker with IoU/distance-blended association (`association.py`). Fallback: `centroidtracker.py`
5. **Image Classification** — XGBoost noise filter (`xgboost_utils.py`) → TensorRT CNN inference (`tensorRT_utils.py`) → class prediction
6. **Prototype Model** (`proto_model.py`) — online memory-based novelty detection, per-polygon and per-class prototypes
7. **Output** — CSV event logs, video clips, ZMQ publishing to Eyestar (`send_to_eyestar.py`), optional RTSP re-streaming (`mediamtx_server.py`)

### Key Modules

| Module | Purpose |
|---|---|
| `videoPipeline.py` | Core per-sensor detection→tracking→classification pipeline |
| `ocsort.py` | OCSORT multi-object tracker (Kalman filter, 7D state vector) |
| `association.py` | IoU/GIoU/DIoU/CIoU batch association metrics |
| `proto_model.py` | `ProtoObject` — prototype memory for online novelty scoring |
| `display_utils.py` | Bounding box rendering, metadata overlay, state persistence |
| `xgboost_utils.py` | XGBoost inference worker (binary or multiclass mode) |
| `tensorRT_utils.py` | `TensorRTInference` — CUDA/TensorRT CNN wrapper for classification + feature extraction |
| `config_loader.py` | YAML config loading with machine/per-sensor override merging |
| `utils.py` | Frame processing, coordinate transforms, MOG2 calibration, pan/zoom |
| `buildDatasets.py` | Dataset creation with augmentation and class balancing |
| `eventsReview.py` | OpenCV GUI for manually labeling event video clips |
| `GUI_utils.py` | GUI utilities (thumbnail display, button layout, event handling) |
| `plotter_process.py` | Live matplotlib visualization of event rates and novelty scores |
| `send_to_eyestar.py` | ZMQ PUB socket for tracking/novelty data publishing |
| `mediamtx_server.py` | MediaMTX RTSP re-streaming server management |

### Data Flow & Storage

Per-sensor output lives under `outResults/realTime/sensor_<id>/`:
- `Data/documentedEvents.csv` — event logs
- `Data/visualFeatures.csv` — CNN feature vectors
- `Data/proto_*.pkl` — prototype model states, rate/score logs
- `Data/ignore_areas.pkl` — user-defined ignore regions
- `video_clips/` — saved event video clips
- Models stored under `outResults/Models/model_sensor_<id>/` (or `_trt/`)

### Training Pipeline

1. Run system to collect data → video clips saved automatically
2. `eventsReview.py` — manually label clips via GUI (keyboard shortcuts from `classes.json`)
3. `buildDatasets.py` — extract frames, create train/test splits, balance classes
4. `trainModels.py` — train TensorRT CNN + XGBoost, evaluate with confusion matrix
5. Enable inference: set `fusion_classification: true` in `config.yml`

### Novelty Detection (Prototype Model)

The system uses a prototype memory model (`proto_model.py`) for online novelty detection. Two separate models with different purposes:
- **Ended model** (`novelties_ended`): Scores completed events using trajectory features (start/end location, lifeTime, velocity, pathAngle). Long rolling history (configurable, default ~2 weeks).
- **Live model** (`novelties_live`): Scores active events in real-time using the same features. Same rolling history window.

Models retrain periodically (default: every 1 hour, configurable via `noveltyTrainSaveTimeWatchDog`). Per-polygon and per-class sub-models are supported via `per_polygon_proto_model` config.

## Runtime Keyboard Controls

| Key | Action |
|---|---|
| ESC | Exit |
| Space | Train novelty models, save classification data |
| S | Save video clip |
| U | Toggle all YOLO detections display |
| A | Toggle "save all events" mode |
| M | Toggle metadata overlay |
| I | Define ignore rectangle |
| D | Delete ignore rectangle |
| C | Save current config parameters |
| K | Show prototype counts per submodel |
| Ctrl+Click | Display plots for clicked polygon |

## Utility Scripts

See `Instructions.txt` for the full list. Key ones:
- `mog2_investigator.py` — experiment with MOG2 params in isolation
- `save_videoclips_with_overlay.py` — re-render clips with bounding box overlay
- `create_YOLO_dataset.py` — create YOLO-format training dataset
- `simulate_BB_moving_and_tracking_complex.py` — test OCSORT tracker with simulated detections
- `resources_monitor.py` — monitor per-sensor process memory/CPU

## Tech Stack

- Python 3.10, OpenCV (with CUDA/GStreamer), TensorFlow/Keras, TensorRT, PyTorch, XGBoost
- Ultralytics YOLOv8
- NumPy, pandas, scikit-learn, SciPy, matplotlib, CuPy
- ZMQ for inter-system messaging, MediaMTX for RTSP re-streaming
- Multiprocessing (one process per sensor, shared memory for frames)
