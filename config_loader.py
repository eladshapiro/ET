# config_loader.py
from pathlib import Path
import copy
import types
import yaml


def deep_update(base: dict, overrides: dict) -> dict:
    """
    Recursively merge two dicts (overrides win).
    """
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path = "config.yml") -> types.SimpleNamespace:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file '{path}' not found")

    with path.open("r") as f:
        raw = yaml.safe_load(f) or {}

    # 1) defaults
    cfg = copy.deepcopy(raw.get("default", {}) or {})

    # 2) overrides
    overrides = raw.get("overrides", {}) or {}
    cfg = deep_update(cfg, overrides)

    # >>> INSERT step 2 here: normalize weights keys <<<
    single = cfg.pop("weights", None)
    if single is not None:
        cfg.setdefault("noveltyWeights", single)

    # 3) normalize videoSources
    vs = cfg.get("videoSources")
    if not isinstance(vs, dict):
        vs = {}
        cfg["videoSources"] = vs
    sensors = list(vs.keys())  # keep YAML order

    _VIDEO_EXTS = {'.avi', '.mp4', '.mov', '.mkv', '.ts', '.wmv', '.flv', '.webm'}

    for sid, entry in vs.items():
        if not isinstance(entry, dict):
            raise ValueError(f"videoSources[{sid}] must be a dict, got {type(entry)}")
        entry.setdefault("model", None)
        if "source" not in entry:
            raise ValueError(f"videoSources[{sid}] is missing required 'source' key")

        # Expand folder paths to sorted list of video files
        src = entry["source"]
        if isinstance(src, str):
            src = [src]
        if isinstance(src, list):
            expanded = []
            for item in src:
                if isinstance(item, str) and Path(item).is_dir():
                    folder_files = sorted(
                        str(f) for f in Path(item).iterdir()
                        if f.is_file() and f.suffix.lower() in _VIDEO_EXTS
                    )
                    if not folder_files:
                        raise ValueError(
                            f"videoSources[{sid}]: folder '{item}' contains no video files"
                        )
                    expanded.extend(folder_files)
                else:
                    expanded.append(item)
            entry["source"] = expanded if len(expanded) > 1 else expanded[0]

    cfg["sensorsID"] = sensors

    # >>> INSERT step 3 here: validation (global level) <<<
    def _validate_weights(labels_key, weights_key, where="global"):
        labels = cfg.get(labels_key) or []
        weights = cfg.get(weights_key) or []
        if labels and weights and len(labels) != len(weights):
            raise ValueError(
                f"{where}: {weights_key} length ({len(weights)}) != {labels_key} length ({len(labels)})"
            )

    _validate_weights("noveltyFeaturesLabels", "noveltyWeights")

    # 4) build fully-resolved per-sensor views (global -> per-source overrides)
    global_base = {k: copy.deepcopy(v) for k, v in cfg.items() if k != "videoSources"}
    per_sensor = {}
    meta_keys = {"source", "model"}

    for sid, src in vs.items():
        merged = copy.deepcopy(global_base)
        src_overrides = {k: v for k, v in src.items() if k not in meta_keys}
        merged = deep_update(merged, src_overrides)
        merged["videoSource"] = {"source": src.get("source"), "model": src.get("model")}
        merged["sensorID"] = sid

        # >>> optional: per-sensor validation <<<
        _validate_weights("noveltyFeaturesLabels", "noveltyWeights", where=f"sensor {sid}")

        per_sensor[sid] = types.SimpleNamespace(**merged)

    out = types.SimpleNamespace(**cfg)
    out.per_sensor = per_sensor
    return out


def per_sensor(cfg, key, sensor_id):
    """
    Read a config value for a specific sensor:
    - Prefer cfg.per_sensor[sensor_id].<key>
    - Else fall back to global cfg.<key>
    """
    ps = getattr(cfg, "per_sensor", None)
    if ps and sensor_id in ps and hasattr(ps[sensor_id], key):
        return getattr(ps[sensor_id], key)
    if hasattr(cfg, key):
        return getattr(cfg, key)
    raise AttributeError(f"Config key '{key}' not found (sensor {sensor_id})")
