#!/usr/bin/env bash
# Precompute every heavy, cross-session cache (CLIP embeddings + pooled shards,
# ReID adjacency + Find-Uniques + Find-Identicals clusters) for every sensor in
# a results folder, so eventsReview.py opens with no first-use waits.
#
# Usage:
#   ./prewarm_caches.sh                         # default realTime folder, all sensors
#   ./prewarm_caches.sh /path/to/outResults/realTime_parking_long
#   ./prewarm_caches.sh <results_dir> 0 2       # only sensors 0 and 2
#
# Notes:
#   * eventsReview's single-instance lock means this will refuse to run while a
#     GUI is open on the same results folder — close it first.
#   * Needs the venv's Python (CLIP model + GPU). Safe to run nightly via cron.
set -u
cd "$(dirname "$0")"
PY=./venv/bin/python

RESULTS="${1:-}"
shift || true
SENSORS=("$@")

if [[ -z "$RESULTS" ]]; then
    # Fall back to the default realTime folder under basePath.txt.
    BASE="$(head -n1 basePath.txt 2>/dev/null)"
    RESULTS="${BASE%/}/outResults/realTime"
fi

if [[ ! -d "$RESULTS" ]]; then
    echo "Results folder not found: $RESULTS" >&2
    exit 1
fi

# Discover sensors if none were given explicitly.
if [[ ${#SENSORS[@]} -eq 0 ]]; then
    for d in "$RESULTS"/sensor_*/; do
        [[ -d "$d" ]] || continue
        b="$(basename "$d")"
        SENSORS+=("${b#sensor_}")
    done
fi

if [[ ${#SENSORS[@]} -eq 0 ]]; then
    echo "No sensor_<id> folders found under: $RESULTS" >&2
    exit 1
fi

echo "Prewarming $RESULTS  sensors: ${SENSORS[*]}"
for s in "${SENSORS[@]}"; do
    echo "============================================================"
    echo "  sensor $s"
    echo "============================================================"
    "$PY" eventsReview.py --prewarm --results "$RESULTS" --sensor "$s" || {
        echo "[prewarm] sensor $s exited non-zero (continuing)" >&2
    }
done
echo "All sensors prewarmed."
