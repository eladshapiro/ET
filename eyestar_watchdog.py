#!/usr/bin/env python3
"""eyestar_watchdog.py — read-only monitor of the ET → Eyestar detection feed.

Connects as an *additional* ZMQ SUB to the publisher that main.py binds on
tcp://*:3000 and prints every message exactly as Eyestar receives it. Because
ZMQ PUB fans out to all subscribers, this does not disturb the real Eyestar
subscriber.

Decodes the wire format from send_to_eyestar.py:
  - op_code == "track"      → a classified, non-Background detection
  - op_code == "novelty"    → a novelty/anomaly event
  - op_code == "keep_alive" → heartbeat (counted, not printed line-by-line)

The CLIP class is carried in `pred` = map_class_to_eyestar():
  pred[1] > 0 → Vehicle (conf=pred[1]) ; pred[2] > 0 → Human (conf=pred[2]) ;
  all-zeros  → Other (Animal or anything not Vehicle/Human).

Usage:  python eyestar_watchdog.py [--host 127.0.0.1] [--port 3000]
"""
import argparse
import json
import time

import zmq


def decode_pred(pred):
    """Map the eyestar 5-vector back to a readable (class, confidence)."""
    if not isinstance(pred, (list, tuple)) or len(pred) < 5:
        return ("?", None)
    if pred[1]:
        return ("Vehicle", pred[1])
    if pred[2]:
        return ("Human", pred[2])
    return ("Other(Animal/low-conf)", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=3000)
    ap.add_argument("--beat", type=float, default=15.0,
                    help="seconds between idle heartbeat lines")
    args = ap.parse_args()

    ctx = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt_string(zmq.SUBSCRIBE, "")
    sock.setsockopt(zmq.RCVTIMEO, 1000)
    url = f"tcp://{args.host}:{args.port}"
    sock.connect(url)
    print(f"[watchdog] subscribed to {url} — watching detections (Ctrl-C to stop)", flush=True)

    n_track = n_novelty = n_keepalive = 0
    last_beat = time.monotonic()

    while True:
        try:
            msg = sock.recv_string()
        except zmq.Again:
            now = time.monotonic()
            if now - last_beat >= args.beat:
                state = "publisher LIVE" if n_keepalive else "no heartbeat yet"
                print(f"[watchdog] {state} | tracks={n_track} novelties={n_novelty} "
                      f"keepalive={n_keepalive}", flush=True)
                last_beat = now
            continue

        try:
            d = json.loads(msg)
        except Exception:
            print(f"[watchdog] <undecodable {len(msg)} bytes>", flush=True)
            continue

        op = d.get("op_code", "?")
        ts = d.get("time_stamp", "")
        if op == "track":
            n_track += 1
            cls, conf = decode_pred(d.get("pred"))
            conf_s = f"{conf:.2f}" if isinstance(conf, (int, float)) else "—"
            box = d.get("BOX")
            nov = d.get("novelty_score")
            poly = d.get("polygon")
            thermal = d.get("Thermal")
            track_id = d.get("Label")
            expl = d.get("explanation") or ""
            extra = f" expl={expl!r}" if expl else ""
            print(f"[TRACK ] {ts} class={cls}({conf_s}) id={track_id} "
                  f"novelty={nov} polygon={poly!r} thermal={thermal} box={box}{extra}",
                  flush=True)
        elif op == "novelty":
            n_novelty += 1
            print(f"[NOVEL ] {ts} type={d.get('novelty_type')!r} "
                  f"desc={d.get('description')!r} loc={d.get('location')}", flush=True)
        elif op == "keep_alive":
            n_keepalive += 1
        else:
            print(f"[OTHER ] {ts} op_code={op} keys={list(d.keys())}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[watchdog] stopped.")
