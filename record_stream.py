"""
Record raw RTSP stream from source 0 in chunks.
Usage:  python record_stream.py [--chunk_min 5] [--max_chunks 0]

Uses FFmpeg directly for both reading and writing — no OpenCV, no CPU
decoding. The stream is remuxed (compressed packets copied as-is) so
CPU/GPU load is near zero and won't interfere with other processes.
"""
import os
import argparse
import signal
import subprocess
import shutil
import time
from datetime import datetime


RTSP_URL = "rtsp://10.199.240.211:8554/rtsp/1"
OUT_DIR = os.path.expanduser("~/Documents/stream_recordings")


def record_chunk(fpath, chunk_sec):
    """Record one chunk by remuxing the RTSP stream directly."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-rtsp_transport", "tcp",
        "-use_wallclock_as_timestamps", "1",
        "-i", RTSP_URL,
        "-c", "copy",            # remux — no decode, no encode
        "-t", str(chunk_sec),
        "-movflags", "+faststart",
        fpath,
    ]
    return subprocess.Popen(cmd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk_min", type=float, default=5, help="Chunk duration in minutes")
    parser.add_argument("--max_chunks", type=int, default=0, help="Stop after N chunks (0=unlimited)")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        print("ERROR: ffmpeg not found in PATH")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    chunk_sec = args.chunk_min * 60

    print(f"Mode: direct remux (copy codec, no CPU decode/encode)")
    print(f"Source: {RTSP_URL}")
    print(f"Chunk duration: {args.chunk_min} min, saving to {OUT_DIR}")

    chunk_idx = 0
    try:
        while True:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"chunk_{chunk_idx:03d}_{ts}.mp4"
            fpath = os.path.join(OUT_DIR, fname)

            print(f"Recording chunk {chunk_idx}: {fname}")
            t0 = time.time()
            proc = record_chunk(fpath, chunk_sec)

            try:
                proc.wait()
            except KeyboardInterrupt:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=5)
                if os.path.exists(fpath):
                    size_mb = os.path.getsize(fpath) / (1024 * 1024)
                    elapsed = time.time() - t0
                    print(f"  -> Saved partial chunk: {fpath} ({elapsed:.0f}s, {size_mb:.1f} MB)")
                raise

            if proc.returncode != 0:
                print(f"WARNING: ffmpeg exited with code {proc.returncode}")

            if os.path.exists(fpath):
                size_mb = os.path.getsize(fpath) / (1024 * 1024)
                elapsed = time.time() - t0
                print(f"  -> Saved {fpath} ({elapsed:.0f}s, {size_mb:.1f} MB)")
            else:
                print(f"ERROR: {fpath} not created")

            chunk_idx += 1
            if args.max_chunks > 0 and chunk_idx >= args.max_chunks:
                print(f"Reached max_chunks={args.max_chunks}, stopping.")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    print("Done.")


if __name__ == "__main__":
    main()
