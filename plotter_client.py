# plotter_client.py
import os
import sys
import subprocess
import atexit
import time
import signal

class PlotterClient:
    def __init__(
        self,
        data_dir: str,
        eventlog_dir: str = None,
        bucket_events: int = 10,
        alert_score=None,
        refresh_ms: int = 1000,
    ):
        self.data_dir = data_dir
        self.eventlog_dir = eventlog_dir or data_dir
        self.bucket_events = int(bucket_events)
        self.alert_score = alert_score
        self.refresh_ms = int(refresh_ms)

        # keep one proc per polygon (so windows stay open)
        self.procs = {}  # poly -> Popen
        atexit.register(self.close_all)

    def _start_poly(self, poly: str):
        script_path = os.path.join(os.path.dirname(__file__), "plotter_process.py")
        if not os.path.exists(script_path):
            print(f"[PLOT] plotter_process.py not found: {script_path}")
            return None

        cmd = [
            sys.executable, script_path,
            "--eventlog_dir", self.eventlog_dir,
            "--rate_glob", "proto_rate_log_*.pkl",
            "--score_glob", "proto_score_log_*.pkl",
            "--bucket_events", str(self.bucket_events),
            "--refresh_ms", str(self.refresh_ms),
            "--poly", str(poly),
        ]
        if self.alert_score is not None:
            cmd += ["--alert_score", str(self.alert_score)]

        print("[PLOT] launching:", " ".join(cmd))

        try:
            p = subprocess.Popen(
                cmd,
                stdout=None,
                stderr=None,
                text=True,
                preexec_fn=os.setsid,  # separate process group so we can kill the whole window/process
            )
            return p
        except Exception as e:
            print(f"[PLOT] Failed to start plotter: {e}")
            return None

    def plot_polygon(self, poly: str):
        poly = str(poly).strip()
        if not poly:
            return

        p = self.procs.get(poly)
        if p is not None and p.poll() is None:
            # already open; nothing to do (it auto-refreshes)
            return

        p = self._start_poly(poly)
        if p is not None:
            self.procs[poly] = p

    def plot(self):
        # optional: re-open any dead windows (doesn't touch the ones alive)
        dead = [k for k, p in self.procs.items() if (p is None or p.poll() is not None)]
        for poly in dead:
            self.procs.pop(poly, None)

    def close_all(self):
        for poly, p in list(self.procs.items()):
            try:
                if p is not None and p.poll() is None:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except Exception:
                pass
        self.procs.clear()

    def stop(self):
        self.close_all()
