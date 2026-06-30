# mediamtx_server.py
import atexit
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

BIN = Path("./mediamtx/mediamtx")              # adjust if needed
CFG = Path("./mediamtx/mediamtx.yml")
HOST = "127.0.0.1"
RTSP_PORT = 8554
READINESS_TIMEOUT_SEC = 15

# Optional: write server logs here (None -> inherit parent stdio)
LOG_PATH = Path("./mediamtx/mediamtx.out.log")

_proc = None          # our child process if we spawned one
_owned_lock = None    # file descriptor if we took the lock


def _port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, port)) == 0


def _wait_ready(timeout: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _port_open(HOST, RTSP_PORT):
            return True
        time.sleep(0.2)
    return False


def _shutdown():
    global _proc, _owned_lock
    if _proc is None:
        return  # we didn't spawn it
    try:
        # Kill the whole group we created (Unix)
        if hasattr(os, "killpg"):
            os.killpg(_proc.pid, signal.SIGTERM)
        else:
            _proc.terminate()
    except ProcessLookupError:
        pass

    # wait a bit
    deadline = time.time() + 2.0
    while _proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)

    if _proc.poll() is None:
        try:
            if hasattr(os, "killpg"):
                os.killpg(_proc.pid, signal.SIGKILL)
            else:
                _proc.kill()
        except ProcessLookupError:
            pass

    _proc = None

    # release lock by closing fd
    if _owned_lock is not None:
        try:
            os.close(_owned_lock)
        except Exception:
            pass
        _owned_lock = None


def _acquire_lock(lock_path="/tmp/mediamtx.single.lock"):
    """
    Best-effort single-instance guard across processes.
    If lock is held, we assume another instance manages MediaMTX.
    """
    global _owned_lock
    try:
        import fcntl  # only on Unix
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _owned_lock = fd
        return True
    except Exception:
        # Could not take the lock; someone else has it
        return False


def start_once(bin_path: Path = BIN, cfg_path: Path = CFG, log_path: Path | None = LOG_PATH):
    """
    Start MediaMTX exactly once for the whole app/process set.
    - If RTSP port is already open, do nothing (server is up).
    - Else, take a file lock and spawn the server.
    - Registers an atexit shutdown for the process we spawned.

    Returns:
        dict with:
          - 'spawned': bool (did we spawn it)
          - 'pid': int | None (PID if spawned)
          - 'url': str (base RTSP url)
    Raises:
        RuntimeError on failure to spawn / readiness timeout.
    """
    global _proc

    # If already up (systemd/docker/another app), don't spawn.
    if _port_open(HOST, RTSP_PORT):
        return {"spawned": False, "pid": None, "url": f"rtsp://{HOST}:{RTSP_PORT}"}

    # Try to become the owner that spawns the server.
    i_am_owner = _acquire_lock()

    if not i_am_owner:
        # Someone else will/has spawned it; wait for readiness to avoid a race.
        if not _wait_ready(READINESS_TIMEOUT_SEC):
            raise RuntimeError("MediaMTX not ready and lock is held by another process")
        return {"spawned": False, "pid": None, "url": f"rtsp://{HOST}:{RTSP_PORT}"}

    # We are the owner; spawn MediaMTX.
    if not bin_path.exists():
        raise RuntimeError(f"MediaMTX binary not found at {bin_path}")
    if not cfg_path.exists():
        raise RuntimeError(f"MediaMTX config not found at {cfg_path}")

    stdout = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stdout = open(log_path, "ab", buffering=0)

    # Start in its own process group for clean termination (Unix).
    preexec = os.setsid if hasattr(os, "setsid") else None

    _proc = subprocess.Popen(
        [str(bin_path), str(cfg_path)],
        stdout=stdout if stdout is not None else subprocess.PIPE,
        stderr=subprocess.STDOUT if stdout is None else subprocess.STDOUT,
        preexec_fn=preexec  # None on Windows
    )

    # Wait for RTSP to open
    if not _wait_ready(READINESS_TIMEOUT_SEC):
        # Dump a small bootstrap log if we captured it to PIPE
        if stdout is None and _proc.stdout:
            try:
                boot = _proc.stdout.read(4096).decode(errors="ignore")
                sys.stderr.write("[mediamtx boot]\n" + boot + "\n")
            except Exception:
                pass
        _shutdown()
        raise RuntimeError("MediaMTX failed to become ready")

    atexit.register(_shutdown)
    return {"spawned": True, "pid": _proc.pid, "url": f"rtsp://{HOST}:{RTSP_PORT}"}
