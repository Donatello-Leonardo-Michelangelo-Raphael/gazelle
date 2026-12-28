"""Run a gaze backend in a short-lived child process.

Why: PyTorch keeps a CUDA context (hundreds of MB) on the GPU for the lifetime of the
process that used it; ``torch.cuda.empty_cache()`` does not release it. Hosting the GPU
backend in a child process that exits when the session ends guarantees the GPU is left
completely empty whenever the app is idle. The main process never imports torch.

Protocol (multiprocessing Pipe + one SharedMemory frame buffer):
    child → parent   ("ready", info) | ("error", text)          once, after start-up
    parent → child   ("shm", name, shape, dtype)                 when the frame size changes
    parent → child   ("frame",)                                  frame already written to shm
    child → parent   ("result", FeatureResult) | ("error", text)
    parent → child   ("quit",)
"""
from __future__ import annotations

import importlib
import logging
import multiprocessing as mp
import os
import threading
import time
from multiprocessing import shared_memory
from typing import Any

import numpy as np

from eyetracker.backends.base import BackendUnavailableError, FeatureResult

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- child side
def _watch_parent() -> None:
    """Exit if the parent process dies, so a crashed app can never strand GPU memory."""
    parent = mp.parent_process()
    while parent is not None:
        time.sleep(1.0)
        if not parent.is_alive():
            os._exit(0)


def _resolve(path: str):
    module_name, attr = path.split(":")
    return getattr(importlib.import_module(module_name), attr)


def _child_main(conn, factory: str, kwargs: dict[str, Any], prepare: str | None = None,
                deferred: bool = False) -> None:  # pragma: no cover - runs in child
    threading.Thread(target=_watch_parent, daemon=True).start()
    prepared = None
    try:
        if prepare:                                     # standby: slow CPU-only work, no CUDA yet
            prepared = _resolve(prepare)(**{k: v for k, v in kwargs.items() if k == "models_dir"})
        if deferred:
            conn.send(("standby", {"pid": os.getpid()}))
            msg = conn.recv()                           # wait for ("start", kwargs) or ("quit",)
            if msg[0] != "start":
                return
            kwargs = {**kwargs, **msg[1]}
        if prepared is not None:
            kwargs = {**kwargs, "prepared": prepared}
        backend = _resolve(factory)(**kwargs)
        info = {"name": getattr(backend, "name", "remote"),
                "feature_names": list(getattr(backend, "feature_names", [])),
                "pid": os.getpid()}
        info.update(getattr(backend, "device_info", {}) or {})
        conn.send(("ready", info))
    except (EOFError, OSError):
        return                                          # parent went away while we were on standby
    except Exception as exc:  # noqa: BLE001 - every start-up failure goes back to the parent
        conn.send(("error", f"{exc}"))
        return

    shm = None
    frame = None
    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            kind = msg[0]
            if kind == "quit":
                break
            if kind == "shm":
                if shm is not None:
                    shm.close()
                shm = shared_memory.SharedMemory(name=msg[1])
                frame = np.ndarray(msg[2], dtype=np.dtype(msg[3]), buffer=shm.buf)
            elif kind == "frame":
                try:
                    conn.send(("result", backend.extract(frame.copy())))
                except Exception as exc:  # noqa: BLE001
                    conn.send(("error", f"{type(exc).__name__}: {exc}"))
            elif kind == "crash":       # used by tests to simulate a hard crash
                os._exit(3)
    finally:
        try:
            backend.close()
        finally:
            if shm is not None:
                frame = None
                shm.close()


# --------------------------------------------------------------------------- parent side
class RemoteBackend:
    """GazeBackend proxy: same `extract()` API, but the work happens in a child process."""

    def __init__(self, factory: str, kwargs: dict[str, Any] | None = None, name: str = "remote",
                 feature_names: list[str] | None = None, ready_timeout: float = 120.0,
                 frame_timeout: float = 5.0, prepare: str | None = None, standby: bool = False):
        """standby=True: the child runs `prepare` (CPU-only warm-up, no GPU memory) and then waits;
        call activate(kwargs) to create the real backend (~1 s), then use it as usual."""
        self.name = name
        self.feature_names = list(feature_names or [])
        self.ready_timeout = ready_timeout
        self.frame_timeout = frame_timeout
        self.info: dict[str, Any] | None = None
        self.standby = standby
        self.activated = not standby
        self.standby_ready = False
        ctx = mp.get_context("spawn")
        self._conn, child_conn = ctx.Pipe()
        self._proc = ctx.Process(target=_child_main, args=(child_conn, factory, kwargs or {}, prepare, standby),
                                 name=f"eyetracker-{name}", daemon=True)
        self._proc.start()
        child_conn.close()
        self._shm: shared_memory.SharedMemory | None = None
        self._shape: tuple[int, ...] | None = None
        self._dtype: str | None = None
        self._closing = False       # set (without the lock) to ask in-flight calls to bail out
        self._closed = False        # resources released
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ lifecycle
    @property
    def pid(self) -> int | None:
        return self._proc.pid

    def is_alive(self) -> bool:
        return self._proc.is_alive()

    def _poll(self, seconds: float, what: str, cancelled=None) -> None:
        """Wait for a message in 0.2 s slices, bailing out early if closed, cancelled or the child died."""
        deadline = time.monotonic() + seconds
        while True:
            if self._closing:
                raise BackendUnavailableError(f"The {self.name} engine was closed")
            if cancelled is not None and cancelled():
                raise BackendUnavailableError(f"{what} cancelled")
            try:
                if self._conn.poll(0.2):
                    return
            except (OSError, EOFError, ValueError) as exc:
                raise BackendUnavailableError(f"The {self.name} engine connection broke") from exc
            if not self._proc.is_alive():
                raise BackendUnavailableError(
                    f"The {self.name} engine process exited (exit code {self._proc.exitcode})")
            if time.monotonic() > deadline:
                raise BackendUnavailableError(f"The {self.name} engine did not respond in time ({what})")

    def _check_standby_message(self) -> None:
        """Consume a pending ("standby", …) notice without blocking."""
        try:
            while not self.standby_ready and self._conn.poll(0):
                kind, payload = self._conn.recv()
                if kind == "standby":
                    self.standby_ready = True
                else:                                   # an early error: keep it for wait_ready
                    self._early = (kind, payload)
                    break
        except (EOFError, OSError, ValueError):
            pass

    def is_standby_ready(self) -> bool:
        """True once a standby child has finished its CPU-side warm-up."""
        with self._lock:
            if not self._closing and not self.standby_ready:
                self._check_standby_message()
            return self.standby_ready and self._proc.is_alive()

    def activate(self, kwargs: dict[str, Any] | None = None) -> None:
        """Turn a standby child into a running engine (it now creates its CUDA context)."""
        with self._lock:
            if self.activated:
                return
            self._conn.send(("start", kwargs or {}))
            self.activated = True

    def wait_ready(self, timeout: float | None = None, cancelled=None) -> dict[str, Any]:
        """Block until the child reports ready. `cancelled()` → True aborts promptly (e.g. tracking stopped)."""
        with self._lock:
            if self.info is not None:
                return self.info
            if self._closing:
                raise BackendUnavailableError(f"The {self.name} engine is closed")
            if not self.activated:
                raise BackendUnavailableError(f"The {self.name} engine is on standby; call activate() first")
            try:
                early = getattr(self, "_early", None)
                if early is not None:
                    kind, payload = early
                else:
                    while True:
                        self._poll(self.ready_timeout if timeout is None else timeout, "start-up", cancelled)
                        kind, payload = self._conn.recv()
                        if kind != "standby":
                            break
                        self.standby_ready = True
            except BackendUnavailableError:
                if self._closing or (cancelled is not None and cancelled()):
                    raise              # stopped on purpose: the owner calls close(); don't block this thread
                self._closing = True
                self._shutdown()       # genuine failure (child died / timed out): clean up now
                raise
            except (EOFError, OSError) as exc:
                self._closing = True
                self._shutdown()
                raise BackendUnavailableError(f"The {self.name} engine process exited during start-up") from exc
            if kind != "ready":
                self._closing = True
                self._shutdown()
                raise BackendUnavailableError(str(payload))
            self.info = payload
            if payload.get("feature_names"):
                self.feature_names = list(payload["feature_names"])
            log.info("%s engine ready in child pid %s: %s", self.name, payload.get("pid"),
                     {k: v for k, v in payload.items() if k != "feature_names"})
            return payload

    def close(self) -> None:
        """Ask the child to exit (kill it if it doesn't) → its GPU memory is released. Thread-safe, idempotent."""
        self._closing = True              # any wait_ready/extract in another thread bails out within ~0.2 s
        with self._lock:
            self._shutdown()

    def _shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._conn.send(("quit",))
        except (OSError, BrokenPipeError, EOFError, ValueError):
            pass
        self._proc.join(3.0)
        if self._proc.is_alive():
            log.warning("%s engine did not exit; killing it", self.name)
            self._proc.kill()
            self._proc.join(2.0)
        self._conn.close()
        if self._shm is not None:
            self._shm.close()
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
            self._shm = None

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ work
    def _ensure_shm(self, frame: np.ndarray) -> None:
        if self._shm is not None and frame.shape == self._shape and frame.dtype.str == self._dtype:
            return
        old = self._shm
        self._shm = shared_memory.SharedMemory(create=True, size=max(frame.nbytes, 1))
        self._shape, self._dtype = frame.shape, frame.dtype.str
        self._conn.send(("shm", self._shm.name, self._shape, self._dtype))
        if old is not None:
            old.close()
            try:
                old.unlink()
            except FileNotFoundError:
                pass

    def extract(self, frame: np.ndarray) -> FeatureResult:
        with self._lock:
            self.wait_ready()
            frame = np.ascontiguousarray(frame)
            try:
                self._ensure_shm(frame)
                np.ndarray(frame.shape, frame.dtype, buffer=self._shm.buf)[...] = frame
                self._conn.send(("frame",))
                self._poll(self.frame_timeout, "frame")
                kind, payload = self._conn.recv()
            except (EOFError, OSError, BrokenPipeError, ValueError) as exc:
                raise BackendUnavailableError(f"The {self.name} engine process crashed") from exc
            if kind == "result":
                return payload
            raise BackendUnavailableError(f"{self.name} engine error: {payload}")

    def _simulate_crash(self) -> None:
        """Test hook: make the child die abruptly."""
        self._conn.send(("crash",))
