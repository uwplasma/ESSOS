"""Progress lines for long waits, on standard error: how long the wait has lasted and each long XLA compilation.

Library calls print nothing unless asked (``Tracing(progress=True)``, the command line); this module only formats and
times what the caller chose to report.
"""
import sys
import threading
import time

_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"  # JAX 0.6.2 to 0.12, recorded after each compilation
_active = []  # running heartbeats, innermost last; a compilation is reported by the innermost
_listening = False
_lock = threading.Lock()  # guards _active, _listening and the counters; compilations may end on other threads


def _on_duration(event, duration, *args, **kwargs):
    if event == _COMPILE_EVENT:
        with _lock:
            beat = _active[-1] if _active else None
            if beat is not None:
                beat.compile_s += duration
                beat.compiles += 1
        if beat is not None and duration >= beat.min_compile_s:
            beat.say(f"compiled in {duration:.1f} s, ending {clock(beat.elapsed)} into the wait")


def clock(seconds):
    """``seconds`` as ``42 s``, ``3 min 05 s`` or ``1 h 02 min``."""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds // 60 % 60:02d} min"


class Heartbeat:
    """``with Heartbeat("tracing"):`` writes ``tracing: 1 min 20 s elapsed`` every ``every`` seconds of the wait, with
    the compilation time so far, and ``tracing: compiled in 41.2 s, ending 47 s into the wait`` when an XLA
    compilation of at least ``min_compile_s`` ends inside it. JAX reports a compilation only when it ends, after the
    tracing and lowering that precede it, so the line follows any beat that fell during the compilation. A wait shorter than ``every`` without such a compilation prints nothing.
    ``elapsed``, ``compile_s`` and ``compiles`` are kept after the block."""

    def __init__(self, label, every=20.0, min_compile_s=1.0, stream=None):
        self.label, self.every, self.min_compile_s, self.stream = label, every, min_compile_s, stream
        self.compile_s, self.compiles, self._start, self._end = 0.0, 0, None, None

    @property
    def elapsed(self):
        return (self._end or time.perf_counter()) - self._start

    def __enter__(self):
        global _listening
        with _lock:
            if not _listening:
                import jax.monitoring
                jax.monitoring.register_event_duration_secs_listener(_on_duration)
                _listening = True
        self._start, self._end = time.perf_counter(), None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, name=f"essos heartbeat: {self.label}", daemon=True)
        self._thread.start()
        with _lock:
            _active.append(self)
        return self

    def __exit__(self, *exc):
        self._end = time.perf_counter()
        self._stop.set()
        self._thread.join()
        with _lock:
            _active.remove(self)
        return False

    def _beat(self):
        while not self._stop.wait(self.every):
            compiling = f", {clock(self.compile_s)} of it compiling" if self.compile_s >= 1 else ""
            self.say(f"{clock(self.elapsed)} elapsed{compiling}")

    def say(self, text):
        print(f"{self.label}: {text}", file=self.stream or sys.stderr)
