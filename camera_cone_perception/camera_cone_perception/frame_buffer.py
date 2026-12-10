"""Single-slot, thread-safe "latest frame" buffer.

The camera callback writes every incoming frame into the slot, overwriting the
previous one. The inference worker takes whatever is in the slot (blocking
until a frame arrives if the slot is empty). Any frame that is overwritten
before the worker picks it up is counted as dropped, so the detector always
works on the newest image and never builds a backlog.
"""

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class BufferedFrame:
    msg: Any
    received_at: float  # monotonic seconds


class LatestFrameBuffer:

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._cond = threading.Condition()
        self._frame: Optional[BufferedFrame] = None
        self._closed = False
        self.received = 0
        self.dropped_overwritten = 0
        self.dropped_stale = 0
        self.taken = 0

    def put(self, msg: Any) -> bool:
        """Store ``msg`` as the newest frame. Returns True if a frame was dropped."""
        with self._cond:
            dropped = self._frame is not None
            if dropped:
                self.dropped_overwritten += 1
            self._frame = BufferedFrame(msg, self._clock())
            self.received += 1
            self._cond.notify()
            return dropped

    def _pop_locked(self, max_age_s: float) -> Optional[BufferedFrame]:
        frame, self._frame = self._frame, None
        if frame is None:
            return None
        if max_age_s > 0 and (self._clock() - frame.received_at) > max_age_s:
            self.dropped_stale += 1
            return None
        self.taken += 1
        return frame

    def take(self, max_age_s: float = 0.0) -> Optional[BufferedFrame]:
        """Pop the newest frame without blocking; None if there is none (or it is too old).

        ``max_age_s`` <= 0 disables the staleness check.
        """
        with self._cond:
            return self._pop_locked(max_age_s)

    def wait_take(self, timeout_s: float, max_age_s: float = 0.0) -> Optional[BufferedFrame]:
        """Like :meth:`take`, but blocks up to ``timeout_s`` for a frame to arrive.

        Returns None on timeout, when the frame was stale, or after :meth:`close`.
        """
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while self._frame is None and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            if self._closed:
                return None
            return self._pop_locked(max_age_s)

    def close(self):
        """Wake up and release any thread blocked in :meth:`wait_take`."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def dropped(self) -> int:
        return self.dropped_overwritten + self.dropped_stale
