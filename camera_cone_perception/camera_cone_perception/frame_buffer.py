"""Single-slot, thread-safe "latest frame" buffer.

The camera callback writes every incoming frame into the slot, overwriting the
previous one. The inference timer takes whatever is in the slot. Any frame that
is overwritten before inference picks it up is counted as dropped, so the
detector always works on the newest image and never builds a backlog.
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
        self._lock = threading.Lock()
        self._frame: Optional[BufferedFrame] = None
        self.received = 0
        self.dropped_overwritten = 0
        self.dropped_stale = 0
        self.taken = 0

    def put(self, msg: Any) -> bool:
        """Store ``msg`` as the newest frame. Returns True if a frame was dropped."""
        with self._lock:
            dropped = self._frame is not None
            if dropped:
                self.dropped_overwritten += 1
            self._frame = BufferedFrame(msg, self._clock())
            self.received += 1
            return dropped

    def take(self, max_age_s: float = 0.0) -> Optional[BufferedFrame]:
        """Pop the newest frame, or None if there is none (or it is too old).

        ``max_age_s`` <= 0 disables the staleness check.
        """
        with self._lock:
            frame, self._frame = self._frame, None
            if frame is None:
                return None
            if max_age_s > 0 and (self._clock() - frame.received_at) > max_age_s:
                self.dropped_stale += 1
                return None
            self.taken += 1
            return frame

    @property
    def dropped(self) -> int:
        return self.dropped_overwritten + self.dropped_stale
