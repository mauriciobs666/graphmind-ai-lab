"""The time that one `start` has (plan 3.2, "Time")."""

from __future__ import annotations

import time


class Clock:
    """`left(x)`: at most x seconds, and never past the end."""

    def __init__(self, seconds: float):
        self.end = time.monotonic() + seconds

    def left(self, limit: float = float("inf")) -> float:
        return max(0.0, min(limit, self.end - time.monotonic()))
