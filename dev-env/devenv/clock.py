"""The time that one `start` has (plan 3.2, "Time")."""

from __future__ import annotations

import time

# The least for one question to Docker or systemd. With what is left in the last moment instead, a
# passed limit would read as "does not answer".
LOOK_S = 5


class Clock:
    """`left(x)`: at most x seconds, and never past the end."""

    def __init__(self, seconds: float):
        self.end = time.monotonic() + seconds

    def left(self, limit: float = float("inf")) -> float:
        return max(0.0, min(limit, self.end - time.monotonic()))
