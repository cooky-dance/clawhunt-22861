"""A CPU time budget for one operation on an untrusted file."""

from __future__ import annotations

import time

from .errors import CheckpointError

# Below the 15 seconds that an operation may take, leaving room for the rest.
_CPU_SECONDS = 12.0


class Deadline:
    """Reject files whose processing takes more CPU time than is allowed."""

    def __init__(self) -> None:
        self._end = time.thread_time() + _CPU_SECONDS

    def check(self) -> None:
        if time.thread_time() > self._end:
            raise CheckpointError("checkpoint takes too long to process")
