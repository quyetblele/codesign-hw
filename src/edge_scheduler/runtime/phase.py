"""Thread-safe lifecycle phase shared by runtime components."""

from threading import Lock


class Phase:
    """Expose the current pipeline phase safely across worker threads."""

    def __init__(self) -> None:
        self._value = "initializing"
        self._lock = Lock()

    def set(self, value: str) -> None:
        """Publish the current phase."""
        with self._lock:
            self._value = value

    def get(self) -> str:
        """Return the most recently published phase."""
        with self._lock:
            return self._value
