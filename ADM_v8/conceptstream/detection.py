"""Online combined drift detection with two staggered window pairs."""

from collections import deque
from dataclasses import dataclass
from random import Random
from typing import Callable, Iterable, Iterator

from .model import ChunkModel, Record, Vector, compareCenters, fitChunk
from .window import MAX_WINDOW_ITERATIONS, RollingFits, WindowFit

WINDOWS = (25, 100)
THRESHOLD = 0.8
COOLDOWN = 100
MATCH_LIMIT = 200
FIRST_CHECK = 2 * min(WINDOWS) - 1


class AlertCooldown:
    def __init__(self, documents: int):
        self.documents = documents
        self.last_alert: int | None = None

    def getSuppressingAlert(self, index: int) -> int | None:
        """Return the earlier alert if suppressed. Otherwise record this emission."""
        if self.last_alert is not None and index - self.last_alert < self.documents:
            return self.last_alert
        self.last_alert = index
        return None


    suppressing_alert = getSuppressingAlert


@dataclass(frozen=True)
class DetectionCheck:
    event: dict
    alert_model: ChunkModel | None
    alert_labels: tuple[str, ...]


class CombinedDetector:
    def __init__(self, *, seed: int = 42, trace: bool = False, rolling: bool = False):
        self._index = -1
        self._documents = deque(maxlen=max(WINDOWS))
        self._models: dict[int, deque[ChunkModel | WindowFit]] = {size: deque(maxlen=size) for size in WINDOWS}
        # A phase advances independently, as in the staggered-window experiment.
        self._randomByPhase = {size: [Random(seed) for _ in range(size)] for size in WINDOWS}
        self._cooldown = AlertCooldown(COOLDOWN)
        self._trace = trace
        self._rolling = RollingFits(2 * max(WINDOWS)) if rolling else None

    def observe(self, vector: Vector, label: str) -> DetectionCheck | None:
        """Fit from arrived records and check both sizes at this document position."""
        self._index += 1
        index = self._index
        if self._rolling is not None:
            self._rolling.addDocument(index, vector)
        self._documents.append((vector, label))
        if len(self._documents) < min(WINDOWS):
            return None
        vectors, labels = zip(*self._documents)
        checks = []
        emitted = None
        alertModel = None
        alertLabels = ()
        suppressed = []
        for size in WINDOWS:
            if len(self._documents) < size:
                break
            start = index - size + 1
            rows, rowLabels = list(vectors[-size:]), list(labels[-size:])
            rng = self._randomByPhase[size][start % size]
            if self._rolling is None:
                current = fitChunk(start, rows, rowLabels, rng, MAX_WINDOW_ITERATIONS)
            else:
                current = self._rolling.fitWindow(start, rows, rowLabels, rng)
            history = self._models[size]
            if len(history) == size:
                if self._rolling is None:
                    similarities, bestMatches, distance = compareCenters(current, history[0], trace=self._trace)
                else:
                    similarities, bestMatches, distance = self._rolling.compareWindows(
                        current, history[0], THRESHOLD, trace=self._trace,
                    )
                alert = distance is not None and distance >= THRESHOLD
                check = {"window": size, "distance": distance, "alert": alert}
                if self._trace:
                    check.update(center_cosines=similarities, best_cosines=bestMatches)
                checks.append(check)
                if alert:
                    candidate = {"index": index, "window": size, "distance": distance, "alert": True}
                    earlier = self._cooldown.getSuppressingAlert(index)
                    if earlier is None:
                        emitted = candidate
                        alertModel = current.getModel() if isinstance(current, WindowFit) else current
                        alertLabels = labels[-size:]
                    else:
                        suppressed.append(candidate | {"suppressed_by": earlier})
            history.append(current)
        if checks:
            best = max((check["distance"] for check in checks if check["distance"] is not None), default=None)
            event = {"event": "combined_drift", "index": index, "distance": best, "alert": emitted is not None,
                     "checks": checks, "emitted": emitted, "suppressed": suppressed}
            return DetectionCheck(event, alertModel, alertLabels)
        return None


def combinedDrift(
    records: Iterable[Record], encode: Callable[[str], Vector], *, seed: int = 42,
) -> Iterator[dict]:
    detector = CombinedDetector(seed=seed)
    for record in records:
        check = detector.observe(encode(record.text), record.label)
        if check is not None:
            yield check.event


# Public names retained for existing callers.
combined_drift = combinedDrift
