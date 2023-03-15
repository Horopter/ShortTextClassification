"""Document distance, chunk clustering, classification, and drift detection."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import islice
from math import fsum, sqrt
from random import Random
from time import perf_counter
from typing import Callable, Iterable, Iterator, Mapping

import numpy as np
from scipy.sparse import csr_matrix, diags

Coordinate = tuple[str, str]
Vector = Mapping[Coordinate, float]


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    label: str


@dataclass(frozen=True)
class Settings:
    chunk_size: int = 100
    drift_threshold: float = 0.8
    neighbors: int = 5
    history: int = 10
    seed: int = 42
    max_iterations: int = 100
    reset_on_drift: bool = True

    def __post_init__(self) -> None:
        if min(self.chunk_size, self.neighbors, self.history, self.max_iterations) < 1:
            raise ValueError("Chunk size, neighbors, history, and iteration limit must be positive")
        if not 0 <= self.drift_threshold <= 1:
            raise ValueError("Drift threshold must be between 0 and 1")


@dataclass(frozen=True)
class Center:
    vector: Vector
    label: str
    size: int
    seed_label: str
    norm: float


@dataclass(frozen=True)
class ChunkModel:
    chunk: int
    centers: tuple[Center, ...]
    iterations: int
    converged: bool


def norm(vector: Vector) -> float:
    return sqrt(fsum(weight * weight for weight in vector.values()))


def cosine(left: Vector, right: Vector, denominator: float | None = None) -> float:
    """Equation 2 over compound sense/concept coordinates."""
    if denominator is None:
        denominator = norm(left) * norm(right)
    if not denominator:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = fsum(weight * right.get(key, 0.0) for key, weight in left.items())
    return min(1.0, max(0.0, dot / denominator))


def _getSparseRows(vectors: list[Vector]) -> tuple[csr_matrix, list[Coordinate]]:
    columns = sorted({key for vector in vectors for key in vector})
    indices = {key: index for index, key in enumerate(columns)}
    rowOffsets = [0]
    data = []
    coordinates = []
    for vector in vectors:
        for key, weight in vector.items():
            coordinates.append(indices[key])
            data.append(weight)
        rowOffsets.append(len(data))
    matrix = csr_matrix((data, coordinates, rowOffsets), shape=(len(vectors), len(columns)))
    return matrix, columns


def _getNormalizedRows(matrix: csr_matrix) -> csr_matrix:
    lengths = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    factors = np.divide(1.0, lengths, out=np.zeros_like(lengths), where=lengths > 0)
    return (diags(factors) @ matrix).tocsr()


def fitChunk(
    chunk: int, vectors: list[Vector], labels: list[str], rng: Random | None, max_iterations: int,
    *, seed_indices: list[int] | None = None,
) -> ChunkModel:
    """Fit the arithmetic center update displayed in Section III.C."""
    if len(vectors) != len(labels) or max_iterations < 1:
        raise ValueError("Clustering requires paired vectors and labels and a positive iteration limit")
    usable = [(vector, label) for vector, label in zip(vectors, labels) if norm(vector)]
    if not usable:
        return ChunkModel(chunk, (), 0, True)
    rows, rowLabels = zip(*usable)
    matrix, columns = _getSparseRows(list(rows))
    normalized = _getNormalizedRows(matrix)
    byLabel = defaultdict(list)
    for index, label in enumerate(rowLabels):
        byLabel[label].append(index)
    seedLabels = sorted(byLabel)
    if seed_indices is None:
        if rng is None:
            raise ValueError("Clustering needs a random generator or explicit center seeds")
        seed_indices = [rng.choice(byLabel[label]) for label in seedLabels]
    centers = matrix[seed_indices]
    assignments = None
    converged = False
    for iteration in range(1, max_iterations + 1):
        scores = (normalized @ _getNormalizedRows(centers).T).toarray()
        nextAssignments = scores.argmax(axis=1)
        if assignments is not None and np.array_equal(assignments, nextAssignments):
            converged = True
            break
        assignments = nextAssignments
        counts = np.bincount(assignments, minlength=len(seedLabels))
        reduction = csr_matrix(
            (1.0 / counts[assignments], (assignments, np.arange(len(rows)))),
            shape=(len(seedLabels), len(rows)),
        )
        means = reduction @ matrix
        # Retain a vacant seed during fitting so it can still attract a document.
        centers = (means + diags((counts == 0).astype(float)) @ centers).tocsr()

    output = []
    for index, seedLabel in enumerate(seedLabels):
        members = [rowLabels[row] for row in np.flatnonzero(assignments == index)]
        if not members:
            continue
        counts = Counter(members)
        label = min(counts, key=lambda name: (-counts[name], name != seedLabel, name))
        center = centers.getrow(index)
        vector = {columns[col]: float(value) for col, value in zip(center.indices, center.data)}
        output.append(Center(vector, label, len(members), seedLabel, norm(vector)))
    return ChunkModel(chunk, tuple(output), iteration, converged)


def driftDistance(source: ChunkModel, target: ChunkModel) -> float | None:
    """Section III.C directed distance. Replay passes current, then previous."""
    _, _, distance = compareCenters(source, target)
    return distance


def compareCenters(
    source: ChunkModel, target: ChunkModel, *, trace: bool = False,
) -> tuple[list[list[float]], list[float], float | None]:
    if not source.centers or not target.centers:
        return [], [], None
    similarities = []
    bestMatches = []
    for left in source.centers:
        row = [cosine(left.vector, right.vector, left.norm * right.norm) for right in target.centers]
        bestMatches.append(max(row))
        if trace:
            similarities.append(row)
    return similarities, bestMatches, 1.0 - fsum(bestMatches) / len(bestMatches)


def predict(
    vector: Vector, models: Iterable[ChunkModel], neighbors: int, prior: Counter[str]
) -> tuple[str, dict[str, float], list[dict]]:
    """Equation 1 with equal model weights and per-model normalized KNN votes."""
    length = norm(vector)
    combined = defaultdict(list)
    trace = []
    if length:
        for model in models:
            nearby = sorted(
                (
                    (cosine(vector, center.vector, length * center.norm), index, center.label)
                    for index, center in enumerate(model.centers)
                ),
                key=lambda item: (-item[0], item[1]),
            )[:neighbors]
            if nearby:
                votes = Counter(label for _, _, label in nearby)
                for label, count in votes.items():
                    combined[label].append(count / len(nearby))
                trace.append({"model": model.chunk, "neighbors": nearby})
    if not combined:
        return min(prior, key=lambda label: (-prior[label], label)), {}, trace
    scores = {label: fsum(votes) for label, votes in sorted(combined.items())}
    label = min(scores, key=lambda candidate: (-scores[candidate], candidate))
    return label, scores, trace


def replay(
    records: Iterable[Record], encode: Callable[[str], Vector], settings: Settings,
    timings: dict[str, float] | None = None, *, trace_drift: bool = False,
) -> Iterator[dict]:
    """Predict before using any labels from the current chunk."""
    stream = iter(records)
    rng = Random(settings.seed)
    history = deque(maxlen=settings.history)
    prior = Counter()
    previous = None
    offset = 0
    elapsed = timings if timings is not None else {}
    elapsed.update(encoding=0.0, prediction=0.0, clustering=0.0, drift=0.0)
    for chunk, batch in enumerate(iter(lambda: list(islice(stream, settings.chunk_size)), [])):
        start = perf_counter()
        vectors = [encode(record.text) for record in batch]
        elapsed["encoding"] += perf_counter() - start
        if previous is not None:
            start = perf_counter()
            predictions = [predict(vector, history, settings.neighbors, prior) for vector in vectors]
            elapsed["prediction"] += perf_counter() - start
            for index, (record, vector, prediction) in enumerate(zip(batch, vectors, predictions)):
                label, scores, trace = prediction
                yield {"event": "prediction", "index": offset + index, "chunk": chunk,
                       "id": record.id, "predicted": label, "actual": record.label,
                       "feature_count": len(vector), "scores": scores,
                       "models": [model.chunk for model in history], "votes": trace}
        labels = [record.label for record in batch]
        start = perf_counter()
        current = fitChunk(chunk, vectors, labels, rng, settings.max_iterations)
        elapsed["clustering"] += perf_counter() - start
        end = offset + len(batch) - 1
        if previous is not None:
            start = perf_counter()
            similarities, bestMatches, distance = compareCenters(current, previous, trace=trace_drift)
            alert = distance is not None and distance >= settings.drift_threshold
            elapsed["drift"] += perf_counter() - start
            event = {"event": "drift", "index": end, "chunk": chunk, "previous": previous.chunk,
                     "distance": distance, "alert": alert}
            if trace_drift:
                event["center_cosines"] = similarities
                event["best_cosines"] = bestMatches
            yield event
            if alert and settings.reset_on_drift:
                history.clear()
        history.append(current)
        prior.update(labels)
        yield {"event": "update", "chunk": chunk, "start": offset, "index": end,
               "records": len(batch), "represented": sum(bool(vector) for vector in vectors),
               "iterations": current.iterations, "converged": current.converged,
               "centers": [{"label": center.label, "seed_label": center.seed_label,
                            "members": center.size, "features": len(center.vector)}
                           for center in current.centers],
               "models": [model.chunk for model in history]}
        previous = current
        offset = end + 1


# Public names retained for existing callers.
fit_chunk = fitChunk
drift_distance = driftDistance
compare_centers = compareCenters
