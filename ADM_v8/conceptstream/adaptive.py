"""Classification replay with per-document multi-window drift adaptation."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from math import isfinite
from random import Random
from time import perf_counter, sleep
from typing import Callable, Iterable, Iterator

from .detection import CombinedDetector, DetectionCheck, THRESHOLD
from .model import ChunkModel, Record, Settings, Vector, fitChunk, predict


def replayCombined(
    records: Iterable[Record], encode: Callable[[str], Vector], settings: Settings,
    timings: dict[str, float], *, trace_drift: bool = False, anytime: bool = False,
    arrival_ms: float | None = None,
) -> Iterator[dict]:
    """Predict each document before revealing its label to either training path."""
    if settings.drift_threshold != THRESHOLD:
        raise ValueError("Combined replay uses the paper's fixed 0.8 drift threshold")
    if arrival_ms is not None and (not isfinite(arrival_ms) or arrival_ms < 0):
        raise ValueError("Arrival interval must be finite and nonnegative")
    detector = CombinedDetector(seed=settings.seed, trace=trace_drift, rolling=anytime)
    workerContext = ThreadPoolExecutor(max_workers=1) if anytime else nullcontext()
    with workerContext as worker:
        yield from _replayDocuments(records, encode, settings, timings, detector, worker, arrival_ms)


def _replayDocuments(records, encode, settings, timings, detector, worker, arrival_ms):
    timed = worker is not None or arrival_ms is not None
    epoch = perf_counter()
    rng = Random(settings.seed)
    history = deque(maxlen=settings.history)
    jobs = deque()
    prior = Counter()
    pendingVectors = []
    pendingLabels = []
    batchStart = 0
    represented = 0
    index = -1
    timings.update(encoding=0.0, prediction=0.0, clustering=0.0, drift=0.0)
    if worker is not None:
        timings["max_outstanding_checks"] = 0

    def observe(vector: Vector, label: str):
        start = perf_counter()
        check = detector.observe(vector, label)
        finished = perf_counter()
        return check, finished, finished - start

    def deliver(check: DetectionCheck, finished: float, delivery: int | None) -> Iterator[dict]:
        nonlocal prior
        source = check.event["index"]
        event = check.event | {"event": "drift", "detector": "combined", "chunk": source // settings.chunk_size}
        if timed:
            event.update(completed_ms=1000 * (finished - epoch), delivered_index=delivery)
        yield event
        if delivery is None or check.alert_model is None or not settings.reset_on_drift:
            return
        history.clear()
        history.append(replace(check.alert_model, chunk=source))
        prior = Counter(check.alert_labels)
        discarded = len(pendingLabels)
        pendingVectors.clear()
        pendingLabels.clear()
        event = {"event": "reset", "index": delivery, "chunk": delivery // settings.chunk_size,
                 "models": [source], "window": len(check.alert_labels), "discarded_training_records": discarded}
        if timed:
            applied = perf_counter()
            event.update(source_index=source, distance=check.event["emitted"]["distance"],
                         applied_ms=1000 * (applied - epoch),
                         completion_to_reset_ms=1000 * (applied - finished))
        yield event

    def collect(delivery: int | None):
        while jobs and (delivery is None or jobs[0].done()):
            check, finished, elapsed = jobs.popleft().result(timeout=900)
            timings["drift"] += elapsed
            if check is not None:
                yield from deliver(check, finished, delivery)

    def closeChunk(end: int) -> dict:
        trainingRecords = len(pendingLabels)
        start = perf_counter()
        if pendingLabels:
            model = fitChunk(end, pendingVectors, pendingLabels, rng, settings.max_iterations)
            history.append(model)
            pendingVectors.clear()
            pendingLabels.clear()
        else:
            model = ChunkModel(end, (), 0, True)
        timings["clustering"] += perf_counter() - start
        return {"event": "update", "detector": "combined", "chunk": end // settings.chunk_size,
                "index": end, "start": batchStart,
                "records": end - batchStart + 1, "represented": represented,
                "training_records": trainingRecords, "iterations": model.iterations, "converged": model.converged,
                "centers": [{"label": c.label, "seed_label": c.seed_label, "members": c.size,
                             "features": len(c.vector)} for c in model.centers],
                "models": [model.chunk for model in history]}

    for index, record in enumerate(records):
        chunk = index // settings.chunk_size
        arrived = perf_counter()
        if arrival_ms:
            arrived = epoch + index * arrival_ms / 1000
            wait = arrived - perf_counter()
            if wait > 0:
                sleep(wait)
        start = perf_counter()
        vector = encode(record.text)
        timings["encoding"] += perf_counter() - start
        represented += bool(vector)
        if worker is not None:
            yield from collect(index - 1)
        if chunk:
            start = perf_counter()
            label, scores, trace = predict(vector, history, settings.neighbors, prior)
            timings["prediction"] += perf_counter() - start
            event = {"event": "prediction", "index": index, "chunk": chunk, "id": record.id,
                     "predicted": label, "actual": record.label, "feature_count": len(vector), "scores": scores,
                     "models": [model.chunk for model in history], "votes": trace}
            if timed:
                event.update(arrival_ms=1000 * (arrived - epoch), latency_ms=1000 * (perf_counter() - arrived))
            yield event
        elif timed:
            yield {"event": "arrival", "index": index, "arrival_ms": 1000 * (arrived - epoch)}

        prior[record.label] += 1
        pendingVectors.append(vector)
        pendingLabels.append(record.label)
        if worker is None:
            check, finished, elapsed = observe(vector, record.label)
            timings["drift"] += elapsed
            if check is not None:
                yield from deliver(check, finished, index)
        else:
            jobs.append(worker.submit(observe, vector, record.label))
            timings["max_outstanding_checks"] = max(timings["max_outstanding_checks"], len(jobs))

        if (index + 1) % settings.chunk_size == 0:
            yield closeChunk(index)
            batchStart = index + 1
            represented = 0
    if index >= batchStart:
        yield closeChunk(index)
    if worker is not None:
        yield from collect(None)


# Public names retained for existing callers.
replay_combined = replayCombined
