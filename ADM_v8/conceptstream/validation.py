"""Independent labeled text streams and evaluation with explicit denominators."""

from bisect import bisect_right
from collections import Counter
from hashlib import file_digest as digest, sha256
from heapq import nsmallest
from itertools import chain
import json
from pathlib import Path
from random import Random
from statistics import mean
from typing import Iterable, Iterator

from .model import Record

TOPICS = {
    "produce": ("mango", "banana", "pear", "peach", "orchard"),
    "devices": ("iphone", "smartphone", "android", "tablet", "nokia", "samsung"),
}
SCENARIOS = {
    "stable": ("produce", "produce", "produce"),
    "abrupt": ("produce", "devices"),
    "recurring": ("produce", "devices", "produce"),
    "noisy": ("produce", "devices", "produce"),
}
VOCABULARY = frozenset(chain.from_iterable(TOPICS.values())) | {"apple"}


def readRecords(path: Path, checksum=None) -> Iterator[Record]:
    seen = set()
    with path.open("rb") as source:
        for index, line in enumerate(source, 1):
            if checksum is not None:
                checksum.update(line)
            try:
                obj = json.loads(line.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("expected an object")
                record = Record(obj["id"], obj["text"], obj["label"])
                if not all(isinstance(value, str) for value in (record.id, record.text, record.label)):
                    raise ValueError("id, text and label must be strings")
                if not record.id.strip() or not record.label.strip():
                    raise ValueError("id and label must be nonempty")
                if record.id in seen:
                    raise ValueError(f"duplicate record id {record.id!r}")
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path.name}:{index}: {exc}") from exc
            seen.add(record.id)
            yield record


def readBoundaries(path: Path) -> list[int]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or not isinstance(obj.get("boundaries"), list):
        raise ValueError("Truth file must contain a boundaries array")
    values = obj["boundaries"]
    if any(type(value) is not int or value < 1 for value in values) or values != sorted(set(values)):
        raise ValueError("Boundaries must be positive document indices in strictly increasing order")
    return values


def writeLines(path: Path, values: Iterable[dict]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as target:
        for value in values:
            target.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    return count


def writeJson(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def generate(directory: Path, scenario: str, period: int, noise: float, seed: int, offset: int = 0) -> dict:
    if scenario not in SCENARIOS or period < 1 or not 0 <= noise < 0.5 or offset < 0:
        raise ValueError("Choose a known scenario, a positive period, noise in [0, 0.5), and a nonnegative offset")
    rng = Random(seed)
    segments = SCENARIOS[scenario]
    boundaries = [offset + index * period for index in range(1, len(segments)) if segments[index] != segments[index - 1]]
    noiseRows = round(period * noise)
    variants = ("{item} {context}", "review {context} and {item}", "{context}: {item}", "compare {item} with {context}")

    def makeText(label: str, random: Random) -> str:
        item, context = random.sample(TOPICS[label], 2)
        if random.random() < 0.2:
            item = "apple"
        return random.choice(variants).format(item=item, context=context)

    def records():
        prelude = Random(seed + 1)
        for index in range(offset):
            yield {"id": f"{scenario}-prelude-{index:06d}", "text": makeText(segments[0], prelude), "label": segments[0]}
        for segment, topic in enumerate(segments):
            noisy = set(rng.sample(range(period), noiseRows))
            other = "devices" if topic == "produce" else "produce"
            for row in range(period):
                label = other if row in noisy else topic
                yield {"id": f"{scenario}-{segment * period + row:06d}",
                       "text": makeText(label, rng), "label": label}

    count = writeLines(directory / "records.jsonl", records())
    manifest = {"scenario": scenario, "seed": seed, "period": period, "noise": noise, "offset": offset,
                "noise_per_segment": noiseRows, "labels_by_segment": list(segments),
                "boundaries": boundaries, "records": count}
    writeJson(directory / "truth.json", manifest)
    (directory / "vocabulary.txt").write_text("\n".join(sorted(VOCABULARY)) + "\n", encoding="utf-8")
    return manifest


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def getLatencyPercentiles(values: Iterable[float]) -> dict:
    ordered = sorted(values)
    summary = {}
    for percentile in (50, 95, 99):
        value = None
        if ordered:
            position = (len(ordered) - 1) * percentile / 100
            low = int(position)
            high = min(low + 1, len(ordered) - 1)
            value = ordered[low] + (ordered[high] - ordered[low]) * (position - low)
        summary[f"p{percentile}"] = value
    return summary


def scoreDrift(
    checks: Iterable[dict], boundaries: list[int], max_delay: int, *, first_index: int | None, records: int,
) -> dict:
    """Match the first eligible alert, keeping delayed alerts with their source interval."""
    if max_delay < 0:
        raise ValueError("Maximum delay must be nonnegative")
    if any(index >= records for index in boundaries):
        raise ValueError("A truth boundary lies outside the input records")
    eligible = [index for index in boundaries if first_index is not None and index >= first_index]
    matched = {}
    negativeChecks = falseAlarms = duplicateAlerts = 0
    for check in checks:
        if check["distance"] is None:
            continue
        index = check["index"]
        latest = bisect_right(eligible, index) - 1
        source = bisect_right(eligible, check.get("source_index", index)) - 1
        boundary = eligible[latest] if latest >= 0 else None
        if boundary is None or source != latest or index - boundary > max_delay:
            negativeChecks += 1
            falseAlarms += check["alert"]
        elif check["alert"]:
            if boundary in matched:
                duplicateAlerts += 1
            else:
                matched[boundary] = index - boundary
    misses = len(eligible) - len(matched)
    return {"max_delay_documents": max_delay, "eligible_boundaries": eligible,
            "warmup_boundaries": len(boundaries) - len(eligible),
            "non_drift_checks": negativeChecks, "false_alarms": falseAlarms,
            "false_alarm_rate": _ratio(falseAlarms, negativeChecks),
            "duplicate_alerts": duplicateAlerts, "misses": misses,
            "miss_rate": _ratio(misses, len(eligible)),
            "matched": [{"boundary": index, "delay_documents": delay} for index, delay in matched.items()],
            "mean_delay_documents": mean(matched.values()) if matched else None}


class Evaluation:
    def __init__(self) -> None:
        self.chunks = []
        self.checks = []
        self.correct = self.predictions = self.represented = self.records = 0
        self.first_prediction = None
        self.first_combined_check = None
        self.combined = False
        self.suppressed_alerts = self.resets = 0
        self.current = Counter()
        self.arrivals_ms = {}
        self.latencies_ms = []
        self.timed_resets = []

    def accept(self, event: dict) -> None:
        if "arrival_ms" in event:
            self.arrivals_ms[event["index"]] = event["arrival_ms"]
        if "latency_ms" in event:
            self.latencies_ms.append(event["latency_ms"])
        eventType = event["event"]
        if eventType == "prediction":
            if self.first_prediction is None:
                self.first_prediction = event["index"]
            correct = event["predicted"] == event["actual"]
            self.correct += correct
            self.predictions += 1
            self.current.update(predictions=1, correct=int(correct))
        elif eventType == "drift":
            self.checks.append(event)
            if event.get("detector") == "combined":
                self.combined = True
                if self.first_combined_check is None:
                    self.first_combined_check = event["index"]
                self.suppressed_alerts += len(event["suppressed"])
        elif eventType == "reset":
            self.resets += 1
            if "applied_ms" in event:
                self.timed_resets.append(event)
        elif eventType == "update":
            self.combined = self.combined or event.get("detector") == "combined"
            self.records += event["records"]
            self.represented += event["represented"]
            if self.current:
                self.chunks.append({"chunk": event["chunk"], "index": event["index"],
                                    "predictions": self.current["predictions"], "correct": self.current["correct"],
                                    "accuracy": self.current["correct"] / self.current["predictions"],
                                    "cumulative_accuracy": self.correct / self.predictions})
                self.current.clear()

    def summarize(self, boundaries: list[int] | None, max_delay: int) -> dict:
        if max_delay < 0:
            raise ValueError("Maximum delay must be nonnegative")
        available = [check for check in self.checks if check["distance"] is not None]
        result = {"records": self.records, "warmup_records": self.records - self.predictions,
                  "represented": self.represented, "feature_coverage": _ratio(self.represented, self.records),
                  "predictions": self.predictions, "correct": self.correct,
                  "incremental_accuracy": _ratio(self.correct, self.predictions),
                  "checks": len(self.checks), "unavailable_checks": len(self.checks) - len(available),
                  "alerts": sum(check["alert"] for check in available), "per_chunk": self.chunks}
        first_drift_check = self.first_prediction
        if self.combined:
            result.update(suppressed_alerts=self.suppressed_alerts, resets=self.resets)
            first_drift_check = self.first_combined_check
        if boundaries is not None:
            result["drift_truth"] = scoreDrift(available, boundaries, max_delay,
                                                first_index=first_drift_check, records=self.records)
        if self.arrivals_ms:
            result.update(self._getTimedSummary(boundaries, max_delay, first_drift_check))
        return result

    def _getTimedSummary(self, boundaries, max_delay, first_drift_check):
        result = {"prediction_latency_ms": getLatencyPercentiles(self.latencies_ms),
                  "undelivered_alerts": sum(check["alert"] and check["delivered_index"] is None
                                            for check in self.checks),
                  "extra_reset_delay_documents": [row["index"] - row["source_index"] for row in self.timed_resets],
                  "completion_to_reset_ms": getLatencyPercentiles(row["completion_to_reset_ms"]
                                                               for row in self.timed_resets)}
        if boundaries is None:
            return result
        delivered = (check | {"source_index": check["index"], "index": check["delivered_index"]} for check in self.checks
                     if check["delivered_index"] is not None)
        result["delivered_drift_truth"] = scoreDrift(delivered, boundaries, max_delay,
                                                      first_index=first_drift_check, records=self.records)
        resetTruth = scoreDrift((row | {"alert": True} for row in self.timed_resets), boundaries, max_delay,
                                  first_index=first_drift_check, records=self.records)
        appliedByIndex = {}
        for row in self.timed_resets:
            appliedByIndex.setdefault(row["index"], []).append(row)
        matched = []
        for row in resetTruth["matched"]:
            boundary = row["boundary"]
            index = boundary + row["delay_documents"]
            reset = next(item for item in appliedByIndex[index] if item["source_index"] >= boundary)
            matched.append(row | {"delay_ms": reset["applied_ms"] - self.arrivals_ms[boundary]})
        result["reset_delay"] = {"matched": matched, "mean_documents": resetTruth["mean_delay_documents"],
                                 "mean_ms": mean(row["delay_ms"] for row in matched) if matched else None}
        return result


def reportFromEvents(
    path: Path, boundaries: list[int] | None, max_delay: int, pooled_neighbors: int | None = None,
) -> dict:
    evaluation = Evaluation()
    pooledCorrect = scoreTies = 0
    if pooled_neighbors is not None and pooled_neighbors < 1:
        raise ValueError("Pooled neighbor count must be positive")
    with path.open(encoding="utf-8") as source:
        for line in source:
            event = json.loads(line)
            evaluation.accept(event)
            if pooled_neighbors is None or event["event"] != "prediction":
                continue
            candidates = (
                (-score, vote["model"], center, label)
                for vote in event["votes"] for score, center, label in vote["neighbors"]
            )
            votes = Counter(label for _, _, _, label in nsmallest(pooled_neighbors, candidates))
            predicted = min(votes, key=lambda label: (-votes[label], label)) if votes else event["predicted"]
            pooledCorrect += predicted == event["actual"]
            scores = event["scores"].values()
            highest = max(scores, default=0.0)
            if sum(score == highest for score in scores) > 1:
                scoreTies += 1
    result = evaluation.summarize(boundaries, max_delay)
    if pooled_neighbors is not None:
        result["vote_sensitivity"] = {"pooled_neighbors": pooled_neighbors, "pooled_correct": pooledCorrect,
                                      "pooled_accuracy": _ratio(pooledCorrect, evaluation.predictions),
                                      "equal_model_score_ties": scoreTies}
    return result


def plotAccuracy(metrics: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    data = metrics["per_chunk"]
    if not data:
        return
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    indices = [chunk["index"] + 1 for chunk in data]
    axis.plot(indices, [chunk["accuracy"] for chunk in data], label="Per chunk", alpha=0.75)
    axis.plot(indices, [chunk["cumulative_accuracy"] for chunk in data], label="Cumulative", linewidth=2)
    boundaries = metrics.get("drift_truth", {}).get("eligible_boundaries", [])
    for index, boundary in enumerate(boundaries):
        axis.axvline(boundary + 1, color="0.5", linestyle="--", label="Topic change" if index == 0 else None)
    axis.set(xlabel="Documents seen", ylabel="Classification accuracy", ylim=(0, 1.02))
    axis.legend(loc="lower right")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fileDigest(path: Path) -> str:
    with path.open("rb") as source:
        return digest(source, sha256).hexdigest()


# Public names retained for existing callers.
read_records = readRecords
read_boundaries = readBoundaries
write_lines = writeLines
write_json = writeJson
latency_percentiles = getLatencyPercentiles
score_drift = scoreDrift
report_from_events = reportFromEvents
plot_accuracy = plotAccuracy
file_digest = fileDigest
