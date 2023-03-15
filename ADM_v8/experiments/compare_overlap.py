"""Compare rolling drift checks on the saved independent streams."""

import argparse
from contextlib import closing
import json
from math import isclose
from pathlib import Path
from random import Random

from conceptstream.model import Settings, driftDistance, fitChunk
from conceptstream.probase import Probase
from conceptstream.text import Encoder
from conceptstream.validation import SCENARIOS, fileDigest, readBoundaries, readRecords, scoreDrift, writeJson

STEPS = {25: (5, 1), 100: (25, 5, 1)}


def fitWindows(vectors, labels, settings):
    size = settings.chunk_size
    # Each phase has the same seeded stream as an ordinary disjoint replay.
    phaseRngs = [Random(settings.seed) for _ in range(size)]
    return [fitChunk(start, vectors[start:start + size], labels[start:start + size],
                      phaseRngs[start % size], settings.max_iterations)
            for start in range(len(vectors) - size + 1)]


def compareWindows(models, size, step, separation, threshold):
    checks = []
    for start in range(separation, len(models), step):
        distance = driftDistance(models[start], models[start - separation])
        checks.append({"index": start + size - 1, "distance": distance,
                       "alert": distance is not None and distance >= threshold})
    return checks


def verifyBaseline(checks, path):
    with path.open(encoding="utf-8") as source:
        events = (event for event in map(json.loads, source) if event["event"] == "drift")
        for check in checks:
            original = next(events)
            measured, expected = check["distance"], original["distance"]
            sameDistance = measured is expected if measured is None or expected is None else isclose(
                measured, expected, rel_tol=0, abs_tol=1e-12,
            )
            if check["index"] != original["index"] or check["alert"] != original["alert"] or not sameDistance:
                raise ValueError(f"Disjoint comparison differs from original replay in {path}")


def experiment(index, runs):
    results = []
    with closing(Probase(index)) as graph:
        encoder = Encoder(graph)
        for alignment in ("aligned", "offset"):
            for scenario in SCENARIOS:
                root = runs / f"validation-{alignment}" / scenario
                path = root / "records.jsonl"
                records = list(readRecords(path))
                truth = readBoundaries(root / "truth.json")
                vectors = [encoder.encode(record.text) for record in records]
                labels = [record.label for record in records]
                digest = fileDigest(path)
                for size, strides in STEPS.items():
                    settings = Settings(chunk_size=size)
                    models = fitWindows(vectors, labels, settings)
                    configurations = [("disjoint", size, size)]
                    for stride in strides:
                        configurations.extend((("rolling-adjacent", stride, stride), ("staggered-pairs", stride, size)))
                    for method, stride, separation in configurations:
                        checks = compareWindows(models, size, stride, separation, settings.drift_threshold)
                        if method == "disjoint":
                            verifyBaseline(checks, root / f"chunk-{size}-run-1" / "events.jsonl")
                        metrics = scoreDrift(checks, truth, size * 2, first_index=size, records=len(records))
                        results.append({"alignment": alignment, "scenario": scenario, "window": size, "method": method,
                                        "stride": stride, "separation": separation, "input_sha256": digest,
                                        "checks": len(checks), "alerts": [event for event in checks if event["alert"]],
                                        "metrics": metrics})
                print(f"Compared {alignment} {scenario}", flush=True)
        return {"threshold": 0.8, "seed": Settings().seed, "entropy_cutoff": encoder.entropy_cutoff,
                "probase": graph.metadata, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("local/probase.sqlite"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    results = experiment(args.index, args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writeJson(args.output, results)


if __name__ == "__main__":
    main()


# Public names retained for existing callers.
fit_windows = fitWindows
compare_windows = compareWindows
verify_baseline = verifyBaseline
