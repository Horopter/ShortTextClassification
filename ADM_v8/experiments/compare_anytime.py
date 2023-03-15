"""Compare synchronous and anytime replay at the same input cadence."""

import argparse
import json
from math import isclose
from pathlib import Path
import subprocess
import sys

from conceptstream.validation import getLatencyPercentiles, writeJson
from conceptstream.detection import WINDOWS
from conceptstream.window import SCORE_TOLERANCE


def runCase(root: Path, output: Path, interval: float, anytime: bool, *, index=Path("local/probase.sqlite")):
    args = [sys.executable, "-m", "conceptstream", "run", "--combined-drift",
            "--index", str(index), "--input", str(root / "records.jsonl"),
            "--truth", str(root / "truth.json"), "--chunk-size", "25",
            "--arrival-ms", str(interval), "--output", str(output)]
    if anytime:
        args.append("--anytime")
    subprocess.run(args, check=True, timeout=900, stdout=subprocess.DEVNULL)
    with (output / "events.jsonl").open(encoding="utf-8") as source:
        events = list(map(json.loads, source))
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    scores = [(e["index"], e["checks"], e["emitted"], e["suppressed"]) for e in events if e["event"] == "drift"]
    latencies = [e["latency_ms"] for e in events if e["event"] == "prediction"]
    return metrics, manifest, scores, latencies


def verifyChecks(reference, anytime, records: int) -> tuple[int, float]:
    expected = [(index, size) for index in range(records) for size in WINDOWS if index >= 2 * size - 1]
    for series in (reference, anytime):
        actual = [(index, check["window"]) for index, checks, _, _ in series for check in checks]
        if actual != expected:
            raise ValueError("Replay did not score every eligible window at stride 1")
    maxError = 0.0
    for original, current in zip(reference, anytime, strict=True):
        if (original[0], original[2:]) != (current[0], current[2:]):
            raise ValueError(f"Replayed alert or cooldown differs at document {original[0]}")
        for left, right in zip(original[1], current[1], strict=True):
            a, b = left["distance"], right["distance"]
            if left["alert"] != right["alert"] or (
                a != b and (a is None or b is None or not isclose(a, b, rel_tol=0, abs_tol=SCORE_TOLERANCE))
            ):
                raise ValueError(f"Replayed score differs at document {original[0]}, window {left['window']}")
            if a is not None:
                maxError = max(maxError, abs(a - b))
    return len(expected), maxError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=Path("local/probase.sqlite"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reference = json.loads((args.runs / "combined-overlap" / "results.json").read_text(encoding="utf-8"))
    cases = [row for row in reference["results"] if row["windows"] == [25, 100]]
    ordered = [(row, 4.0) for row in cases]
    ordered.extend((row, interval) for interval in (1.0, 10.0) for row in cases
                   if (row["alignment"], row["scenario"]) == ("offset", "noisy"))
    results = []
    latencies = {}
    parity = []
    for index, (row, interval) in enumerate(ordered):
        alignment, scenario = row["alignment"], row["scenario"]
        root = args.runs / f"validation-{alignment}" / scenario
        outputs = {}
        # Alternate which mode runs first, while keeping timed processes isolated.
        modes = (False, True) if index % 2 == 0 or interval == 10.0 else (True, False)
        for anytime in modes:
            mode = "anytime" if anytime else "synchronous"
            output = args.output / f"{interval:g}ms" / alignment / scenario / mode
            metrics, manifest, scores, observations = runCase(root, output, interval, anytime, index=args.index)
            if (manifest["input_sha256"] != row["input_sha256"]
                    or [s[2] for s in scores if s[2] is not None] != row["emitted"]
                    or [alert for s in scores for alert in s[3]] != row["suppressed"]):
                raise ValueError(f"Detector differs from the saved experiment for {alignment}/{scenario}/{mode}")
            outputs[mode] = (metrics, scores)
            latencies.setdefault((interval, mode), []).extend(observations)
            results.append({"alignment": alignment, "scenario": scenario, "arrival_ms": interval,
                            "mode": mode, "metrics": {k: v for k, v in metrics.items() if k != "per_chunk"},
                            "max_outstanding_checks": manifest["stage_seconds"].get("max_outstanding_checks", 0),
                            "detector_seconds": manifest["stage_seconds"]["drift"],
                            "encoding_seconds": manifest["stage_seconds"]["encoding"],
                            "input_sha256": manifest["input_sha256"]})
        original, new = outputs["synchronous"], outputs["anytime"]
        if original[0]["predictions"] != new[0]["predictions"]:
            raise ValueError(f"Replay results are incomparable for {alignment}/{scenario}")
        count, maxError = verifyChecks(original[1], new[1], original[0]["records"])
        parity.append({"arrival_ms": interval, "alignment": alignment, "scenario": scenario,
                       "window_checks_per_mode": count, "max_abs_score_error": maxError})
        print(f"{interval:g} ms {alignment}/{scenario}: {count} checks, max error {maxError:.3g}, exact alerts",
              flush=True)
    summaries = [{"arrival_ms": interval, "mode": mode, "latency_ms": getLatencyPercentiles(values)}
                 for (interval, mode), values in latencies.items()]
    writeJson(args.output / "results.json", {"classification_chunk_size": 25, "results": results, "parity": parity,
                                               "pooled_latency": summaries})


if __name__ == "__main__":
    main()


# Public names retained for existing callers.
run_case = runCase
