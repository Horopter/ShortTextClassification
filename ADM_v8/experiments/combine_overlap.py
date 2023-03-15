"""Fuse the two stride-1 alert streams from the overlap experiment."""

import argparse
import json
from pathlib import Path

from conceptstream.detection import AlertCooldown, COOLDOWN, MATCH_LIMIT, THRESHOLD, WINDOWS
from conceptstream.validation import SCENARIOS, fileDigest, readBoundaries, scoreDrift, writeJson


def deduplicateAlerts(alerts: list[dict], cooldown: int) -> tuple[list[dict], list[dict]]:
    """Emit immediately and measure the cooldown from the last emitted alert."""
    emitted = []
    suppressed = []
    gate = AlertCooldown(cooldown)
    for alert in sorted(alerts, key=lambda item: (item["index"], item["window"])):
        earlier = gate.getSuppressingAlert(alert["index"])
        if earlier is not None:
            suppressed.append(alert | {"suppressed_by": earlier})
        else:
            emitted.append(alert)
    return emitted, suppressed


def compare(source: Path, runs: Path) -> dict:
    overlap = json.loads(source.read_text(encoding="utf-8"))
    if overlap["threshold"] != THRESHOLD:
        raise ValueError("Source replays must use the paper's 0.8 threshold")
    results = []
    for alignment in ("aligned", "offset"):
        for scenario in SCENARIOS:
            root = runs / f"validation-{alignment}" / scenario
            truthPath = root / "truth.json"
            truth = readBoundaries(truthPath)
            records = json.loads(truthPath.read_text(encoding="utf-8"))["records"]
            digest = fileDigest(root / "records.jsonl")
            bySize = {}
            for size in WINDOWS:
                candidates = [row for row in overlap["results"] if
                              (row["alignment"], row["scenario"], row["window"], row["method"], row["stride"])
                              == (alignment, scenario, size, "staggered-pairs", 1)]
                if len(candidates) != 1 or candidates[0]["separation"] != size or candidates[0]["input_sha256"] != digest:
                    raise ValueError(f"Missing or mismatched stride-1 replay for {alignment}/{scenario}/{size}")
                bySize[size] = candidates[0]
            for windows in ((25,), (100,), WINDOWS):
                raw = [event | {"window": size} for size in windows for event in bySize[size]["alerts"]]
                if any(not event["alert"] or not THRESHOLD <= event["distance"] <= 1 for event in raw):
                    raise ValueError("Source alert does not meet the required threshold")
                emitted, suppressed = deduplicateAlerts(raw, COOLDOWN)
                score = scoreDrift(emitted, truth, MATCH_LIMIT, first_index=2 * min(windows) - 1, records=records)
                # This experiment replays alarms only. Check denominators are absent here.
                score.pop("non_drift_checks")
                score.pop("false_alarm_rate")
                results.append({"alignment": alignment, "scenario": scenario, "windows": list(windows),
                                "input_sha256": digest, "scoring_checks": sum(bySize[size]["checks"] for size in windows),
                                "emitted": emitted, "suppressed": suppressed, "metrics": score})
    return {"threshold": THRESHOLD, "stride": 1, "cooldown_documents": COOLDOWN,
            "max_delay_documents": MATCH_LIMIT, "source_sha256": fileDigest(source), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlap", type=Path, default=Path("runs/overlap-comparison/results.json"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    results = compare(args.overlap, args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writeJson(args.output, results)


if __name__ == "__main__":
    main()


# Public names retained for existing callers.
deduplicate_alerts = deduplicateAlerts
