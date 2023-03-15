"""Local command-line entry points for data preparation and evaluation."""

import argparse
from contextlib import closing, contextmanager
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import sqlite3
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy
import scipy

from . import __version__
from .adaptive import replayCombined
from .detection import COOLDOWN, FIRST_CHECK, MATCH_LIMIT, THRESHOLD, WINDOWS, combinedDrift
from .model import Settings, replay
from .probase import Probase, audit, buildIndex
from .text import Encoder
from .validation import (
    Evaluation, SCENARIOS, fileDigest, generate, plotAccuracy, readBoundaries,
    readRecords, reportFromEvents, scoreDrift, writeJson, writeLines,
)


@contextmanager
def outputDirectory(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()
    try:
        with TemporaryDirectory(prefix=".building-", dir=path.parent) as scratch:
            workspace = Path(scratch) / "output"
            workspace.mkdir()
            yield workspace
            workspace.rename(path)
    except BaseException:
        if not any(path.iterdir()):
            path.rmdir()
        raise


def peakMemoryBytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def getReplaySettings(args) -> Settings:
    return Settings(chunk_size=args.chunk_size, drift_threshold=args.drift_threshold,
                    neighbors=args.neighbors, history=args.history, seed=args.seed,
                    max_iterations=args.max_iterations, reset_on_drift=not args.keep_history)


def runStream(
    graph: Probase, input_path: Path, truth_path: Path | None, output: Path, settings: Settings,
    entropy_cutoff: float, max_delay: int, *, chart: bool = True, trace_drift: bool = False,
    combined: bool = False, anytime: bool = False, arrival_ms: float | None = None,
) -> tuple[dict, dict]:
    if max_delay < 0:
        raise ValueError("Maximum delay must be nonnegative")
    if not combined and (anytime or arrival_ms is not None):
        raise ValueError("--anytime and --arrival-ms require --combined-drift")
    evaluation = Evaluation()
    timings = {}
    checksum = sha256()
    encoder = Encoder(graph, entropy_cutoff)
    encode = lru_cache(maxsize=512)(encoder.encode) if anytime else encoder.encode
    truth = readBoundaries(truth_path) if truth_path is not None else None

    def getObservedEvents():
        records = readRecords(input_path, checksum)
        if combined:
            events = replayCombined(records, encode, settings, timings, trace_drift=trace_drift,
                                     anytime=anytime, arrival_ms=arrival_ms)
        else:
            events = replay(records, encode, settings, timings, trace_drift=trace_drift)
        for event in events:
            evaluation.accept(event)
            yield event

    with outputDirectory(output) as work:
        start = perf_counter()
        eventCount = writeLines(work / "events.jsonl", getObservedEvents())
        replaySeconds = perf_counter() - start
        if not eventCount:
            raise ValueError("Input contains no records")
        metrics = evaluation.summarize(truth, max_delay)
        manifest = {"conceptstream": __version__, "python": platform.python_version(),
                    "numpy": numpy.__version__, "scipy": scipy.__version__, "sqlite": sqlite3.sqlite_version,
                    "settings": asdict(settings), "entropy_cutoff_bits": entropy_cutoff,
                    "trace_drift": trace_drift,
                    "max_delay_documents": max_delay, "input_sha256": checksum.hexdigest(),
                    "truth_sha256": fileDigest(truth_path) if truth_path is not None else None,
                    "probase": graph.metadata, "event_count": eventCount,
                    "events_sha256": fileDigest(work / "events.jsonl"),
                    "stage_seconds": timings, "replay_seconds": replaySeconds,
                    "process_peak_memory_bytes": peakMemoryBytes()}
        if combined:
            manifest["drift_detector"] = {"mode": "combined", "windows": WINDOWS, "stride": 1,
                                          "threshold": THRESHOLD, "cooldown_documents": COOLDOWN}
        if anytime or arrival_ms is not None:
            manifest.update(anytime=anytime, arrival_ms=arrival_ms)
        writeJson(work / "metrics.json", metrics)
        if chart:
            plotAccuracy(metrics, work / "accuracy.png")
        manifest["output_bytes"] = sum(path.stat().st_size for path in work.iterdir())
        writeJson(work / "manifest.json", manifest)
    return metrics, manifest


def detectStream(args) -> dict:
    checksum = sha256()
    truth = readBoundaries(args.truth) if args.truth is not None else None
    counts = dict(records=0, check_positions=0, scoring_checks=0, unavailable_checks=0,
                  alerts=0, suppressed_alerts=0)

    def getCountedRecords():
        for record in readRecords(args.input, checksum):
            counts["records"] += 1
            yield record

    def getObservedEvents(encode):
        for event in combinedDrift(getCountedRecords(), encode, seed=args.seed):
            counts["check_positions"] += 1
            counts["scoring_checks"] += len(event["checks"])
            counts["unavailable_checks"] += sum(check["distance"] is None for check in event["checks"])
            counts["alerts"] += event["alert"]
            counts["suppressed_alerts"] += len(event["suppressed"])
            yield event

    with outputDirectory(args.output) as work, closing(Probase(args.index)) as graph:
        start = perf_counter()
        encoder = Encoder(graph, args.entropy_cutoff)
        path = work / "events.jsonl"
        writeLines(path, getObservedEvents(encoder.encode))
        replaySeconds = perf_counter() - start
        if not counts["records"]:
            raise ValueError("Input contains no records")
        if truth is not None:
            with path.open(encoding="utf-8") as source:
                counts["drift_truth"] = scoreDrift(map(json.loads, source), truth, MATCH_LIMIT,
                                                    first_index=FIRST_CHECK, records=counts["records"])
        writeJson(work / "metrics.json", counts)
        writeJson(work / "manifest.json", {
            "conceptstream": __version__, "detector": "combined", "windows": WINDOWS, "stride": 1,
            "threshold": THRESHOLD, "cooldown_documents": COOLDOWN, "max_delay_documents": MATCH_LIMIT,
            "seed": args.seed, "entropy_cutoff_bits": args.entropy_cutoff, "probase": graph.metadata,
            "input_sha256": checksum.hexdigest(),
            "truth_sha256": fileDigest(args.truth) if args.truth is not None else None,
            "events_sha256": fileDigest(path), "replay_seconds": replaySeconds,
            "process_peak_memory_bytes": peakMemoryBytes(),
        })
    return counts


def _runValidation(args) -> dict:
    if args.repeats < 1 or min(args.chunk_sizes) < 1:
        raise ValueError("Use positive repeat counts and chunk sizes")
    results = []
    if len(set(args.chunk_sizes)) != len(args.chunk_sizes):
        raise ValueError("Validation chunk sizes must be distinct")
    with outputDirectory(args.output) as work, closing(Probase(args.index)) as graph:
        for scenario in SCENARIOS:
            dataset = work / scenario
            dataset.mkdir()
            generate(dataset, scenario, args.period, args.noise if scenario == "noisy" else 0.0, args.seed, args.offset)
            for chunkSize in args.chunk_sizes:
                times = []
                digests = set()
                for repeat in range(args.repeats):
                    path = dataset / f"chunk-{chunkSize}-run-{repeat + 1}"
                    settings = Settings(chunk_size=chunkSize, seed=args.seed)
                    metrics, manifest = runStream(graph, dataset / "records.jsonl", dataset / "truth.json",
                                                   path, settings, args.entropy_cutoff, 2 * chunkSize,
                                                   chart=repeat == 0)
                    times.append(manifest["replay_seconds"])
                    digests.add(manifest["events_sha256"])
                if len(digests) != 1:
                    raise ValueError(f"Event replay was not deterministic for {scenario}, chunk {chunkSize}")
                results.append({"scenario": scenario, "chunk_size": chunkSize, "repeats": args.repeats,
                                "events_sha256": next(iter(digests)), "mean_replay_seconds": mean(times),
                                "incremental_accuracy": metrics["incremental_accuracy"], "alerts": metrics["alerts"],
                                "feature_coverage": metrics["feature_coverage"], "drift": metrics["drift_truth"]})
        value = {"seed": args.seed, "period": args.period, "noise": args.noise, "offset": args.offset, "results": results,
                 "index_bytes": args.index.stat().st_size, "process_peak_memory_bytes": peakMemoryBytes()}
        writeJson(work / "summary.json", value)
    return value


def _getParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="conceptstream", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def dumps(command):
        command.add_argument("--isa", type=Path, default=Path("isa_core.sql"))
        command.add_argument("--stop", type=Path, default=Path("stop_concept.sql"))

    check = commands.add_parser("audit", help="Check representative rows and the exclusion dump")
    dumps(check)
    check.add_argument("--sample", type=int, default=20_000)

    index = commands.add_parser("build-index", help="Import graph data and derive a versioned sense map")
    dumps(index)
    index.add_argument("--vocabulary", type=Path, help="Optional text file with one lookup term per line")
    index.add_argument("--sense-floor", type=float, default=0.65)
    index.add_argument("--output", type=Path, required=True)

    generation = commands.add_parser("generate", help="Create a synthetic labeled stream and truth manifest")
    generation.add_argument("scenario", choices=SCENARIOS)
    generation.add_argument("--period", type=int, default=500)
    generation.add_argument("--noise", type=float)
    generation.add_argument("--seed", type=int, default=42)
    generation.add_argument("--offset", type=int, default=0, help="Prepend this many records of the first topic")
    generation.add_argument("--output", type=Path, required=True)

    run = commands.add_parser("run", help="Predict on an ordered raw-text stream")
    run.add_argument("--index", type=Path, required=True)
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--truth", type=Path)
    run.add_argument("--output", type=Path, required=True)
    defaults = Settings()
    run.add_argument("--chunk-size", type=int, default=defaults.chunk_size)
    run.add_argument("--drift-threshold", type=float, default=defaults.drift_threshold)
    run.add_argument("--neighbors", type=int, default=defaults.neighbors)
    run.add_argument("--history", type=int, default=defaults.history)
    run.add_argument("--max-iterations", type=int, default=defaults.max_iterations)
    run.add_argument("--seed", type=int, default=defaults.seed)
    run.add_argument("--entropy-cutoff", type=float, default=0.5)
    run.add_argument("--max-delay", type=int)
    run.add_argument("--trace-drift", action="store_true", help="Record every center cosine and the row maxima")
    run.add_argument("--combined-drift", action="store_true", help="Reset from 25- and 100-document drift checks")
    run.add_argument("--anytime", action="store_true", help="Run the combined detector in the background")
    run.add_argument("--arrival-ms", type=float, help="Schedule inputs at a fixed interval and record latency")
    run.add_argument("--keep-history", action="store_true", help="Retain rolling history after an alert")

    detect = commands.add_parser("detect", help="Score topic drift on an ordered labeled stream")
    detect.add_argument("--combined", action="store_true", required=True,
                        help="Use 25- and 100-document window pairs with a 100-document cooldown")
    detect.add_argument("--index", type=Path, required=True)
    detect.add_argument("--input", type=Path, required=True)
    detect.add_argument("--truth", type=Path)
    detect.add_argument("--output", type=Path, required=True)
    detect.add_argument("--seed", type=int, default=defaults.seed)
    detect.add_argument("--entropy-cutoff", type=float, default=0.5)

    validate = commands.add_parser("validate", help="Run independent control and drift scenarios with repeat checks")
    validate.add_argument("--index", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    validate.add_argument("--chunk-sizes", type=int, nargs="+", default=[25, 100])
    validate.add_argument("--period", type=int, default=500)
    validate.add_argument("--noise", type=float, default=0.05)
    validate.add_argument("--entropy-cutoff", type=float, default=0.5)
    validate.add_argument("--seed", type=int, default=42)
    validate.add_argument("--offset", type=int, default=0, help="Shift change positions relative to processing chunks")
    validate.add_argument("--repeats", type=int, default=2)

    report = commands.add_parser("report", help="Regenerate metrics and a chart from saved events")
    report.add_argument("--events", type=Path, required=True)
    report.add_argument("--truth", type=Path)
    report.add_argument("--max-delay", type=int, required=True)
    report.add_argument("--compare-pooled", action="store_true", help="Re-score saved neighbors using a pooled vote")
    report.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _getParser()
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            summary = audit(args.isa, args.stop, args.sample)
        elif args.command == "build-index":
            scope = set(args.vocabulary.read_text(encoding="utf-8").splitlines()) if args.vocabulary else None
            start = perf_counter()
            summary = buildIndex(args.isa, args.stop, args.output, scope, args.sense_floor)
            summary.update(seconds=perf_counter() - start, process_peak_memory_bytes=peakMemoryBytes())
        elif args.command == "generate":
            noise = args.noise if args.noise is not None else (0.05 if args.scenario == "noisy" else 0.0)
            with outputDirectory(args.output) as work:
                summary = generate(work, args.scenario, args.period, noise, args.seed, args.offset)
        elif args.command == "run":
            settings = getReplaySettings(args)
            defaultDelay = MATCH_LIMIT if args.combined_drift else 2 * settings.chunk_size
            delay = defaultDelay if args.max_delay is None else args.max_delay
            with closing(Probase(args.index)) as graph:
                metrics, _ = runStream(
                    graph, args.input, args.truth, args.output, settings, args.entropy_cutoff, delay,
                    trace_drift=args.trace_drift, combined=args.combined_drift,
                    anytime=args.anytime, arrival_ms=args.arrival_ms,
                )
            summary = {key: value for key, value in metrics.items() if key != "per_chunk"}
        elif args.command == "detect":
            summary = detectStream(args)
        elif args.command == "validate":
            report = _runValidation(args)
            summary = {"output": str(args.output), "configurations": len(report["results"]), "repeats": args.repeats}
        elif args.command == "report":
            boundaries = readBoundaries(args.truth) if args.truth else None
            neighbors = None
            if args.compare_pooled:
                manifest = json.loads(args.events.with_name("manifest.json").read_text(encoding="utf-8"))
                settings = manifest.get("settings") if isinstance(manifest, dict) else None
                neighbors = settings.get("neighbors") if isinstance(settings, dict) else None
                if type(neighbors) is not int or neighbors < 1:
                    raise ValueError("Pooled comparison needs the run manifest with its original neighbor count")
            metrics = reportFromEvents(args.events, boundaries, args.max_delay, neighbors)
            with outputDirectory(args.output) as work:
                writeJson(work / "metrics.json", metrics)
                plotAccuracy(metrics, work / "accuracy.png")
            summary = {key: value for key, value in metrics.items() if key != "per_chunk"}
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"conceptstream: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


# Public names retained for existing callers.
output_directory = outputDirectory
peak_memory_bytes = peakMemoryBytes
settings_from = getReplaySettings
run_stream = runStream
detect_stream = detectStream
