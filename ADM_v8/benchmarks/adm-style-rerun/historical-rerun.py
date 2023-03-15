"""Rerun the ConceptStream workflow and verify against the saved references."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import select
import subprocess
import sys

ROOT = Path("runs/adm-style-rerun")
PREVIOUS = Path("runs")
SCENARIOS = ("stable", "abrupt", "recurring", "noisy")
SETUPS = [(alignment, scenario) for alignment in ("aligned", "offset") for scenario in SCENARIOS]
INDEX = ROOT / "probase.sqlite"


def runCommand(*args, module="conceptstream", stdout=None):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True, timeout=900, stdout=stdout)


def loadJson(path):
    return json.loads(path.read_text(encoding="utf-8"))


def getEvents(path):
    with path.open(encoding="utf-8") as source:
        return list(map(json.loads, source))


def waitForIndex():
    descriptor = os.open(INDEX.parent, os.O_RDONLY)
    try:
        with closing(select.kqueue()) as queue:
            event = select.kevent(descriptor, filter=select.KQ_FILTER_VNODE,
                                  flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR, fflags=select.KQ_NOTE_WRITE)
            queue.control([event], 0, 0)
            while not INDEX.is_file():
                if not queue.control(None, 1, 900):
                    raise TimeoutError("Probase index did not publish within 15 minutes")
    finally:
        os.close(descriptor)


def runValidation(alignment):
    target = ROOT / f"validation-{alignment}"
    args = ["validate", "--index", INDEX, "--output", target, "--repeats", 5]
    if alignment == "offset":
        args.extend(("--offset", 13))
    runCommand(*args)
    current = loadJson(target / "summary.json")["results"]
    baseline = loadJson(PREVIOUS / target.name / "summary.json")["results"]
    for new, old in zip(current, baseline, strict=True):
        assert new["repeats"] == 5
        assert {k: v for k, v in new.items() if k != "mean_replay_seconds"} == {
            k: v for k, v in old.items() if k != "mean_replay_seconds"
        }, (target, new["scenario"], new["chunk_size"])
    print(f"Validation {alignment}: 40 replays with exact event digest and metric parity", flush=True)


def runTrace(task):
    alignment, size = task
    source = ROOT / f"validation-{alignment}/noisy"
    out = ROOT / "drift-trace" / f"{alignment}-{size}"
    runCommand("run", "--index", INDEX, "--input", source/"records.jsonl", "--truth", source/"truth.json",
               "--chunk-size", size, "--trace-drift", "--output", out, stdout=subprocess.DEVNULL)
    expected = PREVIOUS / "drift-trace" / out.name
    assert (out / "events.jsonl").read_bytes() == (expected / "events.jsonl").read_bytes(), out
    print(f"Trace {alignment}/{size}: event log byte-for-byte", flush=True)


def runOverlap():
    out = ROOT / "overlap-comparison" / "results.json"
    runCommand("--index", INDEX, "--runs", ROOT, "--output", out, module="experiments.compare_overlap")
    expected = PREVIOUS / "overlap-comparison" / out.name
    assert loadJson(out)["results"] == loadJson(expected)["results"]
    fused = ROOT / "combined-overlap" / "results.json"
    runCommand("--overlap", out, "--runs", ROOT, "--output", fused, module="experiments.combine_overlap")
    assert loadJson(fused)["results"] == loadJson(PREVIOUS / "combined-overlap/results.json")["results"]
    print("Overlap: all 96 scenarios and all 24 fusion results match", flush=True)


def runCombined(task):
    alignment, scenario, size = task
    source = ROOT / f"validation-{alignment}" / scenario
    common = ["--index", INDEX, "--input", source/"records.jsonl", "--truth", source/"truth.json"]
    if size is None:
        destination = ROOT / "combined-cli" / alignment / scenario
        runCommand("detect", "--combined", *common, "--output", destination, stdout=subprocess.DEVNULL)
        expected = PREVIOUS / "combined-cli" / alignment / scenario
    else:
        destination = ROOT / "combined-classification" / alignment / scenario / f"chunk-{size}"
        runCommand("run", "--combined-drift", *common, "--chunk-size", size, "--output", destination,
                   stdout=subprocess.DEVNULL)
        expected = PREVIOUS / "combined-classification" / alignment / scenario / f"chunk-{size}"
    current = getEvents(destination / "events.jsonl")
    old = getEvents(expected / "events.jsonl")
    for record in old:
        # Early archived runs predate the added detector name on the update event.
        if size is not None and record["event"] == "update":
            record["detector"] = "combined"
    assert current == old, destination
    assert loadJson(destination / "metrics.json") == loadJson(expected / "metrics.json"), destination
    print(f"Combined {alignment}/{scenario}/{size}: exact event and metric parity", flush=True)


def runPooled(size):
    source = ROOT / "validation-aligned/noisy"
    out = ROOT / f"pooled-votes/chunk-{size}"
    runCommand("report", "--events", source/f"chunk-{size}-run-1"/"events.jsonl", "--truth", source/"truth.json",
               "--max-delay", 2*size, "--compare-pooled", "--output", out, stdout=subprocess.DEVNULL)
    result = loadJson(out / "metrics.json")
    expected = {25: (1365, 75), 100: (1130, 500)}[size]
    vote = result["vote_sensitivity"]
    assert (vote["pooled_correct"], vote["equal_model_score_ties"]) == expected
    print(f"Pooled votes {size}: expected alternate accuracy and ties", flush=True)


def main():
    waitForIndex()
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(runValidation, ("aligned", "offset")))
    with ThreadPoolExecutor(max_workers=3) as executor:
        work = [executor.submit(runOverlap)]
        work.extend(executor.submit(runTrace, (a, n)) for a in ("aligned", "offset") for n in (25, 100))
        work.extend(executor.submit(runCombined, (*setup, size)) for setup in SETUPS for size in (None, 25, 100))
        work.extend(executor.submit(runPooled, size) for size in (25, 100))
        for job in work:
            job.result(timeout=900)
    # Schedule the latency experiment after the other jobs have finished.
    runCommand("--runs", ROOT, "--index", INDEX, "--output", ROOT/"anytime-comparison",
               module="experiments.compare_anytime")
    print("Full replay and experiment suite complete.", flush=True)


if __name__ == "__main__":
    main()
