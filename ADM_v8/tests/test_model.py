from collections import Counter
from concurrent.futures import Future
from itertools import repeat
from math import sqrt
from random import Random
import unittest
from unittest.mock import patch

from conceptstream.adaptive import replayCombined
from conceptstream.detection import CombinedDetector
from conceptstream.model import Center, ChunkModel, Record, Settings, cosine, driftDistance, fitChunk, norm, predict, replay
from conceptstream.validation import Evaluation, scoreDrift
from conceptstream.window import RollingFits
from experiments.combine_overlap import deduplicateAlerts
from experiments.compare_anytime import verifyChecks
from experiments.compare_overlap import compareWindows, fitWindows


A = {("plants", "tree"): 1.0}
B = {("devices", "phone"): 1.0}


def center(vector, label):
    return Center(vector, label, 1, label, norm(vector))


class GeometryTests(unittest.TestCase):
    def test_compound_coordinates_and_full_norm(self):
        left = {("plants", "apple"): 3.0, ("plants", "pear"): 4.0}
        right = {("plants", "apple"): 2.0, ("companies", "pear"): 2.0}
        self.assertAlmostEqual(cosine(left, right), 6.0 / (5.0 * sqrt(8.0)))
        self.assertEqual(cosine(A, {}), 0.0)

    def test_directed_drift(self):
        single = ChunkModel(0, (center(A, "a"),), 1, True)
        mixed = ChunkModel(1, (center(A, "a"), center(B, "b")), 1, True)
        disjoint = ChunkModel(2, (center(B, "b"),), 1, True)
        self.assertEqual(driftDistance(single, single), 0.0)
        self.assertEqual(driftDistance(single, mixed), 0.0)
        self.assertEqual(driftDistance(mixed, single), 0.5)
        self.assertEqual(driftDistance(disjoint, single), 1.0)
        self.assertIsNone(driftDistance(single, ChunkModel(3, (), 0, True)))

    def test_center_is_mean_of_original_coordinates(self):
        model = fitChunk(0, [A, B, {}], ["a", "a", "empty"], Random(12), 10)
        self.assertEqual(model.centers[0].vector, {("plants", "tree"): 0.5, ("devices", "phone"): 0.5})
        self.assertEqual(model.centers[0].size, 2)
        self.assertTrue(model.converged)
        self.assertEqual(len(model.centers), 1)

    def test_empty_center_and_label_ties_are_deterministic(self):
        model = fitChunk(0, [A, A], ["b", "a"], Random(12), 10)
        self.assertEqual([(item.label, item.size) for item in model.centers], [("a", 2)])

    def test_eq1_adds_base_model_votes(self):
        first = ChunkModel(0, (center(A, "a"), center(B, "b")), 1, True)
        second = ChunkModel(1, (center(A, "a"),), 1, True)
        self.assertEqual(predict(A, [first, second], 5, Counter(a=1, b=2))[:2], ("a", {"a": 1.5, "b": 0.5}))
        self.assertEqual(predict({}, [first, second], 5, Counter(a=1, b=2))[:2], ("b", {}))


class ReplayTests(unittest.TestCase):
    def test_rolling_detector_preserves_every_check_and_reset_model(self):
        reference = CombinedDetector()
        rolling = CombinedDetector(rolling=True)
        with patch("conceptstream.detection.RollingFits", side_effect=lambda size: RollingFits(size, maxCoordinates=2)):
            sparseFallback = CombinedDetector(rolling=True)
        thresholdVector = A | {("devices", "phone"): sqrt(24)}
        extraVector = {("stores", "shop"): 1.0}
        documents = (
            [({}, "empty")] * 50 + [(A, "a")] * 163 + [(thresholdVector, "b")] * 122
            + [(A, "a"), (A, "b"), (extraVector, "c"), (B, "b"), ({}, "empty")] * 40
        )

        def score(detector):
            checks = [check for vector, label in documents if (check := detector.observe(vector, label))]
            events = [check.event for check in checks]
            windows = [(e["index"], e["checks"], e["emitted"], e["suppressed"]) for e in events]
            resets = [(c.alert_model, c.alert_labels) for c in checks if c.alert_model is not None]
            return windows, resets

        original, resets = score(reference)
        self.assertTrue(any(e[2] and e[2]["distance"] == 0.8 for e in original))
        self.assertTrue(any(c["distance"] is None for e in original for c in e[1]))
        for detector in (rolling, sparseFallback):
            windows, newResets = score(detector)
            verifyChecks(original, windows, len(documents))
            self.assertEqual(resets, newResets)

    def test_a_late_delivery_cannot_count_as_detection_of_a_later_change(self):
        check = {"index": 1106, "source_index": 611, "distance": 0.81, "alert": True}
        score = scoreDrift([check], [513, 1013], 200, first_index=49, records=1513)
        self.assertEqual(score["matched"], [])
        self.assertEqual((score["misses"], score["false_alarms"]), (2, 1))

    def test_anytime_predictions_use_the_last_completed_ensemble_and_log_late_alerts(self):
        class ManualWorker:
            def __init__(self):
                self.jobs = []

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def submit(self, work, *args):
                future = Future()
                self.jobs.append((future, work, args))
                return future

            def finish(self):
                for future, work, args in self.jobs:
                    if not future.done():
                        future.set_result(work(*args))

        for arriveDuringReplay in (True, False):
            with self.subTest(arrive_during_replay=arriveDuringReplay):
                worker = ManualWorker()

                def records():
                    for index in range(240):
                        if index == 239 and arriveDuringReplay:
                            worker.finish()
                        topic = "a" if index < 213 else "b"
                        yield Record(str(index), topic, topic)
                    worker.finish()

                with patch("conceptstream.adaptive.ThreadPoolExecutor", return_value=worker):
                    events = list(replayCombined(records(), {"a": A, "b": B}.__getitem__,
                                                  Settings(chunk_size=25), {}, anytime=True))
                alert = next(e for e in events if e["event"] == "drift" and e["alert"])
                self.assertEqual(alert["index"], 237)
                self.assertEqual(alert["delivered_index"], 238 if arriveDuringReplay else None)
                resets = [e for e in events if e["event"] == "reset"]
                predictions = {e["index"]: e for e in events if e["event"] == "prediction"}
                self.assertNotIn(237, predictions[238]["models"])
                if arriveDuringReplay:
                    self.assertEqual([e["index"] for e in resets], [238])
                    self.assertEqual(predictions[239]["models"], [237])
                else:
                    self.assertEqual(resets, [])
                    self.assertNotIn(237, predictions[239]["models"])
                evaluation = Evaluation()
                for event in events:
                    evaluation.accept(event)
                result = evaluation.summarize([213], 200)
                self.assertEqual(result["drift_truth"]["misses"], 0)
                self.assertEqual(result["delivered_drift_truth"]["misses"], 0 if arriveDuringReplay else 1)

    def test_combined_alert_resets_after_prediction_and_discards_pending_training(self):
        boundary = 213
        records = [Record(str(i), "a", "plants") if i < boundary else Record(str(i), "b", "devices")
                   for i in range(boundary + 100)]
        events = list(replayCombined(records, {"a": A, "b": B}.__getitem__, Settings(chunk_size=25), {}))
        resets = [event for event in events if event["event"] == "reset"]
        self.assertEqual([(e["index"], e["window"]) for e in resets], [(237, 25)])
        alerted = [event for event in events if event["index"] == 237]
        self.assertEqual([e["event"] for e in alerted], ["prediction", "drift", "reset"])
        self.assertNotIn(237, alerted[0]["models"])
        nextPrediction = next(e for e in events if e["event"] == "prediction" and e["index"] == 238)
        self.assertEqual((nextPrediction["predicted"], nextPrediction["models"]), ("devices", [237]))
        self.assertEqual(next(e for e in events if e["event"] == "update" and e["index"] == 249)["training_records"], 12)
        suppressed = [a for e in events if e["event"] == "drift" for a in e["suppressed"]]
        self.assertEqual([(e["index"], e["window"]) for e in suppressed], [(312, 100)])

    def test_combined_drift_warmup_is_independent_of_classification_warmup(self):
        evaluation = Evaluation()
        records = [Record(str(i), "a", "plants") for i in range(40)]
        for event in replayCombined(records, lambda _: A, Settings(chunk_size=25), {}):
            evaluation.accept(event)
        metrics = evaluation.summarize([30], 200)
        self.assertEqual(metrics["predictions"], 15)
        self.assertEqual(metrics["resets"], 0)
        self.assertEqual(metrics["drift_truth"]["warmup_boundaries"], 1)
        self.assertEqual(metrics["drift_truth"]["misses"], 0)

    def test_multi_window_dedup_uses_the_last_emission_and_keeps_the_first_score(self):
        alerts = [{"index": index, "window": size, "distance": distance, "alert": True}
                  for index, size, distance in ((175, 100, 0.93), (101, 25, 0.99), (101, 100, 0.97),
                                                (99, 25, 0.81), (199, 100, 0.85))]
        emitted, suppressed = deduplicateAlerts(alerts, 100)
        self.assertEqual([(row["index"], row["distance"]) for row in emitted], [(99, 0.81), (199, 0.85)])
        self.assertEqual([row["suppressed_by"] for row in suppressed], [99, 99, 99])
        tied, _ = deduplicateAlerts(alerts[1:3], 100)
        self.assertEqual(tied[0]["window"], 25)

    def test_rolling_pairs_recover_shifted_boundary_only_with_a_clean_reference(self):
        size, boundary = 25, 63
        settings = Settings(chunk_size=size)
        vectors = [A] * boundary + [B] * size
        labels = ["a"] * boundary + ["b"] * size
        models = fitWindows(vectors, labels, settings)
        for separation, delays in ((1, []), (size, [{"boundary": boundary, "delay_documents": size - 1}])):
            with self.subTest(separation=separation):
                checks = compareWindows(models, size, 1, separation, settings.drift_threshold)
                scored = scoreDrift(checks, [boundary], 2 * size, first_index=size, records=len(vectors))
                self.assertEqual(scored["matched"], delays)
                self.assertEqual(scored["false_alarms"], 0)

    def test_mixed_chunk_bridges_orthogonal_topics(self):
        for chunkSize in (25, 100):
            settings = Settings(chunk_size=chunkSize)
            for shift, expected in ((0, [1.0, 0.0]), (13, [0.5, 0.0])):
                with self.subTest(chunk_size=chunkSize, shift=shift):
                    boundary = 2 * chunkSize + shift
                    records = [
                        Record(str(index), "old", "old") if index < boundary else Record(str(index), "new", "new")
                        for index in range(4 * chunkSize)
                    ]
                    events = replay(records, {"old": A, "new": B}.__getitem__, settings, trace_drift=True)
                    checks = [event for event in events if event["event"] == "drift"][-2:]
                    self.assertEqual([check["distance"] for check in checks], expected)
                    self.assertEqual([check["alert"] for check in checks], [shift == 0, False])
                    if shift:
                        self.assertEqual(checks[0]["center_cosines"], [[0.0], [1.0]])
                        self.assertEqual(checks[0]["best_cosines"], [0.0, 1.0])
                        self.assertEqual(checks[1]["center_cosines"], [[1.0, 0.0]])

    def test_threshold_inclusive_and_drift_updates_later_predictions(self):
        boundaryVector = {("plants", "tree"): 0.2, ("devices", "phone"): sqrt(0.96)}
        vectors = {"old": A, "switch": boundaryVector}
        records = [Record("0", "old", "plants"), Record("1", "switch", "devices"), Record("2", "switch", "devices")]
        events = list(replay(records, vectors.__getitem__, Settings(chunk_size=1)))
        self.assertEqual([event["event"] for event in events],
                         ["update", "prediction", "drift", "update", "prediction", "drift", "update"])
        self.assertEqual(events[1]["predicted"], "plants")
        self.assertEqual(events[2]["distance"], 0.8)
        self.assertTrue(events[2]["alert"])
        self.assertEqual(events[3]["models"], [1])
        self.assertEqual(events[4]["predicted"], "devices")

    def test_current_labels_cannot_influence_current_predictions(self):
        def events(label):
            records = [Record(str(index), "text", name) for index, name in enumerate(["old", "old", label, label, "future"])]
            return list(replay(records, lambda _: A, Settings(chunk_size=2)))

        def predictions(label):
            return [(e["id"], e["predicted"], e["models"]) for e in events(label) if e["event"] == "prediction" and e["chunk"] == 1]

        self.assertEqual(predictions("x"), predictions("y"))
        self.assertEqual(len([e for e in events("x") if e["event"] == "prediction"]), 3)

    def test_missing_features_and_bounded_history(self):
        records = [Record(str(i), text, "class") for i, text in enumerate(["a", "none", "b", "b"])]
        events = list(replay(records, {"a": A, "b": B, "none": {}}.__getitem__, Settings(chunk_size=1, history=2)))
        self.assertIsNone([e for e in events if e["event"] == "drift"][0]["distance"])
        self.assertEqual(events[-1]["models"], [2, 3])

    def test_metrics_respect_warmup_duplicate_alerts_and_non_drift_checks(self):
        evaluation = Evaluation()
        evaluation.accept({"event": "update", "records": 5, "represented": 5})
        for index in range(5, 20):
            evaluation.accept({"event": "prediction", "index": index, "predicted": "a", "actual": "a"})
        evaluation.accept({"event": "update", "chunk": 1, "index": 19, "records": 15, "represented": 12})
        for index, alert in zip([6, 9, 10, 14, 16, 19], repeat(True)):
            evaluation.accept({"event": "drift", "index": index, "alert": alert, "distance": 1.0})
        metrics = evaluation.summarize([2, 8, 15, 17], 2)
        self.assertEqual(metrics["predictions"], 15)
        self.assertEqual(metrics["incremental_accuracy"], 1.0)
        truth = metrics["drift_truth"]
        self.assertEqual(truth["warmup_boundaries"], 1)
        self.assertEqual(truth["false_alarms"], 2)
        self.assertEqual(truth["duplicate_alerts"], 1)
        self.assertEqual(truth["misses"], 0)
        self.assertAlmostEqual(truth["mean_delay_documents"], 4 / 3)
