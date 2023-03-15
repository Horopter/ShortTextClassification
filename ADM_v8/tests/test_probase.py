from contextlib import closing, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from conceptstream.cli import main, runStream
from conceptstream.model import Settings
from conceptstream.probase import Probase, audit, buildIndex
from conceptstream.text import Encoder
from conceptstream.validation import generate, readRecords, reportFromEvents, writeJson, writeLines


def writeGraph(root):
    isa = root / "isa.sql"
    stop = root / "stop.sql"
    rows = [
        ("fruit", "apple", 8, 48, 16), ("fruit", "mango", 20, 48, 20), ("fruit", "pear", 20, 48, 20),
        ("device", "apple", 8, 48, 16), ("device", "iphone", 20, 48, 20), ("device", "nokia", 20, 48, 20),
        ("fruit tree", "mango", 20, 40, 20), ("fruit tree", "pear", 20, 40, 20),
        ("credit union", "bank of america", 6, 6, 6), ("organism", "apple", 2, 10, 16),
        ("food", "café\\'s", 4, 4, 4), ("fruit", "apple", 8, 48, 16),
    ]

    def statement(row):
        concept, entity, number, conceptTotal, entityTotal = row
        fields = [concept, entity, number, 1, conceptTotal, 1, 0, 0, 0, entityTotal, 1]
        return "INSERT INTO `isa_core` VALUES (" + ", ".join(f"'{value}'" for value in fields) + ", 0.01);\n"

    isa.write_text("".join(map(statement, rows)), encoding="utf-8")
    stop.write_text("INSERT INTO `stop_concept` VALUES ('organism');\n", encoding="utf-8")
    return isa, stop


class ProbaseTests(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.isa, self.stop = writeGraph(self.root)

    def test_import_deduplicates_and_recovers_escaped_entity(self):
        db = self.root / "all.sqlite"
        report = buildIndex(self.isa, self.stop, db, None, 0.65)
        self.assertEqual(report["isa_rows"], 12)
        self.assertEqual(report["unique_edges"], 11)
        self.assertEqual(audit(self.isa, self.stop, 3)["stop_rows"], 1)
        with closing(Probase(db)) as graph:
            self.assertEqual(graph.candidates("apple"), (("device", "device", 0.5), ("fruit", "fruit", 0.5)))
            self.assertEqual(graph.candidates("café's"), (("food", "food", 1.0),))
            self.assertEqual(graph.literal_sense("fruit tree"), "fruit")
            self.assertEqual(graph.role("fruit"), "concept")
            self.assertIsNone(graph.literal_sense("organism"))
            self.assertAlmostEqual(graph.sense_similarity("device", "fruit"), 64 / 864)
        with self.assertRaises(FileExistsError):
            buildIndex(self.isa, self.stop, db, None, 0.65)

    def test_scoped_index_keeps_entity_support_but_limits_lookup(self):
        db = self.root / "scoped.sqlite"
        buildIndex(self.isa, self.stop, db, {"apple", "iphone", "bank of america"}, 0.65)
        with closing(Probase(db)) as graph:
            self.assertIsNone(graph.role("pear"))
            self.assertEqual(graph.db.execute("SELECT count(*) FROM edges WHERE concept = 'fruit'").fetchone()[0], 3)
            encoder = Encoder(graph)
            self.assertEqual(encoder.terms("The bank of America; apple"), [("bank of america", "entity"), ("apple", "entity")])
            self.assertEqual(encoder.encode("apple iphone"), {("device", "device"): 1.5})
            self.assertEqual(encoder.encode("apple"), {("device", "device"): 0.5})

    def test_index_remains_unpublished_on_selected_bad_counts(self):
        db = self.root / "bad.sqlite"
        with self.isa.open("a", encoding="utf-8") as source:
            source.write("INSERT INTO `isa_core` VALUES ('bad', 'bad', '2', '1', '1', '1', '0', '0', '0', '1', '1', 0);\n")
        with self.assertRaisesRegex(ValueError, "invalid typicality counts"):
            buildIndex(self.isa, self.stop, db, None, 0.65)
        self.assertFalse(db.exists())

    def test_raw_stream_determinism_and_report(self):
        db = self.root / "data.sqlite"
        buildIndex(self.isa, self.stop, db, None, 0.65)
        stream = self.root / "stream.jsonl"
        truth = self.root / "truth.json"
        writeLines(stream, ({"id": str(i), "text": term, "label": label} for i, (term, label) in enumerate(
            [("mango", "produce"), ("pear", "produce"), ("iphone", "devices"), ("nokia", "devices"), ("apple iphone", "devices")]
        )))
        writeJson(truth, {"boundaries": [2]})
        with closing(Probase(db)) as graph:
            runs = []
            for name in ("first", "second"):
                metrics, manifest = runStream(graph, stream, truth, self.root / name, Settings(chunk_size=2), 0.5, 4, chart=False)
                runs.append(manifest["events_sha256"])
                self.assertEqual(metrics["drift_truth"]["matched"], [{"boundary": 2, "delay_documents": 1}])
                self.assertEqual(metrics["predictions"], 3)
                self.assertEqual(metrics, reportFromEvents(self.root / name / "events.jsonl", [2], 4))
            self.assertEqual(*runs)
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["report", "--events", str(self.root / "first" / "events.jsonl"), "--truth", str(truth),
                                   "--max-delay", "4", "--compare-pooled", "--output", str(self.root / "report")]), 0)
        self.assertTrue((self.root / "report" / "accuracy.png").is_file())
        result = json.loads((self.root / "report" / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(result["vote_sensitivity"]["pooled_neighbors"], 5)

    def test_independent_generator_and_record_contract(self):
        counts = generate(self.root, "noisy", 500, 0.05, 72)
        rows = list(readRecords(self.root / "records.jsonl"))
        self.assertEqual(counts["boundaries"], [500, 1000])
        self.assertEqual(sum(row.label == "devices" for row in rows[:500]), 25)
        bad = self.root / "duplicate.jsonl"
        record = json.dumps({"id": "id", "text": "apple", "label": "produce"})
        bad.write_text(record + "\n" + record + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate record id"):
            list(readRecords(bad))

    def test_combined_detection_cli_scores_both_windows_and_suppresses_the_later_alert(self):
        db = self.root / "combined.sqlite"
        buildIndex(self.isa, self.stop, db, None, 0.65)
        stream = self.root / "input.jsonl"
        truth = self.root / "truth.json"
        output = self.root / "combined"
        boundary = 213
        writeLines(stream, ({"id": str(index), "text": "mango" if index < boundary else "iphone",
                              "label": "produce" if index < boundary else "devices"}
                             for index in range(boundary + 100)))
        writeJson(truth, {"boundaries": [boundary]})
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["detect", "--combined", "--index", str(db), "--input", str(stream),
                                   "--truth", str(truth), "--output", str(output)]), 0)
        with (output / "events.jsonl").open() as source:
            events = list(map(json.loads, source))
        self.assertEqual(events[0]["index"], 49)
        self.assertEqual([event["index"] for event in events if len(event["checks"]) == 2][0], 199)
        emitted = [event["emitted"] for event in events if event["alert"]]
        self.assertEqual(emitted, [{"index": 237, "window": 25, "distance": 1.0, "alert": True}])
        self.assertEqual(events[-1]["suppressed"],
                         [{"index": 312, "window": 100, "distance": 1.0, "alert": True, "suppressed_by": 237}])
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertEqual(metrics["drift_truth"]["matched"], [{"boundary": boundary, "delay_documents": 24}])
        self.assertEqual(metrics["drift_truth"]["false_alarms"], 0)

    def test_offset_moves_truth_without_changing_the_generated_topic_rows(self):
        shifted = self.root / "shifted"
        shifted.mkdir()
        generate(self.root, "recurring", 8, 0.0, 72)
        truth = generate(shifted, "recurring", 8, 0.0, 72, offset=3)
        self.assertEqual(truth["boundaries"], [11, 19])
        self.assertEqual(list(readRecords(self.root / "records.jsonl")),
                         list(readRecords(shifted / "records.jsonl"))[3:])
