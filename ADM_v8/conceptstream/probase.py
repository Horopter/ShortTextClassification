"""Import the supplied MySQL dumps into an indexed, local Probase graph."""

from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import fsum, sqrt
from pathlib import Path
import json
import os
import re
import shutil
import sqlite3
import tempfile
from typing import Iterator

from .text import normalize


_QUOTED = rb"'(?:[^'\\]|\\.|'')*'"
_FIELD = rb"(?:" + _QUOTED + rb"|NULL|[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][-+]?[0-9]+)?)"
_ISA_HEAD = re.compile(rb"^INSERT INTO `isa_core` VALUES\s*\(\s*(" + _FIELD + rb")\s*,\s*(" + _FIELD + rb")\s*,\s*")
_ISA_TAIL = re.compile(rb"\s*,\s*".join([b"(" + _FIELD + b")"] * 10) + rb"\s*\);\s*$")
_STOP = re.compile(rb"^INSERT INTO `stop_concept` VALUES\s*\(\s*(" + _FIELD + rb")\s*\);\s*$")
_ESCAPE = re.compile(rb"\\(.)|''")
_MYSQL_ESCAPE = {b"0": b"\0", b"b": b"\b", b"n": b"\n", b"r": b"\r", b"t": b"\t", b"Z": b"\x1a"}


def _readField(value: bytes) -> str | None:
    if value == b"NULL":
        return None
    if not value.startswith(b"'"):
        return value.decode("ascii")
    unquoted = value[1:-1]
    if b"\\" in unquoted or b"''" in unquoted:
        def unescape(match: re.Match[bytes]) -> bytes:
            escaped = match[1]
            return b"'" if escaped is None else _MYSQL_ESCAPE.get(escaped, escaped)
        unquoted = _ESCAPE.sub(unescape, unquoted)
    return unquoted.decode("utf-8")


@dataclass
class Scan:
    rows: int = 0
    digest: str = ""


def _readEdges(
    path: Path, scan: Scan, concepts: set[str] | None = None,
    terms: set[str] | None = None, *, names_only: bool = False, limit: int | None = None,
) -> Iterator[tuple]:
    checksum = sha256()
    with path.open("rb", buffering=1 << 20) as source:
        for lineNumber, line in enumerate(source, 1):
            checksum.update(line)
            if not line.startswith(b"INSERT"):
                continue
            scan.rows += 1
            try:
                head = _ISA_HEAD.match(line)
                if head is None:
                    raise ValueError("invalid isa_core INSERT")
                rawConcept, rawEntity = _readField(head[1]), _readField(head[2])
                if rawConcept is None or rawEntity is None:
                    raise ValueError("missing concept or entity")
                concept, entity = normalize(rawConcept), normalize(rawEntity)
                if names_only:
                    yield concept, entity
                elif concepts is None or concept in concepts or entity in terms:
                    tail = _ISA_TAIL.match(line, head.end())
                    if tail is None:
                        raise ValueError("invalid isa_core values")
                    count, conceptTotal, entityTotal = (int(_readField(tail[index]) or "0") for index in (1, 3, 8))
                    if not 0 < count <= min(conceptTotal, entityTotal):
                        raise ValueError("invalid typicality counts")
                    if not concept or not entity:
                        raise ValueError("empty concept or entity")
                    yield concept, entity, count, conceptTotal, entityTotal, rawConcept, rawEntity
            except (UnicodeError, ValueError) as exc:
                raise ValueError(f"{path.name}:{lineNumber}: {exc}") from exc
            if limit is not None and scan.rows >= limit:
                break
    scan.digest = checksum.hexdigest()
    if scan.rows == 0:
        raise ValueError(f"{path.name}: no isa_core records found")


def _readStopConcepts(path: Path) -> tuple[set[str], Scan]:
    result = set()
    scan = Scan()
    checksum = sha256()
    with path.open("rb") as source:
        for lineNumber, line in enumerate(source, 1):
            checksum.update(line)
            if not line.startswith(b"INSERT"):
                continue
            match = _STOP.match(line)
            if match is None:
                raise ValueError(f"{path.name}:{lineNumber}: invalid stop_concept INSERT")
            scan.rows += 1
            term = _readField(match[1])
            if term:
                result.add(normalize(term))
    if not scan.rows:
        raise ValueError(f"{path.name}: no stop_concept records found")
    scan.digest = checksum.hexdigest()
    return result, scan


def audit(isa: Path, stop: Path, limit: int) -> dict:
    if limit < 1:
        raise ValueError("Audit sample size must be positive")
    scan = Scan()
    examples = []
    for concept, entity, count, cTotal, eTotal, _, _ in _readEdges(isa, scan, limit=limit):
        if len(examples) < 3:
            examples.append({"concept": concept, "entity": entity, "count": count,
                             "p_entity_given_concept": count / cTotal,
                             "p_concept_given_entity": count / eTotal})
    stops, stopScan = _readStopConcepts(stop)
    return {"sampled_relationships": scan.rows, "isa_bytes": isa.stat().st_size,
            "stop_rows": stopScan.rows, "distinct_stop_concepts": len(stops), "examples": examples}


_SCHEMA = """
CREATE TABLE edges (
    concept TEXT NOT NULL, entity TEXT NOT NULL,
    frequency INTEGER NOT NULL, concept_total INTEGER NOT NULL, entity_total INTEGER NOT NULL,
    PRIMARY KEY (concept, entity)
) WITHOUT ROWID;
CREATE TABLE names (term TEXT PRIMARY KEY, display TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE exclusion (term TEXT PRIMARY KEY) WITHOUT ROWID;
CREATE TABLE scope (term TEXT PRIMARY KEY) WITHOUT ROWID;
CREATE TABLE senses (concept TEXT PRIMARY KEY, representative TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE postings (
    representative TEXT NOT NULL, entity TEXT NOT NULL, weight REAL NOT NULL,
    PRIMARY KEY (representative, entity)
) WITHOUT ROWID;
CREATE INDEX postings_by_entity ON postings(entity, representative, weight);
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
"""

_INSERT_EDGE = """
INSERT INTO edges VALUES (?, ?, ?, ?, ?)
ON CONFLICT(concept, entity) DO UPDATE SET
    frequency = max(edges.frequency, excluded.frequency),
    concept_total = max(edges.concept_total, excluded.concept_total),
    entity_total = max(edges.entity_total, excluded.entity_total)
"""


def _writeEdgeBatch(db: sqlite3.Connection, rows: list[tuple]) -> None:
    db.executemany(_INSERT_EDGE, (row[:5] for row in rows))
    names = {pair for c, e, _, _, _, cName, eName in rows for pair in ((c, cName), (e, eName))}
    db.executemany("INSERT OR IGNORE INTO names VALUES (?, ?)", sorted(names))


def _constructSenses(db: sqlite3.Connection, floor: float) -> tuple[int, int]:
    db.execute("CREATE TEMP TABLE current_vector(entity TEXT PRIMARY KEY, weight REAL) WITHOUT ROWID")
    ordered = db.execute("""
        SELECT concept FROM edges
        WHERE NOT EXISTS (SELECT 1 FROM exclusion WHERE term = concept)
        GROUP BY concept ORDER BY max(concept_total) DESC, concept
    """)
    concepts = representatives = 0
    for (concept,) in ordered:
        vector = [(entity, weight) for entity, weight in db.execute(
            "SELECT entity, CAST(frequency AS REAL) / concept_total FROM edges WHERE concept = ? ORDER BY entity",
            (concept,),
        )]
        length = sqrt(fsum(weight * weight for _, weight in vector))
        normalized = [(entity, weight / length) for entity, weight in vector]
        db.execute("DELETE FROM current_vector")
        db.executemany("INSERT INTO current_vector VALUES (?, ?)", normalized)
        chosen = db.execute("""
            SELECT p.representative, sum(p.weight * v.weight) AS similarity
            FROM current_vector AS v CROSS JOIN postings AS p INDEXED BY postings_by_entity
            ON p.entity = v.entity GROUP BY p.representative
            HAVING similarity >= ? ORDER BY similarity DESC, p.representative LIMIT 1
        """, (floor,)).fetchone()
        representative = chosen[0] if chosen else concept
        if chosen is None:
            db.executemany("INSERT INTO postings VALUES (?, ?, ?)",
                           ((concept, entity, weight) for entity, weight in normalized))
            representatives += 1
        db.execute("INSERT INTO senses VALUES (?, ?)", (concept, representative))
        concepts += 1
    return concepts, representatives


def buildIndex(isa: Path, stop: Path, output: Path, scope: set[str] | None, floor: float) -> dict:
    """Build a complete or vocabulary-scoped index, then publish it atomically."""
    if not 0 < floor <= 1:
        raise ValueError("Sense similarity floor must be greater than zero and at most 1")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Index already exists: {output}")
    if scope is not None:
        scope = {normalize(term) for term in scope if normalize(term)}
        if not scope:
            raise ValueError("Scope vocabulary is empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    exclusions, stopScan = _readStopConcepts(stop)
    if scope is not None:
        scopeScan = Scan()
        needed = set(scope)
        for concept, entity in _readEdges(isa, scopeScan, names_only=True):
            if entity in scope:
                needed.add(concept)
    else:
        needed = None
    with tempfile.TemporaryDirectory(prefix=".probase-", dir=output.parent) as scratch:
        temp = Path(scratch) / "index.sqlite"
        with closing(sqlite3.connect(temp)) as db:
            db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-131072;" + _SCHEMA)
            scan = Scan()
            retained = 0
            batch = []
            for row in _readEdges(isa, scan, needed, scope):
                batch.append(row)
                if len(batch) == 4096:
                    _writeEdgeBatch(db, batch)
                    retained += len(batch)
                    batch.clear()
            if batch:
                _writeEdgeBatch(db, batch)
                retained += len(batch)
            if scope is not None and scopeScan.digest != scan.digest:
                raise ValueError("Relationship dump changed during indexing")
            if not retained:
                raise ValueError("No Probase relationships match the requested index")
            db.commit()
            db.execute("CREATE INDEX edges_by_entity ON edges(entity, concept, frequency, entity_total)")
            db.executemany("INSERT INTO exclusion VALUES (?)", ((term,) for term in sorted(exclusions)))
            if scope is not None:
                db.executemany("INSERT INTO scope VALUES (?)", ((term,) for term in sorted(scope)))
            concepts, representatives = _constructSenses(db, floor)
            lookup = scope if scope is not None else (row[0] for row in db.execute("SELECT term FROM names"))
            tokens = max(len(term.split()) for term in lookup)
            report = {"schema": 1, "scoped": scope is not None, "vocabulary_size": len(scope) if scope is not None else None,
                      "vocabulary_sha256": (sha256("\n".join(sorted(scope)).encode("utf-8")).hexdigest()
                                            if scope is not None else None),
                      "max_term_tokens": tokens, "isa_sha256": scan.digest, "stop_sha256": stopScan.digest,
                      "isa_rows": scan.rows, "stop_rows": stopScan.rows, "retained_rows": retained,
                      "unique_edges": db.execute("SELECT count(*) FROM edges").fetchone()[0],
                      "sense_concepts": concepts, "sense_representatives": representatives,
                      "sense_similarity_floor": floor, "free_disk_bytes": shutil.disk_usage(scratch).free}
            db.executemany("INSERT INTO metadata VALUES (?, ?)",
                           ((key, json.dumps(value)) for key, value in report.items()))
            db.commit()
            if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite did not validate the built index")
        os.link(temp, output)
    return report | {"index_bytes": output.stat().st_size}


class Probase:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            self.metadata = {key: json.loads(value) for key, value in self.db.execute("SELECT * FROM metadata")}
            if self.metadata.get("schema") != 1:
                raise ValueError("Unsupported Probase index schema")
            self.max_term_tokens = self.metadata["max_term_tokens"]
            self.vocabulary = None
            if self.metadata["scoped"]:
                self.vocabulary = {term for (term,) in self.db.execute("SELECT term FROM scope")}
        except BaseException:
            self.db.close()
            raise
        self.role = lru_cache(maxsize=32_768)(self._getRole)
        self.literal_sense = lru_cache(maxsize=16_384)(self._getLiteralSense)
        self.candidates = lru_cache(maxsize=2048)(self._getCandidates)
        self._getPostingCount = lru_cache(maxsize=16_384)(self._getPostingCount)
        self._getSimilarity = lru_cache(maxsize=16_384)(self._getSimilarity)

    def close(self) -> None:
        self.db.close()

    def _getRole(self, term: str) -> str | None:
        if self.vocabulary is not None and term not in self.vocabulary:
            return None
        concept = self.db.execute("SELECT max(concept_total) FROM edges WHERE concept = ?", (term,)).fetchone()[0]
        entity = self.db.execute("SELECT max(entity_total) FROM edges WHERE entity = ?", (term,)).fetchone()[0]
        if not concept and not entity:
            return None
        return "concept" if (concept or 0) >= (entity or 0) else "entity"

    def _getLiteralSense(self, term: str) -> str | None:
        row = self.db.execute("SELECT representative FROM senses WHERE concept = ?", (term,)).fetchone()
        return row[0] if row else None

    def _getCandidates(self, term: str) -> tuple[tuple[str, str, float], ...]:
        return tuple(self.db.execute("""
            SELECT representative, e.concept, CAST(frequency AS REAL) / entity_total
            FROM edges e JOIN senses s ON s.concept = e.concept WHERE e.entity = ? ORDER BY e.concept
        """, (term,)))

    def sense_similarity(self, first: str, second: str) -> float:
        return 1.0 if first == second else self._getSimilarity(*sorted((first, second)))

    def _getPostingCount(self, representative: str) -> int:
        # A bounded count finds short lists without walking the largest lists.
        return self.db.execute("""
            SELECT count(*) FROM (SELECT 1 FROM postings WHERE representative = ? LIMIT 2048)
        """, (representative,)).fetchone()[0]

    def _getSimilarity(self, first: str, second: str) -> float:
        if self._getPostingCount(first) > self._getPostingCount(second):
            first, second = second, first
        # Drive the join from the shorter list, with both scans keyed by entity.
        score = self.db.execute("""
            SELECT coalesce(sum(a.weight * b.weight), 0.0)
            FROM postings a CROSS JOIN postings b ON b.entity = a.entity
            WHERE a.representative = ? AND b.representative = ?
        """, (first, second)).fetchone()[0]
        return min(1.0, score)


# Public names retained for existing callers.
build_index = buildIndex
