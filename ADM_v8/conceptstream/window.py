"""Reuse document dot products across adjacent stride-one window fits."""

from collections import defaultdict
from dataclasses import dataclass
from math import fsum
from random import Random

import numpy as np

from .model import ChunkModel, Coordinate, Vector, compareCenters, fitChunk, norm

SCORE_TOLERANCE = 1e-12
MAX_WINDOW_ITERATIONS = 100


@dataclass
class WindowFit:
    start: int
    slots: np.ndarray
    vectors: list[Vector]
    labels: list[str]
    seeds: list[int]
    weights: np.ndarray | None
    model: ChunkModel | None = None

    def getModel(self) -> ChunkModel:
        if self.model is None:
            self.model = fitChunk(self.start, self.vectors, self.labels, None, MAX_WINDOW_ITERATIONS,
                                  seed_indices=self.seeds)
        return self.model


class RollingFits:
    def __init__(self, capacity: int, *, maxCoordinates: int = 4096):
        self.capacity = capacity
        self.maxCoordinates = maxCoordinates
        self.coordinates: dict[Coordinate, int] = {}
        self.matrix = np.zeros((capacity, min(128, maxCoordinates)))
        self.gram = np.zeros((capacity, capacity))
        self.active = True

    def addDocument(self, index: int, vector: Vector) -> None:
        if not self.active:
            return
        values = np.fromiter(vector.values(), dtype=float, count=len(vector))
        ids = [self.coordinates.setdefault(key, len(self.coordinates)) for key in vector]
        width = len(self.coordinates)
        if width > self.maxCoordinates or values.min(initial=0) < 0:
            # Keep sparse fitting for wide vocabularies or signed custom vectors.
            self.active = False
            self.coordinates.clear()
            self.matrix = np.empty((0, 0))
            return
        if width > self.matrix.shape[1]:
            extra = min(self.maxCoordinates, max(width, self.matrix.shape[1] * 2)) - self.matrix.shape[1]
            self.matrix = np.pad(self.matrix, ((0, 0), (0, extra)))
        slot = index % self.capacity
        row = self.matrix[slot, :width]
        row.fill(0)
        if ids:
            row[ids] = values
        if width:
            dots = np.einsum("ij,j->i", self.matrix[:, :width], row)
            self.gram[slot, :] = dots
            self.gram[:, slot] = dots

    def fitWindow(self, start: int, vectors: list[Vector], labels: list[str], rng: Random) -> WindowFit:
        slots = np.arange(start, start + len(vectors)) % self.capacity
        if self.active:
            valid = self.gram[slots, slots] > 0
        else:
            valid = [bool(norm(vector)) for vector in vectors]
        slots = slots[valid]
        vectors = [vector for vector, present in zip(vectors, valid) if present]
        labels = [label for label, present in zip(labels, valid) if present]
        byLabel = defaultdict(list)
        for index, label in enumerate(labels):
            byLabel[label].append(index)
        seeds = [rng.choice(byLabel[label]) for label in sorted(byLabel)]
        weights = None
        if self.active:
            weights = fitWeights(self.gram[np.ix_(slots, slots)], seeds)
        return WindowFit(start, slots, vectors, labels, seeds, weights)

    def compareWindows(
        self, current: WindowFit, previous: WindowFit, threshold: float, *, trace: bool = False,
    ) -> tuple[list[list[float]], list[float], float | None]:
        left, right = current.weights, previous.weights
        if self.active and left is not None and right is not None:
            if not left.shape[1] or not right.shape[1]:
                return [], [], None
            cross = self.gram[np.ix_(current.slots, previous.slots)]
            weighted = np.einsum("ij,jk->ik", cross, right)
            matrix = np.einsum("ik,ij->kj", left, weighted).clip(0, 1)
            bestMatches = matrix.max(axis=1).tolist()
            distance = 1.0 - fsum(bestMatches) / len(bestMatches)
            if distance < threshold - SCORE_TOLERANCE:
                return matrix.tolist() if trace else [], bestMatches, distance
        # Preserve the reference decision and center representation for alerts and close calls.
        return compareCenters(current.getModel(), previous.getModel(), trace=trace)


def fitWeights(gram: np.ndarray, seeds: list[int]) -> np.ndarray | None:
    """Fit the same arithmetic centroids as coefficients on the input documents."""
    if not seeds:
        return np.zeros((0, 0))
    if len(seeds) == 1:
        return np.ones((len(gram), 1)) / np.sqrt(gram.sum())
    rows = np.arange(len(gram))
    columns = np.arange(len(seeds))
    norms = np.sqrt(gram.diagonal())
    weights = np.zeros((len(rows), len(seeds)))
    weights[seeds, columns] = 1.0
    assignments = None
    for _ in range(MAX_WINDOW_ITERATIONS):
        projected = np.einsum("ij,jk->ik", gram, weights)
        centerNorms = np.sqrt(np.einsum("ij,ij->j", weights, projected))
        scores = projected / (norms[:, None] * centerNorms)
        nextAssignments = scores.argmax(axis=1)
        topTwo = np.partition(scores, len(seeds) - 2, axis=1)[:, -2:]
        if np.any((topTwo[:, 1] > 0) & (topTwo[:, 1] - topTwo[:, 0] <= SCORE_TOLERANCE)):
            # The reference sparse accumulation decides floating-point ties.
            return None
        if np.array_equal(assignments, nextAssignments):
            break
        assignments = nextAssignments
        counts = np.bincount(assignments, minlength=len(seeds))
        nextWeights = np.zeros_like(weights)
        nextWeights[rows, assignments] = 1.0 / counts[assignments]
        nextWeights[:, counts == 0] = weights[:, counts == 0]
        weights = nextWeights
    nonempty = np.bincount(assignments, minlength=len(seeds)) > 0
    weights = weights[:, nonempty]
    projected = np.einsum("ij,jk->ik", gram, weights)
    return weights / np.sqrt(np.einsum("ij,ij->j", weights, projected))
