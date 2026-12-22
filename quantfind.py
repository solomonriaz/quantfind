"""Finds similar vectors in a fraction of the memory.

A million vectors with 128 numbers take 512 MB, and comparing a question with all of them is slow. Two
ideas help. Sort the vectors into cells, and look only into the cells that are close to the question.
And do not store the vectors. Store a short code for each, in which every byte stands for the closest
of 256 typical pieces.
"""

from __future__ import annotations

import numpy as np


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """[a, b]: squared distances between all rows of a and all rows of b."""
    return np.maximum((a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1) - 2 * a @ b.T, 0)


def nearest(x: np.ndarray, centers: np.ndarray, batch: int = 8192) -> np.ndarray:
    return np.concatenate([distances(x[i : i + batch], centers).argmin(axis=1) for i in range(0, len(x), batch)])  # fmt: skip


def kmeans(x: np.ndarray, k: int, rng: np.random.Generator, rounds: int = 15, centers: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Moves k centers to the middle of the points that are closest to them, again and again."""
    if len(x) < k:
        raise ValueError(f"{k} centers need at least {k} points")
    if centers is None:
        centers = x[rng.choice(len(x), k, replace=False)]
    for _ in range(rounds):
        who = nearest(x, centers)
        order = np.argsort(who, kind="stable")
        used, first, count = np.unique(who[order], return_index=True, return_counts=True)
        centers = centers.copy()
        centers[used] = np.add.reduceat(x[order], first, axis=0) / count[:, None]
        empty = np.setdiff1d(np.arange(k), used)
        if len(empty):  # a center without points moves next to a busy one
            busy = used[np.argsort(-count)[: len(empty)]]
            empty = empty[: len(busy)]
            centers[empty] = centers[busy] * (1 + 1e-3 * rng.normal(size=(len(busy), 1)))
    return centers.astype(x.dtype)


class Codes:
    """Product quantization (Jégou, Douze and Schmid, 2011). A vector is cut into parts, and each part
    is replaced by the number of the closest of 256 typical parts.

    With `rotate`, all vectors are turned first, so that every part has about the same to say and
    parts have little in common (Ge, He, Ke and Sun, 2014). Turning does not change any distance.
    """

    def __init__(self, parts: int, rotate: bool = True, size: int = 256) -> None:
        self.parts, self.rotate, self.size = parts, rotate, size

    def train(self, x: np.ndarray, rng: np.random.Generator, rounds: int = 15) -> Codes:
        n, dims = x.shape
        if dims % self.parts:
            raise ValueError(f"{dims} numbers cannot be cut into {self.parts} equal parts")
        self.width, self.turn = dims // self.parts, np.eye(dims, dtype=x.dtype)
        if self.rotate:
            # Start with the main directions, dealt out so that all parts vary equally.
            spread, main = np.linalg.eigh(x.T @ x / n)
            room = [[] for _ in range(self.parts)]
            weight = np.zeros(self.parts)
            for d in np.argsort(-spread):
                free = [p for p in range(self.parts) if len(room[p]) < self.width]
                p = min(free, key=lambda p: weight[p])
                room[p].append(d)
                weight[p] += np.log(max(spread[d], 1e-12))
            self.turn = main[:, np.concatenate(room)].astype(x.dtype)
        books = [None] * self.parts
        for step in range(8 if self.rotate else 1):
            y = x @ self.turn
            each = rounds if step in (0, 7) else 3
            books = [kmeans(y[:, self._part(p)], self.size, rng, each, books[p]) for p in range(self.parts)]  # fmt: skip
            self.books = np.stack(books)  # [part, code, number]
            if self.rotate and step < 7:  # the turn that brings the vectors closest to their codes
                left, _, right = np.linalg.svd(x.T @ self._typical(self._encode(y)))
                self.turn = (left @ right).astype(x.dtype)
        return self

    def _part(self, p: int) -> slice:
        return slice(p * self.width, (p + 1) * self.width)

    def _encode(self, y: np.ndarray) -> np.ndarray:
        return np.stack([nearest(y[:, self._part(p)], self.books[p]) for p in range(self.parts)], axis=1).astype(np.uint8)  # fmt: skip

    def _typical(self, codes: np.ndarray) -> np.ndarray:
        return self.books[np.arange(self.parts), codes].reshape(len(codes), -1)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return self._encode(x @ self.turn)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return self._typical(codes) @ self.turn.T

    def table(self, question: np.ndarray) -> np.ndarray:
        """[part, code]: the squared distance of the question to every typical part. The distance to
        any code is then a sum of a few numbers from this table."""
        q = (question @ self.turn).reshape(self.parts, 1, self.width)
        return ((self.books - q) ** 2).sum(axis=2)

    def look_up(self, table: np.ndarray, codes: np.ndarray) -> np.ndarray:
        return np.take(table.ravel(), codes + np.arange(self.parts) * self.size).sum(axis=1)


class Index:
    def __init__(
        self, cells: int = 256, parts: int = 8, rotate: bool = True, seed: int = 0
    ) -> None:
        self.cells, self.codes, self.rng = cells, Codes(parts, rotate), np.random.default_rng(seed)

    def train(self, x: np.ndarray) -> Index:
        """Learns the cells and the typical parts from examples."""
        self.centers = kmeans(x, self.cells, self.rng)
        # The code describes only where in its cell a vector is, which is much less to say.
        self.codes.train(x - self.centers[nearest(x, self.centers)], self.rng)
        self.numbers = [np.zeros(0, np.int32) for _ in range(self.cells)]
        self.stored = [np.zeros((0, self.codes.parts), np.uint8) for _ in range(self.cells)]
        self.count = 0
        return self

    def add(self, x: np.ndarray) -> None:
        """The new vectors get the next free numbers."""
        cell = nearest(x, self.centers)
        codes = self.codes.encode(x - self.centers[cell])
        for c in np.unique(cell):
            mine = np.flatnonzero(cell == c)
            self.numbers[c] = np.concatenate(
                [self.numbers[c], (mine + self.count).astype(np.int32)]
            )
            self.stored[c] = np.concatenate([self.stored[c], codes[mine]])
        self.count += len(x)

    def search(self, questions: np.ndarray, k: int = 10, cells: int = 8, check: int = 0, originals: np.ndarray | None = None) -> tuple[np.ndarray, int]:  # fmt: skip
        """The numbers of the k closest vectors for every question, and how many codes it looked at.

        With `check`, the best `check` candidates are compared again with the `originals`. These can
        stay on disk (np.memmap), as only a few of them are read."""
        found = np.full((len(questions), k), -1, np.int64)
        looked = 0
        order = np.argsort(distances(questions, self.centers), axis=1)[:, :cells]
        for i, question in enumerate(questions):
            numbers = np.concatenate([self.numbers[c] for c in order[i]])
            guess = np.concatenate([self.codes.look_up(self.codes.table(question - self.centers[c]), self.stored[c]) for c in order[i]])  # fmt: skip
            looked += len(numbers)
            keep = max(k, check)
            if len(guess) > keep:
                best = np.argpartition(guess, keep)[:keep]
                numbers, guess = numbers[best], guess[best]
            if check:
                guess = ((originals[numbers] - question) ** 2).sum(axis=1)
            best = numbers[np.argsort(guess, kind="stable")[:k]]
            found[i, : len(best)] = best
        return found, looked

    def bytes_per_vector(self) -> float:
        fixed = self.centers.nbytes + self.codes.books.nbytes + self.codes.turn.nbytes
        return self.codes.parts + 4 + fixed / max(self.count, 1)


def exact(x: np.ndarray, questions: np.ndarray, k: int = 10) -> np.ndarray:
    """Compares every question with every vector."""
    found = []
    for i in range(0, len(questions), 256):
        d = distances(questions[i : i + 256], x)
        best = np.argpartition(d, k, axis=1)[:, :k]
        found.append(
            np.take_along_axis(best, np.take_along_axis(d, best, axis=1).argsort(axis=1), axis=1)
        )
    return np.concatenate(found)


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    """The share of the true neighbours that were found."""
    return float(np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found.tolist(), truth.tolist())]))  # fmt: skip


def made_up(count: int, dims: int = 64, groups: int = 500, seed: int = 0) -> np.ndarray:
    """Vectors like those that describe pictures or texts: in groups, and with a few directions in
    which they vary a lot. Without groups they are just noise."""
    rng = np.random.default_rng(seed)
    if not groups:
        return rng.normal(size=(count, dims)).astype(np.float32)
    shared = np.random.default_rng(12345)  # the same world for every seed
    size = 1 / np.sqrt(1 + np.arange(dims))
    turn = np.linalg.qr(shared.normal(size=(dims, dims)))[0]
    middles = shared.normal(size=(groups, dims)) * size
    x = middles[rng.integers(groups, size=count)] + 0.5 * rng.normal(size=(count, dims)) * size
    return (x @ turn).astype(np.float32)
