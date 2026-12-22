"""100,000 vectors with 64 numbers each: memory, speed and how many neighbours are found. Writes
results.json."""

import json
import time

import numpy as np

from quantfind import Codes, Index, exact, made_up, nearest, recall

COUNT, DIMS, QUESTIONS = 100_000, 64, 500


def timed(function):
    begin = time.perf_counter()
    value = function()
    return value, time.perf_counter() - begin


def searches(x, q, truth, index, settings):
    rows = []
    for cells, check in settings:
        (found, looked), seconds = timed(lambda c=cells, n=check: index.search(q, 10, c, n, x))
        rows.append({
            "cells": cells, "checked": check, "found": round(recall(found, truth), 3),
            "looked_at": round(looked / len(q) / len(x), 4), "ms": round(1000 * seconds / len(q), 3),
        })  # fmt: skip
        print("   ", rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    results = {"vectors": COUNT, "numbers": DIMS, "bytes_uncompressed": 4 * DIMS}
    for name, groups in (("in groups", 500), ("only noise", 0)):
        x, q = made_up(COUNT, DIMS, groups, seed=1), made_up(QUESTIONS, DIMS, groups, seed=2)
        examples = x[:20_000]
        exact(x[:1000], q)
        truth, seconds = timed(lambda x=x, q=q: exact(x, q))
        results[name] = {"exact_ms": round(1000 * seconds / QUESTIONS, 3)}
        for parts in (8, 16):
            if name == "only noise" and parts == 8:
                continue
            index, train = timed(lambda e=examples, p=parts: Index(cells=256, parts=p).train(e))
            _, add = timed(lambda index=index, x=x: index.add(x))
            print(name, parts, f"trained in {train:.1f} s, added in {add:.1f} s, {index.bytes_per_vector():.1f} bytes")  # fmt: skip
            settings = [(c, n) for c in (1, 4, 16) for n in (0, 100)] + [(64, 0), (64, 100)] * (
                name == "only noise"
            )
            results[name][f"{parts} parts"] = {"bytes_per_vector": round(index.bytes_per_vector(), 1), "searches": searches(x, q, truth, index, settings)}  # fmt: skip
        if name == "in groups":  # what the turn brings, without any cells
            rows = {}
            for rotate in (False, True):
                codes = Codes(8, rotate).train(
                    examples - examples.mean(axis=0), np.random.default_rng(0)
                )
                y = x - examples.mean(axis=0)
                error = ((codes.decode(codes.encode(y)) - y) ** 2).sum(axis=1).mean()
                rows["turned" if rotate else "as they are"] = round(
                    float(error / (y**2).sum(axis=1).mean()), 4
                )
            middles = Index(cells=256, parts=8).train(examples).centers
            rows["spread left inside the cells"] = round(float(((x - middles[nearest(x, middles)]) ** 2).sum(axis=1).mean() / (y**2).sum(axis=1).mean()), 4)  # fmt: skip
            results["share_of_the_spread_lost"] = rows
            print(rows, flush=True)
    with open("results.json", "w") as file:
        json.dump(results, file, indent=2)
