# quantfind

[![tests](https://github.com/solomonriaz/quantfind/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/quantfind/actions/workflows/tests.yml)

Finds similar vectors in a fraction of the memory. 100,000 vectors with 64 numbers take 25.6 MB. Here they take 1.35 MB. A search then finds 38% of the ten closest vectors, and 98% if it may take a second look at the original vectors of its 100 best candidates.

```python
from quantfind import Index, exact, made_up, recall

vectors, questions = made_up(50_000, seed=1), made_up(200, seed=2)  # 64 numbers each
index = Index(cells=256, parts=8).train(vectors[:20_000])
index.add(vectors)

truth = exact(vectors, questions)
found, _ = index.search(questions, k=10, cells=16)
print(f"{index.bytes_per_vector():.1f} bytes per vector, {recall(found, truth):.0%} found")
found, _ = index.search(questions, k=10, cells=16, check=100, originals=vectors)
print(f"with a second look at 100 originals, {recall(found, truth):.0%}")
```

This prints 14.9 bytes and 47%, then 100%. The tables of the index are shared by all vectors, so it takes fewer bytes per vector when there are more of them.

## Inspired by Meta

[Faiss](https://github.com/facebookresearch/faiss) is Meta's library for finding similar vectors. Some of its methods keep only a compressed form of the vectors, and it still gives good answers. That sounded impossible to me, so I built the two ideas behind it from scratch.

This is an independent project. It is not affiliated with Meta and contains no code of Faiss. For real work, use Faiss.

## How it works

**Cells.** The vectors are sorted into 256 cells around typical vectors. A question only looks into the cells that are closest to it.

**Codes.** Within a cell, only the difference to its middle is stored. It is cut into 8 parts of 8 numbers. For each part there are 256 typical pieces, and the vector remembers the number of the closest one. That is one byte per part ([Jégou, Douze and Schmid, 2011](https://doi.org/10.1109/TPAMI.2010.57)). To compare a question with a code, you add up 8 numbers from a small table.

**A turn.** Some parts carry more information than others, and then one byte is too little for them. So all vectors are first turned in a way that is learned from examples. That changes no distance and makes the parts more equal ([Ge, He, Ke and Sun, 2014](https://doi.org/10.1109/TPAMI.2013.240)). In the benchmark, the codes then lose 18.1% of the spread of the data instead of 21%.

**A second look.** The codes are good at finding candidates and bad at sorting them. If you still have the original vectors, the best 100 candidates can be compared exactly.

## Results

From `results.json`, written by `python benchmark.py`: 100,000 made-up vectors in 500 overlapping groups, 500 questions, on my laptop. "Found" is the share of the true ten closest vectors.

| Code | Bytes per vector | Cells | Looked at | Found | Found with a second look | ms per question |
| --- | --- | --- | --- | --- | --- | --- |
| all numbers | 256 | all | 100% | 100% |  | 0.73 |
| 8 bytes | 13.5 | 1 | 0.6% | 36.6% | 90.8% | 0.07 |
| 8 bytes | 13.5 | 4 | 2.8% | 37.8% | 97% | 0.24 |
| 8 bytes | 13.5 | 16 | 10.3% | 37.8% | 98.3% | 0.84 |
| 16 bytes | 21.5 | 1 | 0.6% | 56.9% | 92% | 0.10 |
| 16 bytes | 21.5 | 4 | 2.8% | 59.5% | 98.4% | 0.35 |
| 16 bytes | 21.5 | 16 | 10.3% | 60.2% | 100% | 1.27 |

With one cell and a second look, it finds 91% in a tenth of the time that numpy needs to compare everything. With 4 cells it is 97% in a third of the time. With 16 cells it finds hardly more and takes longer than comparing everything, because numpy is very good at one large multiplication.

## Where it fails

If the vectors are pure noise, there are no groups, and close vectors can be in any cell.

| Code | Bytes per vector | Cells | Looked at | Found | Found with a second look | ms per question |
| --- | --- | --- | --- | --- | --- | --- |
| all numbers | 256 | all | 100% | 100% |  | 0.66 |
| 16 bytes | 21.5 | 16 | 6.9% | 29.6% | 39% | 1.10 |
| 16 bytes | 21.5 | 64 | 27.6% | 41.5% | 74.7% | 4.32 |

With 64 cells it finds three quarters and takes almost seven times as long as comparing everything.

## Run it

```
git clone https://github.com/solomonriaz/quantfind
cd quantfind
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

- The second look needs the original vectors somewhere. Only 100 of them are needed per question, so they could stay on a disk. I have not tried that.
- Vectors can be added and never removed.
- If new vectors look very different from the examples, the typical pieces fit badly. Then the index has to be trained again.

## License

MIT, for the code in this repository.
