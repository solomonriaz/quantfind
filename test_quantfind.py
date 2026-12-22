import numpy as np
import pytest

from quantfind import Codes, Index, distances, exact, kmeans, made_up, nearest, recall


def test_distances():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(7, 5)), rng.normal(size=(9, 5))
    slow = [[((x - y) ** 2).sum() for y in b] for x in a]
    assert distances(a, b) == pytest.approx(np.array(slow))


def test_exact_search():
    x, q = made_up(3000, 16, seed=1), made_up(20, 16, seed=2)
    slow = np.argsort(((x[None] - q[:, None]) ** 2).sum(axis=2), axis=1)[:, :10]
    assert (exact(x, q) == slow).all()


def test_kmeans_finds_clear_groups_and_uses_all_centers():
    rng = np.random.default_rng(3)
    middles = 100 * rng.normal(size=(8, 4))
    x = np.repeat(middles, 50, axis=0) + rng.normal(size=(400, 4))
    centers = kmeans(x, 40, rng)
    assert len(np.unique(nearest(x, centers))) == 40
    assert distances(x, centers).min(axis=1).max() < 40


def test_a_turn_changes_no_distance():
    x = made_up(3000, 32, seed=4)
    turn = Codes(4).train(x, np.random.default_rng(0)).turn
    assert turn.T @ turn == pytest.approx(np.eye(32), abs=1e-4)


def test_the_table_gives_the_distance_to_the_decoded_vector():
    x = made_up(3000, 32, seed=5)
    codes = Codes(8).train(x, np.random.default_rng(0))
    stored = codes.encode(x[:200])
    quick = codes.look_up(codes.table(x[500]), stored)
    slow = ((codes.decode(stored) - x[500]) ** 2).sum(axis=1)
    assert quick == pytest.approx(slow, rel=1e-3)


def test_every_code_is_the_closest_one():
    x = made_up(2000, 16, seed=6)
    codes = Codes(2, rotate=False).train(x, np.random.default_rng(0))
    stored, error = codes.encode(x), ((codes.decode(codes.encode(x)) - x) ** 2).sum(axis=1)
    rng = np.random.default_rng(1)
    for _ in range(50):
        other = stored.copy()
        other[:, rng.integers(2)] = rng.integers(256, size=len(x))
        assert (((codes.decode(other) - x) ** 2).sum(axis=1) >= error - 1e-5).all()


def test_distances_are_too_small_by_the_error_of_the_codes():
    """Every typical part is the middle of the parts it stands for. So on average, the true squared
    distance is the estimated one plus the squared error of the code."""
    x, q = made_up(5000, 32, seed=7), made_up(30, 32, seed=8)
    codes = Codes(4).train(x, np.random.default_rng(0), rounds=40)
    stored = codes.encode(x)
    error = ((codes.decode(stored) - x) ** 2).sum(axis=1).mean()
    missing = [
        (((x - a) ** 2).sum(axis=1) - codes.look_up(codes.table(a), stored)).mean() for a in q
    ]
    assert np.mean(missing) == pytest.approx(error, rel=0.02)


def test_turning_helps():
    x = made_up(6000, 32, seed=9)
    errors = []
    for rotate in (False, True):
        codes = Codes(4, rotate).train(x, np.random.default_rng(0))
        errors.append(((codes.decode(codes.encode(x)) - x) ** 2).sum(axis=1).mean())
    assert errors[1] < errors[0]


@pytest.fixture(scope="module")
def small():
    x = made_up(8000, 32, groups=100, seed=10)
    index = Index(cells=64, parts=8).train(x)
    index.add(x[:5000])
    index.add(x[5000:])
    return x, index, made_up(100, 32, groups=100, seed=11)


def test_searching(small):
    x, index, q = small
    truth = exact(x, q)
    shares = [recall(index.search(q, cells=c)[0], truth) for c in (1, 4, 64)]
    assert shares == sorted(shares) and shares[-1] > 0.6
    checked = [
        recall(index.search(q, cells=64, check=n, originals=x)[0], truth) for n in (50, 8000)
    ]
    assert checked[0] > shares[-1] + 0.1 and checked[1] == 1.0


def test_every_vector_is_stored_once(small):
    _, index, q = small
    assert sorted(np.concatenate(index.numbers)) == list(range(8000))
    found, looked = index.search(q[:3], cells=64)
    assert looked == 3 * 8000 and (found >= 0).all()


def test_too_few_vectors(small):
    x, _, q = small
    index = Index(cells=2, parts=8).train(x)
    index.add(x[:4])
    found, _ = index.search(q[:1], k=10, cells=2)
    assert sorted(found[0].tolist()) == [-1] * 6 + [0, 1, 2, 3]


def test_mistakes_are_reported():
    with pytest.raises(ValueError):
        Codes(5).train(made_up(1000, 32), np.random.default_rng(0))
    with pytest.raises(ValueError):
        Index(cells=100).train(made_up(50, 32))
