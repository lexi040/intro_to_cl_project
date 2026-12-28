"""
Test 2: the Heaps curve must never go down and must end at the vocabulary size.

"""

from src.partB.brown_loader import brown_docs
from src.partB.heaps import heaps


def check_curve(docs, step):
    """Checks one Heaps curve against the real number of words and types."""
    xs, ys = heaps(docs, step)
    tokens = [t for doc in docs for t in doc]

    # the number of different words never goes down
    for i in range(1, len(ys)):
        assert ys[i] >= ys[i - 1]

    # the curve ends at the last word and at the vocabulary size
    assert xs[-1] == len(tokens)
    assert ys[-1] == len(set(tokens))


def test_small_example():
    """8 words, checked by hand: the curve must be (3, 2), (6, 4), (8, 5)."""
    docs = [["cat", "slept", "cat", "ate"], ["dog", "slept", "cat", "ran"]]
    xs, ys = heaps(docs, step=3)
    assert list(xs) == [3, 6, 8]
    assert list(ys) == [2, 4, 5]
    check_curve(docs, step=3)


def test_brown():
    """The same check on the whole Brown corpus."""
    check_curve(brown_docs(), step=1000)


if __name__ == "__main__":
    test_small_example()
    test_brown()
    print("all tests passed")