#this is the second test the project pdf asks for:
#V(N) must never go down and must end at the vocabulary size

from src.partB.brown_loader import brown_docs
from src.partB.heaps import heaps


def check_curve(docs, step):
    #xs = words read, ys = different words seen, both come from our heaps function
    xs, ys = heaps(docs, step)
    #all the words in one list, so we can count them in another way and compare
    tokens = [t for doc in docs for t in doc]

    #once we have seen a word it stays counted, so every value must be the same as the one before or bigger
    #assert stops the program with an error if this is not true
    for i in range(1, len(ys)):
        assert ys[i] >= ys[i - 1]

    #the last point must be at the last word of the text
    #and V there must be the size of the vocabulary. set() keeps every word only once, so its length is the vocabulary size
    assert xs[-1] == len(tokens)
    assert ys[-1] == len(set(tokens))


def test_small_example():
    #a tiny text with 8 words, so we can check the answer by hand
    #after 3 words: cat slept cat => cat, slept => 2 different words
    #after 6 words: + ate dog slept => ate and dog are new => 4
    #after 8 words: + cat ran => only ran is new => 5
    #8 is not a multiple of 3, so this also checks that the last point is not lost
    docs = [["cat", "slept", "cat", "ate"], ["dog", "slept", "cat", "ran"]]
    xs, ys = heaps(docs, step=3)
    assert list(xs) == [3, 6, 8]
    assert list(ys) == [2, 4, 5]
    check_curve(docs, step=3)


def test_brown():
    #the same check on the real data: 500 documents, 981,716 words
    #here step is 1000, the same as in run_b1.py
    check_curve(brown_docs(), step=1000)


if __name__ == "__main__":
    test_small_example()
    test_brown()
    print("all tests passed")


#why do we need the small example if we also test brown?
#with brown we can't check the numbers by hand, with 8 words we can

#problem i found: the starter code in the project pdf saves a point only every 1000 words
#brown has 981,716 words, so the last 716 words were missing and the curve did not end at the vocabulary size
#i fixed it in heaps.py: if the text doesn't end exactly at a step, we save the last point too
#now all curves end at 981,716 words and 40,234 different words

#potential problem: this only tests how we count the curve, it doesn't test k and beta from heaps_fit.py

"""
compilation log

python3 -m src.partB.test_heaps
all tests passed
"""
