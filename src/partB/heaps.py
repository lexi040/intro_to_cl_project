
import numpy as np

def heaps(docs, step=1000):
    seen, n, xs, ys = set(), 0, [], []
    for doc in docs:
        for tok in doc:
            seen.add(tok); n += 1
            if n % step == 0: xs.append(n); ys.append(len(seen))

    # save the last point too, if the text does not end exactly at a step
    if n % step != 0: xs.append(n); ys.append(len(seen))
    return np.array(xs), np.array(ys)

#this file calculates the Heap curve
# heaps(docs, step=1000) runs through tokens, acuumulates seen
# and for every 1000 tokens, it saves (N, |V|). Returns xs, ys as numpy arrays.
