import random
from src.partA.cache_io import load_tokens
from src.partA.bootstrap import bootstrap_alpha, ls_fit

#the bootstrap draws verses at random to see how much alpha can change
#we always used seed 42 for these draws, so here we check if we would get another result with another seed

#first case: english with whitespace, a normal case
verses= load_tokens("en", "ws_raw")

#42 is the seed we use everywhere, the other 7 are picked at random
for seed in [42, 1, 2, 3, 11, 150, 1000, 73]:
    #the seed decides which verses are drawn
    #same seed => same draws => same result every time, another seed => other draws
    random.seed(seed) 
    #bootstrap_alpha builds 1000 new versions of the text, in each one some verses appear more than once and some are missing
    #it computes alpha on each version and returns the 95% interval: [lower limit, upper limit]
    #ls_fit means alpha is computed with least squares on the 500 most frequent words
    print("seed", bootstrap_alpha(verses, ls_fit))

#second case: finnish with bpe8000, the shakiest case
#here the real alpha is the closest to the edge of its interval (alpha 0.8975, upper limit 0.8987 with seed 42)
#so if another seed can push alpha outside the interval, it would most likely happen here
verses= load_tokens("fi", "bpe8000")
for seed in [42, 1, 2, 3, 11, 150, 1000, 73]:
    random.seed(seed) 
    print("seed", bootstrap_alpha(verses, ls_fit))


#how to read the output: one line per seed, in the same order as the list
#if the lines are almost the same, the seed doesn't matter

#does the result depend on seed 42?
#no. for en ws_raw the limits change by at most 0.0008 and alpha (1.0686) is always inside
#for fi bpe8000 they change by at most 0.0013 and alpha (0.8975) is always inside, even though this is the shakiest case
#the interval itself is about 0.013 wide, so the change is only about one tenth of it

#why 1000 resamples?
#for the 95% interval we drop the lowest 2.5% and the highest 2.5%, with 1000 alphas this is 25 on each side
#so the limits don't depend on only one or two extreme values

#are 1000 resamples enough?
#each seed is like doing the whole bootstrap again with new draws
#if 1000 was too few, the limits would be quite different each time
#they are almost the same, which to me means 1000 is enough, at least for these two cases

#why do we keep 42?
#the number itself is not important, but with a fixed seed everyone gets the same numbers when they run the code

#potential problem: we tested only 2 of the 35 language x tokenization combinations
#potential problem: we tested only least squares, not MLE

"""
compilation log

python3 -m src.partA.seed_test
seed [1.05860742 1.07183218]
seed [1.05870059 1.07185406]
seed [1.05812022 1.0717461 ]
seed [1.0585283  1.07143055]
seed [1.05850799 1.07185722]
seed [1.05815146 1.07154534]
seed [1.05876913 1.07180357]
seed [1.05886675 1.07144073]
seed [0.88599879 0.89865566]
seed [0.88601187 0.89927911]
seed [0.88593563 0.89937571]
seed [0.88640642 0.89907432]
seed [0.88626412 0.89992663]
seed [0.88580569 0.89953255]
seed [0.88551004 0.8995288 ]
seed [0.8860369  0.89927688]
"""
