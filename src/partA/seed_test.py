import random
from src.partA.cache_io import load_tokens
from src.partA.bootstrap import bootstrap_alpha, ls_fit

verses= load_tokens("en", "ws_raw")
for seed in [42, 1, 2, 3, 11, 150, 1000, 73]:
    random.seed(seed) 
    print("seed", bootstrap_alpha(verses, ls_fit))

verses= load_tokens("fi", "bpe8000")
for seed in [42, 1, 2, 3, 11, 150, 1000, 73]:
    random.seed(seed) 
    print("seed", bootstrap_alpha(verses, ls_fit))