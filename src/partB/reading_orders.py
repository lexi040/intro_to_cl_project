import random

def order_grouped(docs):
    """Order (i): (i) documents grouped by genre """
    return list(docs)


def order_random_docs(docs, seed=42):
    """Order (ii): documents in random order"""
    copia = list(docs)                 # superficial copy: it doesn't change the original 
    random.Random(seed).shuffle(copia)
    return copia


def order_random_tokens(docs, seed=42):
    """Order (iii): random token order (flattened tokens, shuffled globally"""
    tokens = [tok for doc in docs for tok in doc]
    random.Random(seed).shuffle(tokens)
    return [tokens]                    # one document for heaps() to take it

#this created the reading orders