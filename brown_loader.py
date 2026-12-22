from nltk.corpus import brown

def brown_docs():
    """returns 500 documents, each one of them a list of tokens
    documents are ordered by genre, in lowercase without punctuation
    """
    docs = []
    for g in brown.categories():              # 1) for each genre
        for f in brown.fileids(categories=g):  # 2) for every doc of this genre
            tokens = [
                w.lower()
                for w in brown.words(fileids=f)
                if w.isalpha()                     # 3) just letters, without punctuation and numbers
            ]
            docs.append(tokens)
    return docs


def brown_genres():
    """returns a list of 500 genres aligned with brown_docs().
    genres[i] is the genre of the document docs[i].
    """
    genres = []
    for g in brown.categories():
        for f in brown.fileids(categories=g):
            genres.append(g)
    return genres