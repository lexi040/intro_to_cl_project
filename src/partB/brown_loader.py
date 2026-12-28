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


def brown_genres(): #order by genre
    """returns a list of 500 genres aligned with brown_docs().
    genres[i] is the genre of the document docs[i].
    """
    genres = []
    for g in brown.categories():
        for f in brown.fileids(categories=g):
            genres.append(g)
    return genres



#this file loads Brown from NLTK, the function brown_docs() returns 500 docs 
# brown_genres() returns the 500 docs aligned.
## "aligned" means that index i from brown_genres() matches the same document that index i from brown_docs()
## if brown_docs()[7] is document number 8 from Brown (in the order group by genre)
## then brown_genre()[7] is the genre od that same document.