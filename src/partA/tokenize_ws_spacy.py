"""
Whitespace and spaCy tokenizers for the aligned verses of all 5 languages.
Saves ws_raw, ws_lower and spacy token files to the cache.
"""

from src.partA.data_processing import read_bible, align_verses
from src.partA.config import SPACY_MODELS, CACHE_DIR
import json
import spacy
from src.partA.analysis import get_word_frequencies, plot_zipf
from src.partA.cache_io import save_tokens

def tokenize_ws_raw(verses):
    """
    Splits each verse on whitespace without any other changes.
    Returns a list of verses, each verse is a list of tokens.
    """
    result = []
    for verse in verses:
        #split() cuts the text at every space and changes nothing else
        #so punctuation stays on the word: "heaven" and "heaven," are two different types
        tokens=verse["text"].split()
        result.append(tokens)
    return result

def tokenize_ws_lower(verses, language):
    """
    Lowercases each verse (with Turkish rules for tr) and splits it on whitespace.
    """
    result = []
    for verse in verses:
        #lowercase first, then split. now "The" and "the" are the same type
        tokens = lowercase(verse["text"], language).split()
        result.append(tokens)
    return result

def lowercase(text, language):
    """
    Lowercases text. For Turkish, maps İ to i and I to ı first,
    since Python's lower() does not handle the Turkish dotted/dotless i.
    """
    #turkish has two different letters: I => ı and İ => i
    #python's lower() turns I into i, which is another letter in turkish, and turns İ into i plus an extra dot
    #i tested it and a word with 7 letters became 8 characters long
    #so we replace these two letters by hand before lower()
    if language =="tr":
        text = text.replace("İ", "i").replace("I", "ı")
    return text.lower()

def tokenize_spacy(verses, language):
    """
    Tokenizes each verse with spaCy, removes punctuation and spaces, and lowercases tokens.
    Turkish uses spacy.blank("tr") because there is no small Turkish model.
    """
    if language == "tr":
        #spacy has no small trained model for turkish, blank("tr") only splits with rules
        #this is fine for us because we only need the tokens
        nlp = spacy.blank("tr")
    else:
        nlp = spacy.load(SPACY_MODELS[language])
    result = []
    for verse in verses:
        doc = nlp(verse["text"])
        tokens=[]
        for t in doc:
            #the project pdf asks for spacy lowercased and without punctuation
            if not t.is_punct and not t.is_space:
                tokens.append(lowercase(t.text, language))
        result.append(tokens)
    return result

if __name__ == "__main__":
    #only the verses that exist in all 5 languages, so every language has the same content
    corpus = align_verses(read_bible())
    for language, verses in corpus.items():
        save_tokens(language, "ws_raw", tokenize_ws_raw(verses))
        save_tokens(language, "ws_lower", tokenize_ws_lower(verses, language))
        save_tokens(language, "spacy", tokenize_spacy(verses, language))
        get_word_frequencies([token for verse in tokenize_ws_raw(verses) for token in verse])
        plot_zipf({"ws_raw": [token for verse in tokenize_ws_raw(verses) for token in verse]}, language)
        print(language, "done")


#why three tokenizations?
#ws_raw is the simplest one, ws_lower shows what lowercasing changes, spacy also separates and removes the punctuation

#why replace() and not PyICU for turkish?
#PyICU can also do it, but it is an extra package to install for only two letters

#what does "word" mean in turkish?
#turkish is agglutinative, one word can carry many suffixes: ev = house, evde = in the house, evlerimizden = from our houses
#ev-ler-imiz-den = house + plural + our + from
#with whitespace and spacy all of these are different types, even if they come from the same word
#so in turkish a "word" is often what english says with several words

#what did we find? (tokens / different types)
#          ws_raw              ws_lower            spacy
#en   169,323 / 12,054    169,323 / 11,444    169,655 / 5,826
#fr   163,385 / 17,599    163,385 / 16,966    165,165 / 10,190
#de   158,856 / 16,098    158,856 / 15,208    158,956 / 8,604
#fi   126,195 / 27,159    126,195 / 26,529    127,124 / 17,972
#tr   113,907 / 28,159    113,907 / 26,419    113,832 / 22,911
#finnish and turkish have fewer tokens but more than twice as many types as english
#because every form with a suffix is a new type
#lowercasing removes only a few types, spacy removes many more, mostly because the punctuation is not stuck to the words anymore

#potential problem: turkish uses rules and the other languages use a trained model, so spacy is not exactly the same for all

"""
compilation log

python3 -m src.partA.tokenize_ws_spacy
en done
fr done
de done
fi done
tr done
"""
