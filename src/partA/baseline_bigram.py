"""
Word-bigram baseline: generates fake verses from bigram counts of the real
tokens, for every tokenization scheme. Saves them as {language}_bigram_{scheme}.json.
"""

import json
import random
from src.partA.config import CACHE_DIR, SEED, LANGUAGES
from src.partA.cache_io import load_tokens, save_tokens


def build_bigram_table(verses):
    """
    Builds a dictionary mapping each token to the list of tokens that follow it.
    Repeated followers are kept, so random.choice samples by bigram frequency.
    Pairs never cross verse boundaries.
    """
    #example: "the word and the king" => the: [word, king], word: [and], and: [the]
    table = {}
    for verse in verses:
        #-1 because the last word of a verse has no next word
        for i in range(len(verse) - 1):
            word = verse[i]
            next_word = verse[i + 1]
            #first time we see this word => start an empty list for it
            if word not in table:
                table[word] = []
            #we keep repeated words in the list on purpose
            #if "of" is followed by "the" 100 times, "the" is in the list 100 times, so it is picked more often
            table[word].append(next_word)
    return table

def generate_verse(table, all_tokens, first_word, length):
    """
    Generates one fake verse of the given length, starting from the real first word.
    Each next token is drawn from the followers of the current token. If the
    current token has no followers, a token is drawn from all_tokens (frequency-weighted).
    """
    #every fake verse starts with the real first word. this should be mentioned in the report
    verse = [first_word]
    #stop when the fake verse is as long as the real one
    while len(verse) < length:
        current = verse[-1]
        if current in table:
            #pick one of the words that follow the current word in the real text
            next_word = random.choice(table[current])
        else:
            #dead end: this word is always the last word of its verse, so nothing follows it
            #we pick from all tokens and not from the vocabulary, so frequent words are picked more often
            next_word = random.choice(all_tokens)
        verse.append(next_word)
    return verse

def generate_corpus(table, all_tokens, verses):
    """
    Generates one fake verse for each real verse, with the same first word and length.
    """
    fake_verses = []
    for verse in verses:
        fake = generate_verse(table, all_tokens, verse[0], len(verse))
        fake_verses.append(fake)
    return fake_verses

if __name__ == "__main__":
    for language in LANGUAGES:
        for scheme in ["spacy", "xlmr", "bpe2000", "bpe8000", "bpe32000"]:
            #same seed every time, so everyone gets the same fake verses
            random.seed(SEED)
            verses = load_tokens(language, scheme)
            table = build_bigram_table(verses)
            #one long list with all the tokens, needed for the dead ends
            all_tokens = [t for v in verses for t in v]
            fake_verses = generate_corpus(table, all_tokens, verses)
            save_tokens(language, f"bigram_{scheme}", fake_verses)
            print(language, scheme, len(fake_verses), fake_verses[0][:6])


#what is this baseline for?
#the text looks a bit like the real one, but it has no meaning. we compare its alpha with the real alpha

#how do we understand "roughly the same size" in the project pdf?
#the same number of verses (7,446), and every fake verse is as long as the real one, so the number of tokens is also the same

#problem i had: dead ends
#in english with spacy 219 words have no next word (turkish 2,315), without the else the code crashed with a KeyError
#first i picked a random word from the table, but then every word had the same chance
#so rare words were chosen too often and this makes the zipf curve flatter
#what we decided: pick from all tokens, then frequent words are chosen more often, like in the real text

#what did we find?
#the bigram alpha is almost the same as the real alpha, the difference is at most 0.013 in all 25 combinations
#the fake text keeps roughly the same word frequencies, but the order is meaningless
#which to me means alpha says nothing about word order or syntax

#potential problem: the fake text has fewer different words than the real one (english spacy: 4,992 and 5,826)
#because some rare words are never picked
#potential problem: there is no bigram version of ws_raw and ws_lower

"""
compilation log

python3 -m src.partA.baseline_bigram
en spacy 7446 ['the', 'temple', 'and', 'the', 'word', 'which']
en xlmr 7446 ['▁The', '▁spirit', '▁call', '▁on', '▁him', '▁that']
en bpe2000 7446 ['▁The', '▁same', '▁country', '▁of', '▁your', '▁hour']
en bpe8000 7446 ['▁The', '▁same', '▁country', '▁of', '▁Israel', ',']
en bpe32000 7446 ['▁The', '▁will', '▁not', '▁as', '▁good', '▁for']
fr spacy 7446 ['généalogie', 'de', 'la', 'loi', 'ta', 'maison']
fr xlmr 7446 ['▁Gé', 'ras', '▁le', '▁su', 'iva', 'it']
fr bpe2000 7446 ['▁G', 'ad', 'o', 'que', '▁dans', '▁quelque']
fr bpe8000 7446 ['▁Gén', 'éalog', 'ie', ',', '▁étant', '▁venus']
fr bpe32000 7446 ['▁Généalogie', '▁de', '▁votre', '▁vie', '.', '▁Et']
de spacy 7446 ['dies', 'wort', 'aus', 'deinem', 'auge', 'ziehen']
de xlmr 7446 ['▁Dies', '▁ist', '▁da', '▁brachte', 'n', '▁und']
de bpe2000 7446 ['▁Dies', '▁ist', '▁da', '▁kamen', ',', '▁und']
de bpe8000 7446 ['▁Dies', '▁ist', '▁da', '▁kam', '▁in', '▁das']
de bpe32000 7446 ['▁Dies', '▁ist', '▁da', '▁Leid', '▁tragen', '.']
fi spacy 7446 ['jeesuksen', 'ihastui', 'hän', 'vastasi', 'ja', 'he']
fi xlmr 7446 ['▁Je', 'es', 'uksen', '▁ty', 'kö', 'nsä']
fi bpe2000 7446 ['▁Jeesuksen', '▁luo', 'taan', '▁ja', '▁ne', '▁voima']
fi bpe8000 7446 ['▁Jeesuksen', '▁luo', 'lan', '▁pan', 'etti', '▁ne']
fi bpe32000 7446 ['▁Jeesuksen', '▁luo', ',', '▁joka', '▁pahaa', '▁hän']
tr spacy 7446 ['ibrahim', 'miras', 'bizim', 've', 'mesih', 'isada']
tr xlmr 7446 ['▁İbrahim', 'in', '▁hali', '▁So', 'dom', '▁Kent']
tr bpe2000 7446 ['▁İbrahim', 'in', 'miş', '▁oldu', '.', '▁Ar']
tr bpe8000 7446 ['▁İbrahim', 'dir', '.››', '▁O', '▁zaman', '▁kimse']
tr bpe32000 7446 ['▁İbrahim', '▁aracılığıyla', '▁yeryüzündeki', '▁bütün', '▁bunları', '▁söylüyorum']
"""
