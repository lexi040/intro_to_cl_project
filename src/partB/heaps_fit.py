import numpy as np
from scipy.optimize import curve_fit


#heaps law (Heaps, 1978) says how the vocabulary grows while we read a text: V = k * N^beta
#N = how many words we have read so far, V = how many different words we have seen so far
#k = the height of the curve, with a bigger k we have seen more different words early on
#beta = how fast new words keep coming, usually between 0 and 1, so the growth gets slower and slower
#example: with beta = 0.5, if we read 4 times more text we only see 2 times more different words
def heaps_law(N, k, beta):
    return k * N ** beta


#the three reading orders of B1, the words are the same in all of them, only the order changes:
#grouped = documents of the same genre one after another
#random_docs = the documents are shuffled, but the words inside each document stay in order
#random_tokens = all the words are shuffled, so the bursts are destroyed
#we shuffle the documents with 10 different seeds because one shuffle could be special by chance
#this way we get a range for k and beta and not just one number
names = ["grouped"]
for seed in range(42, 52):
    names.append(f"random_docs_seed{seed}")
names.append("random_tokens_seed42")

#every order has its own curve, so we estimate k and beta separately for each one
for name in names:
    #run_b1.py already counted N and V and saved them, here we only read them
    #there is one point every 1000 words plus the last word, so 982 points for each curve
    #column 0 is N, column 1 is V
    data = np.load(f"results/heaps/{name}.npy")
    N = data[:, 0]
    V = data[:, 1]

    #we counted N and V, but k and beta can't be counted in the text, so we estimate them
    #curve_fit starts with a guess (k=1, beta=1), puts it in the formula and gets a V for each point
    #then it compares this V with the V we really counted, squares the differences and adds them up => least squares
    #it keeps changing k and beta until this sum can't get smaller
    #curve_fit returns two things: the best k and beta, and how uncertain they are. we don't use the second one => _
    params, _ = curve_fit(heaps_law, N, V)
    #same order as in heaps_law: first k, then beta
    k, beta = params
    print(name, "k:", round(k, 2), "beta:", round(beta, 3))


#why curve_fit?
#it is the method suggested in the project pdf (B1), and it fits the formula directly to the numbers we counted
#we could also take the log and fit a straight line (log V = log k + beta * log N, so beta is the slope)
#that gives other numbers because the beginning of the curve counts more, so the report should say that we used curve_fit without logs

#why do k and beta change if the text is always the same?
#they are constant for one curve, not for all curves
#the order decides when the new words appear, so every order has another curve
#all curves end at the same 981,716 words and 40,234 different words, but they get there in a different way

#why do random words have a higher k (86.29) and a lower beta (0.447)?
#in a real document the same words are repeated close together (bursts), so new words come later
#when we shuffle all the words the repeats are spread everywhere, so we meet new words earlier => higher k
#but the total is the same, so fewer new words are left for later => lower beta
#the change in beta looks small but beta is an exponent, so with almost 1 million words it matters a lot
#beta is outside the range of all 10 random document orders (0.489-0.527), so it is not only chance

#different words after 10,000 words: grouped 2,063 / random documents 2,419-2,724 / random words 3,491
#different words after 100,000 words: grouped 12,094 / random documents 11,773-12,864 / random words 14,307

#does the genre matter?
#only at the beginning. after 10,000 words grouped is below all 10 random document orders, after 100,000 it is inside their range
#k and beta of grouped (32.06 and 0.518) are also inside their range (k 28.54-48.27, beta 0.489-0.527)
#which to me means the bursts are mostly inside the documents:
#shuffling the documents keeps them, shuffling the words destroys them

#potential problem: k and beta describe the whole curve, so they hide that grouped is slower at the beginning
#potential problem: the first genre in grouped is adventure (56,658 words), so the slow beginning could also come from this genre
#potential problem: we have only one seed for random words, so we can't give a range for it
#potential problem: heaps law is only approximate, the formula never fits all the points exactly
#for grouped at N = 100,000 the formula gives about 12,400 and we counted 12,094

#references: heaps law => Heaps (1978), bursts => Church and Gale (1995) and Altmann et al. (2009), all three are in the project pdf
#van Leijenhorst and van der Weide (2005) derive heaps law by assuming that words are drawn independently
#we don't use their method here, so we can only mention it in the related work, not as our method

"""
compilation log

python3 -m src.partB.heaps_fit
grouped k: 32.06 beta: 0.518
random_docs_seed42 k: 35.38 beta: 0.511
random_docs_seed43 k: 28.82 beta: 0.526
random_docs_seed44 k: 33.64 beta: 0.515
random_docs_seed45 k: 28.54 beta: 0.527
random_docs_seed46 k: 33.83 beta: 0.514
random_docs_seed47 k: 31.63 beta: 0.52
random_docs_seed48 k: 29.92 beta: 0.524
random_docs_seed49 k: 35.84 beta: 0.51
random_docs_seed50 k: 48.27 beta: 0.489
random_docs_seed51 k: 35.3 beta: 0.511
random_tokens_seed42 k: 86.29 beta: 0.447
"""
