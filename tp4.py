import os
import re
import nltk
from collections import Counter
from itertools import permutations
from math import prod
from pathlib import Path
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer

Dataset = os.path.join(os.path.dirname(__file__), "bbc")

# Tokenizer: recognizes words, numbers, abbreviations and special expressions.
ExpReg = nltk.RegexpTokenizer(
    r"""(?ix)
    u\.s\.t\.h\.b\.
    | precision[@-]\d+(?:\.\d+)?
    | state-of-the-art
    | (?:https?://|www\.)[^\s<>"')]+[^\s<>"')\.,;:!?]
    | (?:[a-z]\.){2,}
    | (?:mr|mrs|ms|dr|prof|inc|ltd)\.(?=\s+[A-Z0-9]|\s*$)
    | [£$€]\d+(?:,\d{3})*(?:\.\d+)?(?:bn|m|k|million|billion|trillion)?(?![\w])
    | \d+(?:[.,-]\d+)+[a-z]+(?![\w])
    | \d+(?:[.,-]\d+)*(?:%|€|bn|m|k|am|pm|st|nd|rd|th)?(?![\w]|['’]\w)
    | [a-z]+(?:\.[a-z]+)+(?![\w.])
    | \w+(?:[-@/]\w+)*
    """
)

# Split sentences at ?, ., ! and newlines (not at periods inside numbers/acronyms/abbreviations).
SENTENCE_SPLITTER = re.compile(
    r"""[?!\n]+|(?<!\.[A-Za-z])(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bSt)(?<!\bvs)(?:(?<!\w)\.|\.(?!\w))"""
)


def ReadFile(path):
    """Read as UTF-8, fall back to latin-1."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return Path(path).read_text(encoding="latin-1")


def Choose(prompt, items):
    """Show a numbered list, return the chosen item (stop on invalid input)."""
    for i, item in enumerate(items, 1):
        print(i, item)
    Answer = input(prompt).strip()
    if not Answer.isdecimal() or not 1 <= int(Answer) <= len(items):
        print("Invalid choice.")
        exit()
    return items[int(Answer) - 1]


# Choose the text to process
Level = Choose("Choose a level: ", ["One article", "One category", "Entire dataset"])
Categories = sorted(c for c in os.listdir(Dataset) if os.path.isdir(os.path.join(Dataset, c)))

if Level == "Entire dataset":
    Folders = Categories
else:
    print("\nCategories:")
    Folders = [Choose("Choose a category: ", Categories)]

Paths = [os.path.join(Dataset, c, f) for c in Folders
         for f in sorted(os.listdir(os.path.join(Dataset, c))) if f.endswith(".txt")]

if Level == "One article":
    Paths = [os.path.join(Dataset, Folders[0],
                          Choose("Choose an article: ", [os.path.basename(p) for p in Paths]))]

Text = "\n".join(ReadFile(p) for p in Paths)

# Tokenization
Lowercase = input("Convert tokens to lowercase? (y/n): ").strip().lower() == "y"
Markers = input("Add <s> and </s>? (y/n): ").strip().lower() == "y"

Tokens = []
for Sentence in SENTENCE_SPLITTER.split(Text):
    SentenceTokens = [t.lower() if Lowercase else t for t in ExpReg.tokenize(Sentence)]
    if SentenceTokens:
        Tokens += ["<s>", *SentenceTokens, "</s>"] if Markers else SentenceTokens

Vocabulary = set(Tokens)
print("\nTokens:")
print(Tokens)
print("\nTotal number of tokens:", len(Tokens))
print("\nVocabulary:")
print(sorted(Vocabulary))
print("\nNumber of unique tokens:", len(Vocabulary))


# Stemming (optional, applied to the tokens; the tokens <s> and </s> stay unchanged)
Choice = input("\nApply stemming? (n = no, 1 = Porter, 2 = Lancaster, 3 = Snowball): ").strip().lower()
Stemmers = {"1": PorterStemmer(), "2": LancasterStemmer(), "3": SnowballStemmer("english")}
Stemmer = Stemmers.get(Choice)

if Stemmer is None and Choice != "n":
    print("Invalid choice. No stemming applied.")
if Stemmer:
    Tokens = [t if t in ("<s>", "</s>") else Stemmer.stem(t) for t in Tokens]
    print("Total number of tokens after stemming:", len(Tokens))
    print("Number of unique tokens after stemming:", len(set(Tokens)))


# N-GRAM MODELS
WordCounts = Counter(Tokens)
BigramCounts = Counter(zip(Tokens, Tokens[1:]))
TrigramCounts = Counter(zip(Tokens, Tokens[1:], Tokens[2:]))


def ReadWords(prompt):
    """Read the user's input and tokenize it like the text (lowercase, stemming)."""
    Words = [w.lower() if Lowercase else w for w in ExpReg.tokenize(input(prompt))]
    return [Stemmer.stem(w) for w in Words] if Stemmer else Words


def Bigram(previous, word):
    """P(w_n | w_n-1) = C(w_n-1 w_n) / C(w_n-1)"""
    if WordCounts[previous] == 0:
        return 0
    return BigramCounts[(previous, word)] / WordCounts[previous]


def Trigram(first, second, word):
    """P(w_n | w_n-2 w_n-1) = C(w_n-2 w_n-1 w_n) / C(w_n-2 w_n-1)"""
    if BigramCounts[(first, second)] == 0:
        return 0
    return TrigramCounts[(first, second, word)] / BigramCounts[(first, second)]


def Report(scores, title, label, best_label, empty_message):
    """Print the 5 highest non-zero scores."""
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best = [(text, p) for text, p in ranked if p > 0][:5]
    if not best:
        print(empty_message)
        return
    print(f"\n{title}:")
    print(f"Probability\t{label}")
    for text, p in best:
        print(f"{p:.6g}\t\t{text}")
    print(f"\n{best_label}: {best[0][0]} (probability: {best[0][1]:.6g})")


# NEXT WORD ESTIMATION
print("\nNext Word Estimation")
Words = ReadWords("Enter a word or a sequence of words: ")
if not Words:
    print("Please enter at least one word.")
    exit()

# With at least two words: lambda1 * Bigram + lambda2 * Trigram
if len(Words) >= 2:
    try:
        Lambda1 = float(input("Enter lambda1 between 0 and 1 (lambda2 = 1 - lambda1): ").replace(",", "."))
    except ValueError:
        Lambda1 = -1
    if not 0 <= Lambda1 <= 1:
        print("Invalid choice.")
        exit()

# Candidates are the words that follow the last word (</s> can be a next word, <s> cannot)
Probabilities = {}
for previous, word in BigramCounts:
    if previous != Words[-1] or word == "<s>":
        continue

    probability = Bigram(previous, word)
    if len(Words) >= 2:
        probability = Lambda1 * probability + (1 - Lambda1) * Trigram(Words[-2], previous, word)
    Probabilities[word] = probability

Report(Probabilities, "Top candidates", "Next word", "Best next word", "No next word found for this input.")


# ENTIRE SEQUENCE ESTIMATION
print("\nEntire Sequence Estimation")
Words = ReadWords("Enter the words of the sequence: ")

# The number of orderings grows very fast, so the input is limited to 8 words.
if not 2 <= len(Words) <= 8:
    print("Please enter between 2 and 8 words.")
    exit()

# Bigram probability of every ordering (identical orderings are stored once)
Sequences = {}
for order in permutations(Words):
    Sequences[" ".join(order)] = prod(Bigram(a, b) for a, b in zip(order, order[1:]))

print(f"\nNumber of combinations: {len(Sequences)}")

Report(Sequences, "Top combinations", "Sequence", "Most likely sequence", "All combinations have a probability of 0.")
