import os
import re
import random
import nltk
from bisect import bisect
from collections import Counter
from itertools import accumulate
from pathlib import Path
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer

Dataset = os.path.join(os.path.dirname(__file__), "bbc")

# Parameters
WindowSize = 2          # window size (L)
NegativeExamples = 5    # negative examples per positive example (k)
Alpha = 0.75            # noise distribution exponent
MarkerTokens = ("<s>", "</s>")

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

Sentences = []
for Sentence in SENTENCE_SPLITTER.split(Text):
    Words = [t.lower() if Lowercase else t for t in ExpReg.tokenize(Sentence)]
    if Words:
        Sentences.append(["<s>", *Words, "</s>"] if Markers else Words)


# Stemming
Choice = input("Apply stemming? (n = no, 1 = Porter, 2 = Lancaster, 3 = Snowball): ").strip().lower()
Stemmers = {"1": PorterStemmer(), "2": LancasterStemmer(), "3": SnowballStemmer("english")}
Stemmer = Stemmers.get(Choice)

if Stemmer is None and Choice != "n":
    print("Invalid choice. No stemming applied.")
if Stemmer:
    Sentences = [[t if t in MarkerTokens else Stemmer.stem(t) for t in S] for S in Sentences]

Counts = Counter(t for S in Sentences for t in S)
Vocabulary = sorted(Counts)
print("\nTotal number of tokens:", sum(Counts.values()))
print("Vocabulary size:", len(Vocabulary))


# NOISE WORD SAMPLING
# Weighted unigram distribution: P_alpha(w) = count(w)^alpha / sum of count(w')^alpha
# (the tokens <s> and </s> are never sampled)
NoiseWords = [w for w in Vocabulary if w not in MarkerTokens]
if len(NoiseWords) < 3:
    print("Not enough different words.")
    exit()

Weights = [Counts[w] ** Alpha for w in NoiseWords]
Total = sum(Weights)
Cumulative = list(accumulate(w / Total for w in Weights))   # cumulative distribution (last element = 1)


def NoiseWord(center, context):
    """Draw a random number between 0 and 1 and select the word whose interval contains it."""
    while True:
        Word = NoiseWords[min(bisect(Cumulative, random.random()), len(NoiseWords) - 1)]
        if Word != center and Word != context:
            return Word


# TRAINING DATASET
def Pairs():
    """(center, context) pairs: distance 1 (left, right), then distance 2 (left, right)...
    The window stays inside the sentence. <s> and </s> cannot be center words."""
    for Sentence in Sentences:
        for i, center in enumerate(Sentence):
            if center in MarkerTokens:
                continue
            for distance in range(1, WindowSize + 1):
                for j in (i - distance, i + distance):
                    if 0 <= j < len(Sentence):
                        yield center, Sentence[j]


def Examples():
    """(center, context or noise word, label): each positive example is followed by its k negative examples."""
    for center, context in Pairs():
        yield center, context, 1
        for _ in range(NegativeExamples):
            yield center, NoiseWord(center, context), 0


def ReadWord(prompt):
    """Read one word and normalize it like the text (lowercase, stemming)."""
    Words = ExpReg.tokenize(input(prompt))
    if len(Words) != 1:
        print("Please enter exactly one word.")
        return None
    Word = Words[0].lower() if Lowercase else Words[0]
    Word = Stemmer.stem(Word) if Stemmer else Word
    if Word not in Counts:
        print(f'"{Word}" is not in the vocabulary.')
        return None
    return Word


# DISPLAY (CENTER, CONTEXT)
def Show(headers, rows):
    """Print the rows as an aligned table, followed by the number of rows."""
    print()
    print("".join(f"{h:<25}" for h in headers))
    Count = 0
    for row in rows:
        print("".join(f"{value!s:<24} " for value in row))
        Count += 1
    print("Number of rows:", Count)


while True:
    print("\nDisplay (Center, Context)")
    print("1. One center\n2. Entire centers\n3. Entire dataset\n4. Quit")
    Choice = input("Your choice: ").strip()

    if Choice == "1":
        Center = ReadWord("Center: ")
        if Center:
            Show(["Center", "Context"], (p for p in Pairs() if p[0] == Center))

    elif Choice == "2":
        Show(["Center", "Context"], Pairs())

    elif Choice == "3":
        Show(["Center", "Context/noise word", "Label"], Examples())

    elif Choice == "4":
        break
    else:
        print("Invalid choice.")