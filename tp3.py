import os
import re
import nltk
from collections import Counter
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


# N-GRAM ANALYSIS

# Choose the N-gram size
print("\nChoose N-gram:")
print("1. Unigram\n2. Bigram\n3. Trigram\n4. Quadrigram\n5. Custom N-gram")
Answer = input("Your choice: ").strip()

if Answer == "5":
    Answer = input("Enter N: ").strip()
elif Answer not in ("1", "2", "3", "4"):
    Answer = ""

if not Answer.isdecimal() or int(Answer) < 1:
    print("Invalid choice.")
    exit()

n = int(Answer)

if n > len(Tokens):
    print("Not enough tokens to generate this N-gram.")
    exit()

# Generate and count the N-grams
Ngrams = [tuple(Tokens[i:i + n]) for i in range(len(Tokens) - n + 1)]
NgramCounts = Counter(Ngrams)

# Compute the probability of each N-gram
Probabilities = {}

if n == 1:
    # Unigram: P(w_n) = C(w_n) / N
    for gram, freq in NgramCounts.items():
        Probabilities[gram] = freq / len(Tokens)
else:
    # N-gram: P(w_n | history) = C(history + w_n) / C(history)
    HistoryLength = n - 1
    HistoryCounts = Counter(
        tuple(Tokens[i:i + HistoryLength])
        for i in range(len(Tokens) - HistoryLength + 1)
    )
    for gram, freq in NgramCounts.items():
        Probabilities[gram] = freq / HistoryCounts[gram[:-1]]

# Display the results
print(f"\nTotal number of {n}-grams: {len(Ngrams)}")
print(f"Number of unique {n}-grams: {len(NgramCounts)}")
print("\nN-gram\t\tFrequency\tProbability")

for gram, freq in NgramCounts.most_common():
    print(f"{' '.join(gram)}\t\t{freq}\t\t{round(Probabilities[gram], 6)}")

if n == 2:
    print("\nBigram Statistics:")
    print(f"Total bigrams (including repetitions): {len(Ngrams)}")
    print(f"Unique bigrams: {len(NgramCounts)}")
    print(f"Repeated bigram occurrences: {len(Ngrams) - len(NgramCounts)}")
