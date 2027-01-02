import os
import math
import nltk
from collections import Counter
from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer

Dataset = os.path.join(os.path.dirname(__file__), "bbc")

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

nltk.download("stopwords", quiet=True)
StopWords = set(stopwords.words("english"))

# Normalization
Choice = input("Apply stemming? (n = no, 1 = Porter, 2 = Lancaster, 3 = Snowball): ").strip().lower()
Stemmers = {"1": PorterStemmer(), "2": LancasterStemmer(), "3": SnowballStemmer("english")}
Stemmer = Stemmers.get(Choice)
if Stemmer is None and Choice != "n":
    print("Invalid choice. No stemming applied.")


def ReadFile(path):
    """Read as UTF-8, fall back to latin-1."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return Path(path).read_text(encoding="latin-1")


def Tokenize(text):
    """Lowercase, tokenize, remove stop words, then stem (if a stemmer was chosen)."""
    Words = [w for w in ExpReg.tokenize(text.lower()) if w not in StopWords]
    return [Stemmer.stem(w) for w in Words] if Stemmer else Words


# Training
Categories = sorted(c for c in os.listdir(Dataset) if os.path.isdir(os.path.join(Dataset, c)))
DocumentCounts = {}
WordCounts = {}

for c in Categories:
    Files = [f for f in os.listdir(os.path.join(Dataset, c)) if f.endswith(".txt")]
    DocumentCounts[c] = len(Files)
    WordCounts[c] = Counter()
    for f in Files:
        WordCounts[c].update(Tokenize(ReadFile(os.path.join(Dataset, c, f))))

V = len(set().union(*WordCounts.values()))                 # vocabulary size
N = sum(DocumentCounts.values())                           # number of documents
Priors = {c: DocumentCounts[c] / N for c in Categories}
TotalWords = {c: sum(WordCounts[c].values()) for c in Categories}


def Likelihood(word, c):
    """P(word | c) with Laplace smoothing."""
    return (WordCounts[c][word] + 1) / (TotalWords[c] + V)


def Classify(text):
    Words = Tokenize(text)
    Scores = {}
    for c in Categories:
        Scores[c] = math.log(Priors[c])
        for word in Words:
            Scores[c] += math.log(Likelihood(word, c))
    return max(Scores, key=Scores.get)


print("Number of documents:", N)
print("Vocabulary size:", V)
for c in Categories:
    print(c, "Documents:", DocumentCounts[c], "Words:", TotalWords[c], "Prior:", round(Priors[c], 4))

print("Predicted category:", Classify(input("\nEnter a text to classify: ")))
