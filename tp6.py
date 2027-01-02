import os
import re
import math
import nltk
from collections import Counter
from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer

Dataset = os.path.join(os.path.dirname(__file__), "bbc")
TestFolder = r"C:\Users\Samy\Desktop\TP-TAL\BBC_classification_testing\Classification"

# Tokenizer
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


# TRAINING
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
    """c = argmax [ log P(c) + sum of log P(w_i | c) ]"""
    Words = Tokenize(text)
    Scores = {}
    for c in Categories:
        Scores[c] = math.log(Priors[c])
        for word in Words:
            Scores[c] += math.log(Likelihood(word, c))
    return max(Scores, key=Scores.get)


def ClassName(c):
    """Display a class as: class n°4 (sport)"""
    return f"class n°{Categories.index(c) + 1} ({c})" if c else "unknown"


# TESTING
def CorrectClass(path):
    """The correct class is the number (1-5) stored in the matching label file: 001.txt -> 001_label.txt"""
    LabelPath = path[:-len(".txt")] + "_label.txt"
    if os.path.isfile(LabelPath):
        Label = ReadFile(LabelPath).strip().lstrip("\ufeff")
        if Label.isdecimal() and 1 <= int(Label) <= len(Categories):
            return Categories[int(Label) - 1]
    return None


TestFiles = sorted(
    os.path.join(TestFolder, f) for f in os.listdir(TestFolder)
    if f.endswith(".txt") and not f.endswith("_label.txt")
)

if not TestFiles:
    print("No test articles found in", TestFolder)
    exit()

TestTexts = [ReadFile(path) for path in TestFiles]
Predicted = [Classify(text) for text in TestTexts]
Correct = [CorrectClass(path) for path in TestFiles]

print("Number of training documents:", N)
print("Vocabulary size:", V)
print("Number of test articles:", len(TestFiles))

# Classify the chosen test article
Answer = input(f"\nTest article n° (1-{len(TestFiles)}): ").strip()
if not Answer.isdecimal() or not 1 <= int(Answer) <= len(TestFiles):
    print("Invalid choice.")
    exit()
i = int(Answer) - 1

print("\nTest text:")
print(TestTexts[i])
print(f"Classification result: {ClassName(Predicted[i])}, correct classification: {ClassName(Correct[i])}")

# Accuracy on the whole test set
Labeled = [(p, c) for p, c in zip(Predicted, Correct) if c]
if Labeled:
    print(f"Accuracy: {100 * sum(p == c for p, c in Labeled) / len(Labeled):.2f}%")