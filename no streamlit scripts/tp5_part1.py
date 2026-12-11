
import os
import math
import nltk
from nltk.corpus import stopwords
from collections import Counter

# Dataset directory
Dataset = os.path.join(os.path.dirname(__file__), "bbc")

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
    | \d+(?:[.,-]\d+)*(?:%|€|bn|m|k|am|pm|st|nd|rd|th)?(?![\w]|['’]\w)
    | [a-z]+(?:\.[a-z]+)+(?![\w.])
    | \w+(?:[-@]\w+)*
    """
)

# Read a file
def ReadFile(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, encoding="latin-1") as f:
            return f.read()


# Load categories
Categories = sorted(os.listdir(Dataset))

# Stop words
nltk.download("stopwords", quiet=True)
StopWords = set(stopwords.words("english"))

# Training data
DocumentCounts = Counter()
WordCounts = {}

for Category in Categories:
    Folder = os.path.join(Dataset, Category)
    WordCounts[Category] = Counter()

    for file in os.listdir(Folder):
        if file.endswith(".txt"):
            Text = ReadFile(os.path.join(Folder, file)).lower()
            Words = ExpReg.tokenize(Text)

            Words = [word for word in Words if word not in StopWords]

            WordCounts[Category].update(Words)
            DocumentCounts[Category] += 1


# Vocabulary and document totals
Vocabulary = set()

for Category in Categories:
    Vocabulary.update(WordCounts[Category])

V = len(Vocabulary)
N = sum(DocumentCounts.values())


# Calculate prior probabilities
Priors = {
    c: DocumentCounts[c] / N
    for c in Categories
}

# Total words per category
TotalWords = {
    c: sum(WordCounts[c].values())
    for c in Categories
}


# Calculate word likelihood with Laplace smoothing
def Likelihood(word, c):
    return (WordCounts[c][word] + 1) / (TotalWords[c] + V)


# Classify a text
def Classify(Text):
    Words = ExpReg.tokenize(Text.lower())
    Words = [word for word in Words if word not in StopWords]

    Scores = {}

    for c in Categories:
        Score = math.log(Priors[c])

        for word in Words:
            Score += math.log(Likelihood(word, c))

        Scores[c] = Score

    return max(Scores, key=Scores.get)


# Display training information
print("Number of documents:", N)
print("Vocabulary size:", V)

for c in Categories:
    print(c, "Documents:", DocumentCounts[c],
          "Words:", TotalWords[c],
          "Prior:", round(Priors[c], 4))


# Test classification
Text = input("\nEnter a text to classify: ")

print("Predicted category:", Classify(Text))
