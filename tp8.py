import os
import re
import random
import nltk
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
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
EmbeddingDim = 50       # embedding dimension (d)
BatchSize = 4096
Epochs = 150
LearningRate = 0.1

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
    SentenceTokens = [t.lower() if Lowercase else t for t in ExpReg.tokenize(Sentence)]
    if SentenceTokens:
        Sentences.append(["<s>", *SentenceTokens, "</s>"] if Markers else SentenceTokens)


# Stemming
Choice = input("Apply stemming? (n = no, 1 = Porter, 2 = Lancaster, 3 = Snowball): ").strip().lower()
Stemmers = {"1": PorterStemmer(), "2": LancasterStemmer(), "3": SnowballStemmer("english")}
Stemmer = Stemmers.get(Choice)

if Stemmer is None and Choice != "n":
    print("Invalid choice. No stemming applied.")
if Stemmer:
    Sentences = [[t if t in MarkerTokens else Stemmer.stem(t) for t in S] for S in Sentences]

Tokens = [t for S in Sentences for t in S]
Counts = Counter(Tokens)
Vocabulary = sorted(Counts)
print("\nTotal number of tokens:", len(Tokens))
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


# SKIP-GRAM WITH NEGATIVE SAMPLING (PyTorch, course Seance 4 Bonus)
Id = {word: i for i, word in enumerate(Vocabulary)}
V = len(Vocabulary)

# (1) Choose the computing device automatically
mps_available = torch.backends.mps.is_available() and torch.backends.mps.is_built()
device = torch.device("mps" if mps_available else "cpu")


# (2) SGNS model
class SGNS(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.input_embed = nn.Embedding(vocab_size, embed_dim)    # target words (matrix W)
        self.output_embed = nn.Embedding(vocab_size, embed_dim)   # context words (matrix C)

    def forward(self, center_ids, context_ids):
        u = self.input_embed(center_ids)       # Batch_size x embed_dim
        v = self.output_embed(context_ids)     # Batch_size x embed_dim
        # One logit per pair: dot product (the loss applies the sigmoid)
        logits = torch.sum(u * v, dim=1, keepdim=True)
        return logits


def TrainSGNS():
    """Build the training set, train the model, return the target embeddings (matrix W)."""
    # Training dataset: (center id, context/noise id, label)
    Rows = [(Id[center], Id[word], label) for center, word, label in Examples()]
    dataset = TensorDataset(
        torch.tensor([r[0] for r in Rows], dtype=torch.long),
        torch.tensor([r[1] for r in Rows], dtype=torch.long),
        torch.tensor([r[2] for r in Rows], dtype=torch.float32),
    )
    print("Number of training examples:", len(dataset))

    # (3) Model
    model = SGNS(V, embed_dim=EmbeddingDim).to(device)

    # (4) Loss function (Sigmoid + BCE) and optimizer (SGD + Momentum)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.SGD(model.parameters(), lr=LearningRate, momentum=0.9)

    # (5) Training
    loader = DataLoader(dataset, batch_size=BatchSize, shuffle=True)
    print("\nSGNS training on", device)
    for epoch in range(1, Epochs + 1):
        total_loss = 0
        for center, context, label in loader:
            center = center.to(device)
            context = context.to(device)
            label = label.to(device).unsqueeze(1)

            optimizer.zero_grad()
            logits = model(center, context)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * center.size(0)
        total_loss /= len(loader.dataset)

        if epoch % 5 == 0:
            print(f"Epoch {epoch:3d} | Loss = {total_loss:.4f}")

    return model.input_embed.weight.detach().cpu().numpy().astype("float64")


# COSINE SIMILARITY: cos(v, w) = (v . w) / (|v| |w|)
def Cosine(v, w):
    return v @ w / (np.linalg.norm(v) * np.linalg.norm(w))


def BestSimilarWords(Vectors, Word):
    """Display the 50 words most similar to Word."""
    Similarities = [Cosine(Vectors[Id[Word]], v) for v in Vectors]
    print("\nIndex\tWord\tSimilarity")
    for i in np.argsort(Similarities)[::-1][:50]:
        print(i, Vocabulary[i], Similarities[i], sep="\t")


# MENU (the three buttons)
Vectors = None   # filled by the SGNS button

while True:
    print("\n1. SGNS\n2. Best Similar Words\n3. Similarity\n4. Quit")
    Choice = input("Your choice: ").strip()

    if Choice == "1":
        Vectors = TrainSGNS()

    elif Choice in ("2", "3") and Vectors is None:
        print("Run SGNS first.")

    elif Choice == "2":
        Word = ReadWord("Word: ")
        if Word:
            BestSimilarWords(Vectors, Word)

    elif Choice == "3":
        Word1 = ReadWord("Word: ")
        Word2 = ReadWord("with Word: ") if Word1 else None
        if Word2:
            print("Similarity >", Cosine(Vectors[Id[Word1]], Vectors[Id[Word2]]))

    elif Choice == "4":
        break
    else:
        print("Invalid choice.")
