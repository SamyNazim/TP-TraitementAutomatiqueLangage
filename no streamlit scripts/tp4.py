import os
import re
import nltk
from collections import Counter

# Dataset directory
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
    | \d+(?:[.,-]\d+)*(?:%|€|bn|m|k|am|pm|st|nd|rd|th)?(?![\w]|['’]\w)  
    | [a-z]+(?:\.[a-z]+)+(?![\w.])                        
    | \w+(?:[-@]\w+)*                                      
    """
)

# Read a file as UTF-8, and fall back to latin-1 if that fails.
def ReadFile(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, encoding="latin-1") as f:
            return f.read()


# Ask for a number between 1 and Maximum, and stop on anything else.
def ChooseNumber(prompt, Maximum):
    Answer = input(prompt).strip()
    if not Answer.isdecimal() or not 1 <= int(Answer) <= Maximum:
        print("Invalid choice.")
        exit()
    return int(Answer)


# Choose the amount of text to process.
print("1. One article")
print("2. One category")
print("3. Entire dataset")

Level = input("Choose a level: ").strip()

if Level not in ("1", "2", "3"):
    print("Invalid choice.")
    exit()

# Automatically find the category folders inside the BBC directory.
Categories = sorted(
    folder for folder in os.listdir(Dataset)
    if os.path.isdir(os.path.join(Dataset, folder))
)

Text = ""

if Level == "1" or Level == "2":
    # Display the available categories.
    print("\nCategories:")
    for i, category in enumerate(Categories, 1):
        print(i, category)

    C = ChooseNumber("Choose a category: ", len(Categories)) - 1
    Category = Categories[C]
    Folder = os.path.join(Dataset, Category)
    Files = sorted(
        file for file in os.listdir(Folder)
        if file.endswith(".txt")
    )

    if Level == "1":
        # Display and select one article from the chosen category.
        for i, file in enumerate(Files, 1):
            print(i, file)

        A = ChooseNumber("Choose an article: ", len(Files)) - 1

        Text = ReadFile(os.path.join(Folder, Files[A]))

    else:
        # Read and combine all articles from the selected category.
        for file in Files:
            Text += ReadFile(os.path.join(Folder, file)) + "\n"

elif Level == "3":
    # Read every article from every category.
    for Category in Categories:
        Folder = os.path.join(Dataset, Category)

        for file in sorted(os.listdir(Folder)):
            if file.endswith(".txt"):
                Text += ReadFile(os.path.join(Folder, file)) + "\n"


# Tokenization options
Lowercase = input("Convert tokens to lowercase? (y/n): ").strip().lower() == "y"
Markers = input("Add <s> and </s>? (y/n): ").strip().lower() == "y"

# Split sentences at ?, ., ! and newline characters.
# A period inside a number or an acronym does not end a sentence.
SENTENCE_SPLITTER = re.compile(
    r"""[?!\n]+|(?<!\.[A-Za-z])(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bSt)(?<!\bvs)(?:(?<!\w)\.|\.(?!\w))"""
)
Sentences = SENTENCE_SPLITTER.split(Text)
Tokens = []

for Sentence in Sentences:
    # Extract tokens from the current sentence.
    SentenceTokens = ExpReg.tokenize(Sentence)

    # Convert tokens to lowercase if requested.
    if Lowercase:
        SentenceTokens = [token.lower() for token in SentenceTokens]

    # Add sentence boundary markers when the sentence contains tokens.
    if SentenceTokens:
        if Markers:
            Tokens.append("<s>")

        Tokens.extend(SentenceTokens)

        if Markers:
            Tokens.append("</s>")


# Display tokenization results.
print("\nTokens:")
print(Tokens)

print("\nTotal number of tokens:", len(Tokens))

# Display vocabulary.
Vocabulary = set(Tokens)

print("\nVocabulary:")
print(sorted(Vocabulary))

print("\nNumber of unique tokens:", len(Vocabulary))


# N-GRAM MODELS

from itertools import permutations
from math import prod

word_counts = Counter(Tokens)
bigram_counts = Counter(zip(Tokens, Tokens[1:]))
trigram_counts = Counter(zip(Tokens, Tokens[1:], Tokens[2:]))


# Read the user's input and tokenize it the same way as the text.
def ReadWords(prompt):
    Words = ExpReg.tokenize(input(prompt))
    if Lowercase:
        Words = [word.lower() for word in Words]
    return Words


# P(w_n | w_n-1) = C(w_n-1 w_n) / C(w_n-1)
def Bigram(previous, word):
    if word_counts[previous] == 0:
        return 0
    return bigram_counts[(previous, word)] / word_counts[previous]


# P(w_n | w_n-2 w_n-1) = C(w_n-2 w_n-1 w_n) / C(w_n-2 w_n-1)
def Trigram(first, second, word):
    if bigram_counts[(first, second)] == 0:
        return 0
    return trigram_counts[(first, second, word)] / bigram_counts[(first, second)]


# Return the 5 highest non-zero probabilities.
def Top5(probabilities):
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    return [(text, p) for text, p in ranked if p > 0][:5]


# NEXT WORD ESTIMATION

print("\nNext Word Estimation")
Words = ReadWords("Enter a word or a sequence of words: ")

if not Words:
    print("Please enter at least one word.")
    exit()

# With at least two words, ask for the interpolation weight.
if len(Words) >= 2:
    try:
        Lambda1 = float(input("Enter lambda1 between 0 and 1 (lambda2 = 1 - lambda1): ").replace(",", "."))
    except ValueError:
        Lambda1 = -1

    if not 0 <= Lambda1 <= 1:
        print("Invalid choice.")
        exit()

probabilities = {}

# Candidates are the words that follow the last word (markers are not words).
for previous, word in bigram_counts:
    if previous != Words[-1] or word in ("<s>", "</s>"):
        continue

    # One word: Bigram model.
    probability = Bigram(previous, word)

    # Two words or more: lambda1 * Bigram + lambda2 * Trigram
    if len(Words) >= 2:
        probability = Lambda1 * probability + (1 - Lambda1) * Trigram(Words[-2], previous, word)

    probabilities[word] = probability

best = Top5(probabilities)

if best:
    print("\nTop candidates:")
    print("Probability\tNext word")
    for word, probability in best:
        print(f"{probability:.6g}\t\t{word}")

    print(f"\nBest next word: {best[0][0]} (probability: {best[0][1]:.6g})")
else:
    print("No next word found for this input.")


# ENTIRE SEQUENCE ESTIMATION

print("\nEntire Sequence Estimation")
Words = ReadWords("Enter the words of the sequence: ")

# The number of orderings grows very fast, so the input is limited to 8 words.
if not 2 <= len(Words) <= 8:
    print("Please enter between 2 and 8 words.")
    exit()

sequences = {}

# Bigram probability of every ordering (identical orderings are stored once).
for order in permutations(Words):
    sequences[" ".join(order)] = prod(Bigram(a, b) for a, b in zip(order, order[1:]))

print(f"\nNumber of combinations: {len(sequences)}")

best = Top5(sequences)

if best:
    print("\nTop combinations:")
    print("Probability\tSequence")
    for sequence, probability in best:
        print(f"{probability:.6g}\t\t{sequence}")

    print(f"\nMost likely sequence: {best[0][0]} (probability: {best[0][1]:.6g})")
else:
    print("All combinations have a probability of 0.")