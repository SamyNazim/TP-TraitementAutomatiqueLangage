import os
import re
import nltk
from collections import Counter

# Dataset directory
Dataset = os.path.join(os.path.dirname(__file__), "bbc")

# Tokenizer: recognizes words, numbers, abbreviations and special expressions.
ExpReg = nltk.RegexpTokenizer(
    r"""(?ix)
    u\.s\.t\.h\.b\.                                        # project-specific acronym
    | precision[@-]\d+(?:\.\d+)?                           # precision@10, precision-0.5
    | state-of-the-art
    | (?:https?://|www\.)[^\s<>"')]+[^\s<>"')\.,;:!?]      # URLs
    | (?:[a-z]\.){2,}                                      # U.K., i.e., e.g., A.D.
    | (?:mr|mrs|ms|dr|prof|inc|ltd)\.(?=\s+[A-Z0-9]|\s*$)  # Mr. Smith, Acme Inc.
    | [£$€]\d+(?:,\d{3})*(?:\.\d+)?(?:bn|m|k|million|billion|trillion)?(?![\w])  # £35bn, $1.3m, £100,000
    | \d+(?:[.,-]\d+)*(?:%|€|bn|m|k|am|pm|st|nd|rd|th)?(?![\w]|['’]\w)  # 2020  2020.45  2020-45  2020,45  6-3  10%  5bn  20th  4€
    | [a-z]+(?:\.[a-z]+)+(?![\w.])                        # dot.com, Plus.net
    | \w+(?:[-@]\w+)*                                      # e-mail, Kilroy-Silk, State-of-the-art (apostrophes split: don't -> don, t)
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


# N-GRAM ANALYSIS

# 1. Choose N-gram size
print("\nChoose N-gram:")
print("1. Unigram\n2. Bigram\n3. Trigram\n4. Quadrigram\n5. Custom N-gram")
choice = input("Your choice: ").strip()

if choice in ("1", "2", "3", "4"):
    n = int(choice)
elif choice == "5":
    Answer = input("Enter N: ").strip()
    if not Answer.isdecimal() or int(Answer) < 1:
        print("Invalid choice.")
        exit()
    n = int(Answer)
else:
    print("Invalid choice.")
    exit()

# 2. Process tokens if valid
if 0 < n <= len(Tokens):
    # Generate N-grams of length n
    ngrams = [tuple(Tokens[i:i + n]) for i in range(len(Tokens) - n + 1)]
    ngram_counts = Counter(ngrams)

    print(f"\nTotal number of {n}-grams: {len(ngrams)}")
    print(f"Number of unique {n}-grams: {len(ngram_counts)}")
    print(f"\nN-gram\t\tFrequency\tProbability")

    # Case 1: Unigram P(w_n) = C(w_n) / N
    if n == 1:
        total_tokens = len(Tokens)
        for gram, freq in ngram_counts.items():
            probability = freq / total_tokens
            print(f"{' '.join(gram)}\t\t{freq}\t\t{round(probability, 6)}")

    # Case 2: N-Gram (N > 1) P(w_n | history) = C(history + w_n) / C(history)
    else:
        history_len = n - 1
        history_counts = Counter(
            tuple(Tokens[i:i + history_len]) 
            for i in range(len(Tokens) - history_len + 1)
        )

        for gram, freq in ngram_counts.items():
            history = gram[:-1]
            probability = freq / history_counts[history]
            print(f"{' '.join(gram)}\t\t{freq}\t\t{round(probability, 6)}")

        # Optional Bigram Summary Statistics
        if n == 2:
            print("\nBigram Statistics:")
            print(f"Total bigrams (including repetitions): {len(ngrams)}")
            print(f"Unique bigrams: {len(ngram_counts)}")
            print(f"Repeated bigram occurrences: {len(ngrams) - len(ngram_counts)}")

else:
    print("Not enough tokens to generate this N-gram.")