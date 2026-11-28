
import os
import re
import nltk
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer

# Dataset directory and initial example text
Dataset = os.path.join(os.path.dirname(__file__), "bbc")

# Tokenizer: recognizes words, numbers, abbreviations and special expressions.
ExpReg = nltk.RegexpTokenizer(
    r"""(?ix)
    u\.s\.t\.h\.b\.                         # U.S.T.H.B.
    | precision[@-]\d+(?:\.\d+)?            # Precision@10, Precision-453.45
    | state-of-the-art                      # Fixed expression
    | £\d+(?:\.\d+)?                        # £347
    | \d+(?:\.\d+)?€                        # 600€
    | \w+(?:['’]\w+)?(?:[-@]\w+(?:['’]\w+)?)*  # Words and compounds
    | [^\w\s,]                              # Punctuation except commas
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
# Lowercase conversion and sentence markers can be enabled independently.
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

    # Convert each token to lowercase if requested.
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

# A set contains each distinct token only once.
Vocabulary = set(Tokens)

print("\nVocabulary:")
print(sorted(Vocabulary))

print("\nNumber of unique tokens:", len(Vocabulary))


# Stemming: reduce words to their stems using NLTK.
Choice = input(
    "\nApply stemming? (n = no, 1 = Porter, "
    "2 = Lancaster, 3 = Snowball, 4 = all): "
).strip().lower()

# Associate each choice with its stemming algorithm.
Stemmers = {
    "1": ("Porter", PorterStemmer()),
    "2": ("Lancaster", LancasterStemmer()),
    "3": ("Snowball", SnowballStemmer("english"))
}

if Choice == "4":
    Selected = list(Stemmers.values())
elif Choice in Stemmers:
    Selected = [Stemmers[Choice]]
else:
    Selected = []
    if Choice != "n":
        print("Invalid choice. No stemming applied.")

for Name, Stemmer in Selected:
    # Keep sentence markers unchanged and stem the other tokens.
    StemmedTokens = [
        token if token in ("<s>", "</s>") else Stemmer.stem(token)
        for token in Tokens
    ]

    # Display the results for the selected stemming algorithm.
    print("\n", Name, "Stemmer")
    print("Tokens before stemming:", Tokens)
    print("Tokens after stemming:", StemmedTokens)
    print("Total tokens before stemming:", len(Tokens))
    print("Total tokens after stemming:", len(StemmedTokens))
    print("Vocabulary after stemming:", sorted(set(StemmedTokens)))
    print("Number of unique tokens after stemming:", len(set(StemmedTokens)))
