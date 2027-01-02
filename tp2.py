import os
import re
import nltk
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer
from wordcloud import WordCloud

Folder = os.path.dirname(__file__)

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

SENTENCE_SPLITTER = re.compile(
    r"""[?!\n]+|(?<!\.[A-Za-z])(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bSt)(?<!\bvs)(?:(?<!\w)\.|\.(?!\w))"""
)

Text = "This example provides a few guidelines to help you prepare your regular expressions. Abbreviations such as U.S.T.H.B., u.s.t.h.b., or u.S.T.h.b. should be properly handled. Certain metric names should also be recognized, for example: Precision@10, precision@140.45, Precision-453, or Precision-453.45. In addition, combinations of letters and digits like A2020, 2020A, £347 or 600€ should be taken into account. Parentheses are not considered in this context — for example: (DZ) or (AI). You should also handle numeric combinations such as 2020, 2020.45, 2020-45, or 2020,45, as well as mixed character sequences like State-of-the-art. Finally, remember that combinations of characters are perfectly fine — after all, most of this text is made up of them ;) and don’t forget to check the list of tokens extracted from this text."

# Word cloud
WordCloud(width=800, height=400, background_color="white", collocations=False) \
    .generate(Text).to_file(os.path.join(Folder, "wordcloud.png"))
print("Word cloud saved as wordcloud.png")

# Options
lowercase = input("\nConvert tokens to lowercase? (y/n): ").strip().lower() == "y"
sentence_markers = input("Add <s> and </s> markers? (y/n): ").strip().lower() == "y"

Stemmers = {
    "1": ("Porter", PorterStemmer()),
    "2": ("Lancaster", LancasterStemmer()),
    "3": ("Snowball", SnowballStemmer("english")),
}
Variants = [("Original text", None)]

if input("Apply stemming? (y/n): ").strip().lower() == "y":
    print("\nSelect a stemmer:\n1. Porter\n2. Lancaster\n3. Snowball\n4. All three")
    Choice = input("Your choice: ").strip()
    if Choice == "4":
        Variants = list(Stemmers.values())
    elif Choice in Stemmers:
        Variants = [Stemmers[Choice]]
    else:
        print("Invalid choice. Using the original tokens.")

# Split into sentences and tokenize
SentenceList = []
for Sentence in SENTENCE_SPLITTER.split(Text):
    Tokens = [t.lower() if lowercase else t for t in ExpReg.tokenize(Sentence.strip())]
    if Tokens:
        SentenceList.append(["<s>", *Tokens, "</s>"] if sentence_markers else Tokens)

if input("\nShow the sentences? (y/n): ").strip().lower() == "y":
    for Name, Stemmer in Variants:
        print("\nSentences (" + Name + "):")
        for Tokens in SentenceList:
            if Stemmer:
                Tokens = [t if t in ("<s>", "</s>") else Stemmer.stem(t) for t in Tokens]
            print(" ".join(Tokens))

print("\nNumber of sentences:", len(SentenceList))
