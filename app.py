import re
from itertools import islice
from contextlib import redirect_stdout
from itertools import accumulate
from bisect import bisect
import random
import io
from collections import Counter
from functools import lru_cache
from pathlib import Path

import nltk
import numpy as np

import matplotlib
from itertools import permutations
from math import log, prod

matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer
from nltk.corpus import stopwords
from wordcloud import WordCloud


st.set_page_config(page_title="TP - Natural Language Processing (NLP)", layout="wide")

DATASET_DIR = Path(__file__).resolve().parent / "bbc"
TEST_DIR = Path(r"C:\Users\Samy\Desktop\TP-TAL\BBC_classification_testing\Classification")

EXAMPLE_TEXT = """This example provides a few guidelines to help you prepare your regular expressions. Abbreviations such as U.S.T.H.B., u.s.t.h.b., or u.S.T.h.b. should be properly handled. Certain metric names should also be recognized, for example: Precision@10, precision@140.45, Precision-453, or Precision-453.45. In addition, combinations of letters and digits like A2020, 2020A, £347 or 600€ should be taken into account. Parentheses are not considered in this context — for example: (DZ) or (AI). You should also handle numeric combinations such as 2020, 2020.45, 2020-45, or 2020,45, as well as mixed character sequences like State-of-the-art. Finally, remember that combinations of characters are perfectly fine — after all, most of this text is made up of them ;) and don't forget to check the list of tokens extracted from this text."""

ExpReg = nltk.RegexpTokenizer(
    r"""(?ix)
    u\.s\.t\.h\.b\.                                        # project-specific acronym
    | precision[@-]\d+(?:\.\d+)?                           # precision@10, precision-0.5
    | state-of-the-art
    | (?:https?://|www\.)[^\s<>"')]+[^\s<>"')\.,;:!?]      # URLs
    | (?:[a-z]\.){2,}                                      # U.K., i.e., e.g., A.D.
    | (?:mr|mrs|ms|dr|prof|inc|ltd)\.(?=\s+[A-Z0-9]|\s*$)  # Mr. Smith, Acme Inc.
    | [£$€]\d+(?:,\d{3})*(?:\.\d+)?(?:bn|m|k|million|billion|trillion)?(?![\w])  # £35bn, $1.3m, £100,000
    | \d+(?:[.,-]\d+)+[a-z]+(?![\w])
    | \d+(?:[.,-]\d+)*(?:%|€|bn|m|k|am|pm|st|nd|rd|th)?(?![\w]|['’]\w)  # 2020  2020.45  2020-45  2020,45  6-3  10%  5bn  20th  4€
    | [a-z]+(?:\.[a-z]+)+(?![\w.])                        # dot.com, Plus.net
    | \w+(?:[-@/]\w+)*                                      # e-mail, Kilroy-Silk, State-of-the-art (apostrophes split: don't -> don, t)
    """
)
TOKENIZER = ExpReg

SENTENCE_SPLITTER = re.compile(
    r"""[?!\n]+|(?<!\.[A-Za-z])(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bSt)(?<!\bvs)(?:(?<!\w)\.|\.(?!\w))"""
)

STEMMERS = {
    "Porter": PorterStemmer(),
    "Lancaster": LancasterStemmer(),
    "Snowball": SnowballStemmer("english"),
}

_stem_cache = {}


def decode_text(raw):
    """Decode bytes as UTF-8, and fall back to latin-1 (the original BBC files are Windows-1252 / latin-1)."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


@st.cache_data
def load_dataset(dataset_path):
    """Read the BBC text files, grouped by category."""
    dataset = {}
    root = Path(dataset_path)

    if not root.is_dir():
        return dataset

    for category_dir in sorted(root.iterdir()):
        if not category_dir.is_dir():
            continue

        articles = {}
        for file_path in sorted(category_dir.glob("*.txt")):
            try:
                articles[file_path.name] = decode_text(file_path.read_bytes())
            except OSError:
                continue

        if articles:
            dataset[category_dir.name] = articles

    return dataset


MAX_DISPLAY_CHARS = 100_000  # Streamlit limits widget state size; full data is still used for all counts.


def preview(value, limit=MAX_DISPLAY_CHARS):
    """Truncate very long strings for display only."""
    value = str(value)
    if len(value) <= limit:
        return value
    return value[:limit] + f"\n... [display truncated: {len(value) - limit:,} more characters]"


def split_sentences(text, lowercase=True, sentence_markers=True):
    """Split on sentence boundaries and tokenize each sentence.

    Returns a list of sentences, each one being a list of tokens
    (optionally wrapped with <s> and </s>)."""
    sentences = []

    for sentence in SENTENCE_SPLITTER.split(text):
        sentence_tokens = TOKENIZER.tokenize(sentence.strip())

        if lowercase:
            sentence_tokens = [token.lower() for token in sentence_tokens]

        if sentence_tokens:
            if sentence_markers:
                sentence_tokens = ["<s>"] + sentence_tokens + ["</s>"]
            sentences.append(sentence_tokens)

    return sentences


def tokenize_text(text, lowercase=True, sentence_markers=True):
    """Tokenize the text sentence by sentence and return a flat list of tokens."""
    return [
        token
        for sentence in split_sentences(text, lowercase, sentence_markers)
        for token in sentence
    ]


def stem_tokens(tokens, stemmer):
    """Keep sentence markers unchanged and stem all other tokens."""
    stemmed = []
    for token in tokens:
        if token in ("<s>", "</s>"):
            stemmed.append(token)
            continue
        key = (type(stemmer).__name__, token)
        if key not in _stem_cache:
            _stem_cache[key] = stemmer.stem(token)
        stemmed.append(_stem_cache[key])
    return stemmed


def selected_stemmers(algorithm):
    if algorithm == "All three":
        return list(STEMMERS.items())
    return [(algorithm, STEMMERS[algorithm])]


# ---------------------------------------------------------------------------
# N-gram language model 
# ---------------------------------------------------------------------------
NGRAM_NAMES = {1: "Unigram", 2: "Bigram", 3: "Trigram", 4: "Quadrigram"}
NGRAM_MODELS = ["Unigram", "Bigram", "Trigram", "Quadrigram"]


def ngram_label(n):
    return NGRAM_NAMES[n]


def count_ngrams(tokens, n):
    """Count every n-gram of the token list: tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)."""
    return Counter(zip(*(tokens[i:] for i in range(n))))


def build_ngram_model(tokens, n):
    """
    Unigram : P(w_n)              = C(w_n) / N
    N-gram  : P(w_n | history)    = C(history + w_n) / C(history)   (bigram: C(w_{n-1} w_n) / C(w_{n-1}))
    """
    if not 0 < n <= len(tokens):
        return None

    ngrams_total = len(tokens) - n + 1
    ngram_counts = count_ngrams(tokens, n)

    if n == 1:
        history_counts = None
        total_tokens = len(tokens)  # N
    else:
        history_counts = count_ngrams(tokens, n - 1)

    rows = []
    # most_common() sorts by decreasing frequency (ties keep their order of first appearance).
    for gram, freq in ngram_counts.most_common():
        if n == 1:
            probability = freq / total_tokens
        else:
            probability = freq / history_counts[gram[:-1]]
        rows.append((" ".join(gram), freq, probability))

    return {
        "total": ngrams_total,
        "unique": len(ngram_counts),
        "rows": rows,
        "repeated": ngrams_total - len(ngram_counts),
    }


def generate_wordcloud(tokens):
    """Build a word cloud image (numpy array) from a list of tokens."""
    words = [token for token in tokens if token not in ("<s>", "</s>")]
    if not words:
        return None
    wordcloud = WordCloud(
        width=800, height=400, background_color="white", collocations=False
    ).generate(" ".join(words))
    return wordcloud.to_array()


def show_token_statistics(tokens):
    vocabulary = set(tokens)
    st.markdown("#### Token statistics")
    st.write("**Total number of tokens:**", len(tokens))
    st.write("**Vocabulary:**")
    st.code(preview(sorted(vocabulary)), language="text")
    st.write("**Number of unique tokens:**", len(vocabulary))


st.title("TP - Natural Language Processing (NLP)")
st.subheader("BBC News")

dataset = load_dataset(str(DATASET_DIR))

if not dataset:
    st.error(
        f"BBC dataset not found. Place the `bbc` folder next to this script:\n\n"
        f"`{DATASET_DIR}`"
    )
    st.stop()

categories = list(dataset.keys())
total_articles = sum(len(articles) for articles in dataset.values())

st.markdown(
    f"Contains **{total_articles} articles**, divided into "
    f"**{len(categories)} categories**: "
    + ", ".join(category.title() for category in categories)
    + " - published during 2004-2005."
)

# Sidebar controls
with st.sidebar:
    st.selectbox("Select Category", categories, key="category")
    category = st.session_state.category
    article_names = list(dataset[category].keys())

    st.number_input(
        "Number of article",
        min_value=1,
        max_value=max(1, len(article_names)),
        value=min(3, max(1, len(article_names))),
        step=1,
        key="article_number",
    )

    st.markdown("**Data**")
    level = st.radio(
        "Data level",
        ["One article", "One category", "Entire dataset"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**Tokenization options**")
    lowercase = st.checkbox("Convert tokens to lowercase", value=True)
    sentence_markers = st.checkbox("Add <s> and </s> sentence markers", value=True)

    st.divider()
    st.markdown("**Normalization options**")
    algorithm = st.selectbox(
        "Stemming algorithm",
        ["Porter", "Lancaster", "Snowball", "All three"],
    )
    use_normalized = st.checkbox(
        "Use Normalized Text (also applies to Naive Bayes)",
        value=False,
        help=(
            "Apply the selected stemmer to: the word cloud, sentence segmentation, the N-gram models (Part 3), "
            "text generation (Part 4), the Naive Bayes classifier (Part 5: training and testing) "
            "and the SGNS word embedding (Part 6, first stemmer only)."
        ),
    )

# Get the text at the selected level.
if level == "One article":
    selected_name = article_names[st.session_state.article_number - 1]
    selected_text = dataset[category][selected_name]
    text_description = f"{category.title()} — {selected_name}"
elif level == "One category":
    selected_name = None
    selected_text = "\n".join(dataset[category].values())
    text_description = f"Category: {category.title()} ({len(article_names)} articles)"
else:
    selected_name = None
    selected_text = "\n".join(
        article_text
        for category_articles in dataset.values()
        for article_text in category_articles.values()
    )
    text_description = f"Entire dataset ({total_articles} articles)"

# Text used by the Part 2 buttons (the example text or the selected data level).
use_example = st.session_state.get("tokenization_example", False)
source_text = EXAMPLE_TEXT if use_example else selected_text
source_description = "Tokenization example" if use_example else text_description

# Original text, or one normalized version per selected stemmer.
if use_normalized:
    variants = selected_stemmers(algorithm)
else:
    variants = [("Original text", None)]

for key in ("token_results", "stem_results", "wordcloud_results", "sentence_results", "ngram_results"):
    if key not in st.session_state:
        st.session_state[key] = None

# Part 1: display the selected text.
if st.button("Display Text"):
    st.session_state.display_text = True

with st.expander("Part 1 — Text Display", expanded=True):
    if st.session_state.get("display_text", False):
        st.caption(text_description)
        st.text_area("Content", value=preview(selected_text), height=300, disabled=True)
    else:
        st.info("Click Display Text to show the selected article or dataset.")

st.divider()

# Part 2: tokenization, stemming, word cloud and sentence segmentation controls.
tokenize_col, normalize_col, cloud_col, sentence_col = st.columns(4)

with tokenize_col:
    if st.button("Apply Tokenization", use_container_width=False):
        tokens = tokenize_text(
            source_text,
            lowercase=lowercase,
            sentence_markers=sentence_markers,
        )
        st.session_state.token_results = {
            "text": source_text,
            "tokens": tokens,
            "description": source_description,
        }
        st.session_state.stem_results = None

with normalize_col:
    if st.button("Apply Normalization", use_container_width=False):
        tokens = tokenize_text(
            source_text,
            lowercase=lowercase,
            sentence_markers=sentence_markers,
        )
        st.session_state.token_results = {
            "text": source_text,
            "tokens": tokens,
            "description": source_description,
        }
        st.session_state.stem_results = [
            (name, stemmer, stem_tokens(tokens, stemmer))
            for name, stemmer in selected_stemmers(algorithm)
        ]

with cloud_col:
    if st.button("Word Cloud", use_container_width=False):
        with st.spinner("Generating word cloud..."):
            tokens = tokenize_text(
                source_text,
                lowercase=lowercase,
                sentence_markers=sentence_markers,
            )
            st.session_state.wordcloud_results = {
                "description": source_description,
                "normalized": use_normalized,
                "clouds": [
                    (
                        name,
                        generate_wordcloud(
                            stem_tokens(tokens, stemmer) if stemmer else tokens
                        ),
                    )
                    for name, stemmer in variants
                ],
            }

with sentence_col:
    if st.button("Sentence Segmentation", use_container_width=False):
        with st.spinner("Segmenting sentences..."):
            sentences = split_sentences(
                source_text,
                lowercase=lowercase,
                sentence_markers=sentence_markers,
            )
            st.session_state.sentence_results = {
                "text": source_text,
                "description": source_description,
                "count": len(sentences),
                "variants": [
                    (
                        name,
                        [
                            " ".join(
                                stem_tokens(sentence, stemmer) if stemmer else sentence
                            )
                            for sentence in sentences
                        ],
                    )
                    for name, stemmer in variants
                ],
            }

with st.container():
    st.checkbox("Tokenization example", value=False, key="tokenization_example")

with st.expander("Part 2 — Text Preprocessing", expanded=True):
    if (
        st.session_state.token_results is None
        and st.session_state.wordcloud_results is None
        and st.session_state.sentence_results is None
    ):
        st.info(
            "Choose your options, then click Apply Tokenization, Apply Normalization, "
            "Word Cloud or Sentence Segmentation."
        )

    if st.session_state.token_results is not None:
        result = st.session_state.token_results
        text_col, token_col = st.columns(2)

        with text_col:
            st.text_area("Text", value=preview(result["text"]), height=320, disabled=True)

        with token_col:
            st.text_area(
                "Tokens",
                value=preview(result["tokens"]),
                height=320,
                disabled=True,
            )

        show_token_statistics(result["tokens"])

        if st.session_state.stem_results:
            for name, stemmer, stemmed_tokens in st.session_state.stem_results:
                st.markdown(f"### {name} Stemmer")
                before_col, after_col = st.columns(2)

                with before_col:
                    st.text_area(
                        "Tokens before stemming",
                        value=preview(result["tokens"]),
                        height=220,
                        disabled=True,
                        key=f"{name}_before",
                    )
                    st.write("**Total before stemming:**", len(result["tokens"]))

                with after_col:
                    st.text_area(
                        "Tokens after stemming",
                        value=preview(stemmed_tokens),
                        height=220,
                        disabled=True,
                        key=f"{name}_after",
                    )
                    st.write("**Total after stemming:**", len(stemmed_tokens))
                    st.write("**Vocabulary after stemming:**")
                    st.code(preview(sorted(set(stemmed_tokens))), language="text")
                    st.write(
                        "**Number of unique tokens after stemming:**",
                        len(set(stemmed_tokens)),
                    )

    # Text visualization: word cloud.
    if st.session_state.wordcloud_results is not None:
        cloud_result = st.session_state.wordcloud_results
        st.markdown("### Word Cloud")
        st.caption(cloud_result["description"])

        for name, image in cloud_result["clouds"]:
            if cloud_result["normalized"]:
                st.markdown(f"#### {name} Stemmer")
            if image is None:
                st.warning("No words available to build a word cloud.")
                continue
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(image, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)

    # Sentence segmentation.
    if st.session_state.sentence_results is not None:
        sentence_result = st.session_state.sentence_results
        st.markdown("### Sentence Segmentation")
        st.caption(sentence_result["description"])

        text_col, sentences_col = st.columns(2)

        with text_col:
            st.text_area(
                "Text",
                value=preview(sentence_result["text"]),
                height=320,
                disabled=True,
                key="sentences_source_text",
            )

        with sentences_col:
            for name, lines in sentence_result["variants"]:
                label = "Sentences" if len(sentence_result["variants"]) == 1 else f"Sentences — {name}"
                st.text_area(
                    label,
                    value=preview("\n".join(lines)),
                    height=320,
                    disabled=True,
                    key=f"sentences_{name}",
                )

        st.write("**Number of sentences:**", sentence_result["count"])

st.divider()

# Part 3: N-gram language model.
with st.expander("Part 3 — N-gram Language Model", expanded=True):
    model_col, generate_col, _ = st.columns([1, 1, 3], vertical_alignment="bottom")

    with model_col:
        ngram_model = st.selectbox("Select N-gram Model", NGRAM_MODELS, key="ngram_model")

    with generate_col:
        generate_ngrams = st.button("Generate ...", use_container_width=True)

    if generate_ngrams:
        with st.spinner("Generating N-grams..."):
            ngram_tokens = tokenize_text(
                source_text,
                lowercase=lowercase,
                sentence_markers=sentence_markers,
            )
            st.session_state.ngram_results = {
                "n": NGRAM_MODELS.index(ngram_model) + 1,
                "description": source_description,
                "normalized": use_normalized,
                "variants": [
                    (
                        name,
                        build_ngram_model(
                            stem_tokens(ngram_tokens, stemmer) if stemmer else ngram_tokens,
                            NGRAM_MODELS.index(ngram_model) + 1,
                        ),
                    )
                    for name, stemmer in variants
                ],
            }

    if st.session_state.ngram_results is None:
        st.info("Choose an N-gram model, then click Generate ...")
    else:
        ngram_result = st.session_state.ngram_results
        n = ngram_result["n"]
        label = ngram_label(n)
        st.caption(ngram_result["description"])

        for name, model in ngram_result["variants"]:
            if ngram_result["normalized"]:
                st.markdown(f"#### {name} Stemmer")

            if model is None:
                st.warning("Not enough tokens to generate this N-gram.")
                continue

            table = pd.DataFrame(
                model["rows"],
                columns=[label, "Frequency", "Probability P(Wn|W...)" if n > 1 else "Probability P(Wn)"],
            )
            # lazy=False: above 150,000 rows Streamlit loads the table lazily, which removes the table's
            # own search (magnifier) from the toolbar. Eager loading keeps it for every N-gram model.
            st.dataframe(
                table,
                hide_index=True,
                use_container_width=True,
                height=320,
                lazy=False,
                column_config={table.columns[2]: st.column_config.NumberColumn(format="%.4f")},
            )
            st.markdown(
                f"**{model['total']}** {label}s with **{model['unique']}** unique {label}s"
            )

# ---------------------------------------------------------------------------
# N-gram text generation
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Building the language model...", max_entries=5)
def language_model(text, lowercase, sentence_markers, variant_name):
    """Unigram, bigram and trigram counts, computed once per text and options."""
    tokens = tokenize_text(text, lowercase, sentence_markers)
    if variant_name in STEMMERS:
        tokens = stem_tokens(tokens, STEMMERS[variant_name])
    return [count_ngrams(tokens, n) for n in (1, 2, 3)]


def bigram_probability(counts, previous, word):
    """P(w_n | w_n-1) = C(w_n-1 w_n) / C(w_n-1)"""
    unigrams, bigrams, _ = counts
    if unigrams[(previous,)] == 0:
        return 0
    return bigrams[(previous, word)] / unigrams[(previous,)]


def next_words(counts, words, lambda1):
    """Return the 5 most probable next words (</s> can be a next word, <s> cannot)."""
    _, bigrams, trigrams = counts
    probabilities = {}

    for previous, word in bigrams:
        if previous != words[-1] or word == "<s>":
            continue

        # One word: Bigram model.
        probability = bigram_probability(counts, previous, word)

        # Two words or more: lambda1 * Bigram + (1 - lambda1) * Trigram
        if len(words) >= 2:
            history = bigrams[(words[-2], previous)]
            trigram = trigrams[(words[-2], previous, word)] / history if history else 0
            probability = lambda1 * probability + (1 - lambda1) * trigram

        if probability > 0:
            probabilities[word] = probability

    return sorted(probabilities, key=probabilities.get, reverse=True)[:5]


def sequence_scores(counts, words):
    """Bigram probability of every ordering of the words (identical orderings are stored once)."""
    return {
        " ".join(order): prod(bigram_probability(counts, a, b) for a, b in zip(order, order[1:]))
        for order in permutations(words)
    }


def escape_markdown(text):
    """Display tokens such as </s> or $5 as plain text."""
    return re.sub(r"([\\`*_\[\]<>$~])", r"\\\1", text)


st.divider()

# Part 4: next word and entire sequence estimation.
with st.expander("Part 4 — N-gram Text Generation", expanded=True):
    input_col, lambda_col = st.columns([4, 1])

    with input_col:
        typed = st.text_input("Type something").strip()

    with lambda_col:
        # number_input instead of a slider: any value between 0 and 1 can be typed (0.37, 0.123...).
        # The step only sets what the +/- buttons add; format="%g" keeps every typed digit visible.
        lambda1 = st.number_input(
            r"Bigram $(\lambda_1)$",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.01,
            format="%g",
            help="Used from two words. The Trigram weight is 1 − λ1.",
        )

    input_words = TOKENIZER.tokenize(typed)
    if lowercase:
        input_words = [word.lower() for word in input_words]

    if input_words:
        for name, stemmer in variants:
            if use_normalized:
                st.markdown(f"#### {name} Stemmer")

            counts = language_model(source_text, lowercase, sentence_markers, name)
            words = stem_tokens(input_words, stemmer) if stemmer else input_words

            # Next word estimation.
            candidates = next_words(counts, words, lambda1)

            if not candidates:
                st.warning("No next word found for this input.")

            for candidate in candidates:
                st.markdown(f"**{escape_markdown(typed)}** {escape_markdown(candidate)}")

            # Entire sequence estimation (limited to 8 words).
            if 2 <= len(words) <= 8:
                scores = sequence_scores(counts, words)
                st.markdown(f"**Number of combinations:** {len(scores)}")
                top = sorted(
                    ((sequence, p) for sequence, p in scores.items() if p > 0),
                    key=lambda item: item[1],
                    reverse=True,
                )[:5]

                if top:
                    st.dataframe(
                        pd.DataFrame(top, columns=["Sequence", "Probability"]),
                        hide_index=True,
                        use_container_width=True,
                        column_config={"Probability": st.column_config.NumberColumn(format="%.6g")},
                    )
                    st.success(escape_markdown(top[0][0]))
                else:
                    st.warning("All combinations have a probability of 0.")
            elif len(words) > 8:
                st.info("Sequence estimation is limited to 8 words.")

# ---------------------------------------------------------------------------
# Naive Bayes text classification
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def get_stop_words():
    nltk.download("stopwords", quiet=True)
    return set(stopwords.words("english"))


def clean_words(text, stemmer_name=None):
    """Lowercase tokens without stop words (no <s> or </s> are added).

    With a stemmer name (Porter, Lancaster, Snowball) the remaining words are stemmed."""
    stop_words = get_stop_words()
    words = [word for word in TOKENIZER.tokenize(text.lower()) if word not in stop_words]
    if stemmer_name:
        words = stem_tokens(words, STEMMERS[stemmer_name])
    return words


@st.cache_data(show_spinner="Training the Naive Bayes classifier...")
def train_naive_bayes(dataset_path, stemmer_name=None):
    """P(c) = Nc / N  and  P(w|c) = (count(w, c) + 1) / (words in c + V)

    Also returns, for each class, the probability of a word never seen in training: 1 / (words in c + V)."""
    data = load_dataset(dataset_path)
    total_documents = sum(len(articles) for articles in data.values())

    priors = {c: len(articles) / total_documents for c, articles in data.items()}
    word_counts = {
        c: Counter(word for text in articles.values() for word in clean_words(text, stemmer_name))
        for c, articles in data.items()
    }
    vocabulary = set().union(*word_counts.values())

    likelihoods = {}
    unseen = {}
    for c, counts in word_counts.items():
        total_words = sum(counts.values())
        likelihoods[c] = {w: (counts[w] + 1) / (total_words + len(vocabulary)) for w in vocabulary}
        unseen[c] = 1 / (total_words + len(vocabulary))

    return priors, likelihoods, unseen


def classify(text, priors, likelihoods, unseen, stemmer_name=None):
    """c = argmax [ log P(c) + sum of log P(w_i | c) ]  (a product of many small probabilities would give 0)."""
    words = clean_words(text, stemmer_name)
    scores = {}
    for c in priors:
        scores[c] = log(priors[c])
        for word in words:
            scores[c] += log(likelihoods[c].get(word, unseen[c]))
    return max(scores, key=scores.get)


@st.cache_data(show_spinner=False)
def load_test_articles(test_path, class_names):
    """Test articles sorted by number: (text, correct class).

    The correct class is the number (1-5) stored in the matching label file: 001.txt -> 001_label.txt"""
    root = Path(test_path)
    if not root.is_dir():
        return []

    def correct_class(path):
        label_path = path.with_name(path.stem + "_label.txt")
        if label_path.is_file():
            label = decode_text(label_path.read_bytes()).strip().lstrip("\ufeff")
            if label.isdecimal() and 1 <= int(label) <= len(class_names):
                return class_names[int(label) - 1]
        return None

    articles = sorted(p for p in root.glob("*.txt") if not p.stem.endswith("_label"))
    return [(decode_text(path.read_bytes()), correct_class(path)) for path in articles]


st.divider()

# Part 5: Naive Bayes classifier.
with st.expander("Part 5 — Naive Bayes classifier", expanded=True):
    all_articles = [(c, name) for c in categories for name in dataset[c]]
    class_names = ["1st Class", "2nd Class", "3rd Class", "4th Class", "5th Class"][:len(categories)]
    test_articles = load_test_articles(str(TEST_DIR), tuple(categories))

    # The sidebar normalization applies here too (training and testing).
    normalization_label = ", ".join(f"{name} Stemmer" for name, _ in variants) if use_normalized else "No"
    st.markdown(f"**Normalization:** {normalization_label}")

    visual_col, train_col, number_col, test_col = st.columns(4, vertical_alignment="bottom")

    with visual_col:
        visualize = st.button("Visualization", use_container_width=True)
    with train_col:
        train = st.button("Training", use_container_width=True)
    with number_col:
        test_number = st.number_input("Test article n°:", 1, max(1, len(test_articles)), 1)
    with test_col:
        test = st.button("Testing", use_container_width=True)

    # Article numbers along with their labels.
    if visualize:
        rows = [
            (f"{i:04d}/{Path(name).stem}", categories.index(c) + 1, c.title())
            for i, (c, name) in enumerate(all_articles, 1)
        ]
        st.dataframe(
            pd.DataFrame(rows, columns=["Nº Article", "Nº label", "Label"]),
            hide_index=True,
            use_container_width=True,
        )

    # Estimating P(c) and P(w|c).
    if train:
        # The class probabilities do not depend on the normalization: shown once.
        priors, _, _ = train_naive_bayes(str(DATASET_DIR))

        st.markdown("#### Estimating the class probabilities P(c)")
        prior_table = pd.DataFrame([[priors[c] for c in categories]], columns=class_names)
        st.dataframe(prior_table.round(4), hide_index=True, use_container_width=True)

        st.markdown("#### Estimating the conditional probabilities P(w|c)")
        # One table per variant: the original words, or the selected stemmer(s) (sidebar: Use Normalized Text).
        for name, stemmer in variants:
            if use_normalized:
                st.markdown(f"##### {name} Stemmer")
            _, likelihoods, _ = train_naive_bayes(str(DATASET_DIR), name if stemmer else None)
            table = pd.DataFrame(likelihoods)[categories]
            table.columns = class_names
            table.index.name = "P(w|c)"
            # 5 decimals: many P(w|c) are below 0.001 (0.00307) and would be rounded to 0.0031 with 4.
            st.dataframe(
                table.sort_values(class_names[0], ascending=False),
                use_container_width=True,
                column_config={c: st.column_config.NumberColumn(format="%.5f") for c in class_names},
            )

    # Classify the chosen test article and measure the accuracy on the whole test set.
    if test:
        if not test_articles:
            st.error(f"No test articles found in `{TEST_DIR}`")
        else:
            text, correct = test_articles[test_number - 1]

            def class_number(c):
                return f"class n°{categories.index(c) + 1}" if c else "unknown"

            st.text_area("Test text", value=preview(text), height=320, disabled=True)

            # One result per variant: the original words, or the selected stemmer(s) (sidebar: Use Normalized Text).
            for name, stemmer in variants:
                stemmer_name = name if stemmer else None
                model = train_naive_bayes(str(DATASET_DIR), stemmer_name)
                predictions = [classify(t, *model, stemmer_name=stemmer_name) for t, _ in test_articles]
                predicted = predictions[test_number - 1]

                if use_normalized:
                    st.markdown(f"##### {name} Stemmer")
                st.markdown(
                    f"**Classification result:** {class_number(predicted)}, "
                    f"**correct classification:** {class_number(correct)}"
                )

                labeled = [(p, c) for p, (_, c) in zip(predictions, test_articles) if c]
                if labeled:
                    accuracy = 100 * sum(p == c for p, c in labeled) / len(labeled)
                    st.markdown(f"**Accuracy:** {accuracy:.2f}%")


# ---------------------------------------------------------------------------
# Part 6: SGNS word embedding (functions of tp7.py and tp8.py, unchanged)
# ---------------------------------------------------------------------------
MAX_ROWS = 50_000   # display limit only


# The code of each script is kept inside its own function, so that the two can use the same names.
# The parameters replace the variables that the script reads from the keyboard or defines at the top.
def tp7_script(Sentences, Tokens, Counts, Vocabulary, Lowercase, Stemmer,
               WindowSize, NegativeExamples, Alpha, EmbeddingDim, BatchSize, Epochs, LearningRate):
    typed = [""]

    def input(prompt=""):
        return typed[0]

    MarkerTokens = ("<s>", "</s>")

    # NOISE WORD SAMPLING
    # Weighted unigram distribution: P_alpha(w) = count(w)^alpha / sum of count(w')^alpha
    # (the tokens <s> and </s> are never sampled)
    NoiseWords = [w for w in Vocabulary if w not in MarkerTokens]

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

    return locals()


def tp8_script(Sentences, Tokens, Counts, Vocabulary, Lowercase, Stemmer,
               WindowSize, NegativeExamples, Alpha, EmbeddingDim, BatchSize, Epochs, LearningRate):
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader

    typed = [""]

    def input(prompt=""):
        return typed[0]

    MarkerTokens = ("<s>", "</s>")

    # NOISE WORD SAMPLING
    # Weighted unigram distribution: P_alpha(w) = count(w)^alpha / sum of count(w')^alpha
    # (the tokens <s> and </s> are never sampled)
    NoiseWords = [w for w in Vocabulary if w not in MarkerTokens]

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

    return locals()


class Log(io.StringIO):
    """Show what the script prints in a Streamlit box, live."""
    def __init__(self, box):
        super().__init__()
        self.box = box

    def write(self, text):
        written = super().write(text)
        self.box.code(self.getvalue(), language="text")
        return written


def read_word(ns, text):
    """ReadWord of the script, reading from a text box instead of the keyboard."""
    ns["typed"][:] = [text]
    output = io.StringIO()
    with redirect_stdout(output):
        word = ns["ReadWord"]("")
    if word is None:
        st.warning(output.getvalue())
    return word


def table(rows, columns):
    rows = list(islice(rows, MAX_ROWS + 1))
    view = {"table": pd.DataFrame(rows[:MAX_ROWS], columns=columns)}
    if len(rows) > MAX_ROWS:
        view["note"] = f"Showing the first {MAX_ROWS:,} rows."
    return view


def label_space():
    """Empty space with the height of a widget label, to align a button with its input."""
    st.markdown("<div style='height: 1.7rem'></div>", unsafe_allow_html=True)


def show_sgns_part(source_text, lowercase, sentence_markers, stemmer):
    state = st.session_state
    state.setdefault("p6_view", None)
    state.setdefault("p6_model", None)
    state.setdefault("p6_similarity", None)

    with st.expander("Part 6 — SGNS word embedding", expanded=True):
        view_col, param_col, sim_col = st.columns([5, 3, 3])
        view_box = view_col.empty()

        with param_col:
            st.markdown("**Parameters**")
            left, right = st.columns(2)
            window = left.number_input("Window size (L)", min_value=1, value=2)
            negatives = right.number_input("Negative examples (k)", min_value=1, value=5)
            left, right = st.columns(2)
            dim = left.number_input("Embedding dimension (d)", min_value=1, value=50)
            alpha = right.number_input("Alpha(α)", min_value=0.0, value=0.75)
            st.divider()
            left, middle, right = st.columns(3)
            batch = left.number_input("Batch size", min_value=1, value=4096)
            epochs = middle.number_input("Epochs (E)", min_value=1, value=150)
            rate = right.number_input("Learning rate (η)", min_value=0.0, value=0.1, format="%g")
            st.divider()

            st.markdown("**Display** (Centre, Context)")
            input_col, button_col = st.columns([1, 2])
            with input_col:
                center_text = st.text_input("Center", value="bank")
            with button_col:
                label_space()
                one = st.button("One center", use_container_width=True)
                centers = st.button("Entire centers", use_container_width=True)
                everything = st.button("Entire dataset", key="p6_dataset", use_container_width=True)
            st.divider()

            title_col, button_col = st.columns([1, 2])
            title_col.markdown("**Training**")
            train = button_col.button("SGNS", use_container_width=True)

        with sim_col:
            # push the box down, level with the Display section
            st.markdown("<div style='height: 22rem'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("**Similarity**")
                input_col, button_col = st.columns([1, 2])
                with input_col:
                    word_text = st.text_input("Word")
                with button_col:
                    label_space()
                    best = st.button("Best similar words", use_container_width=True)
                input_col, button_col = st.columns([1, 2])
                with input_col:
                    other_text = st.text_input("with Word")
                with button_col:
                    label_space()
                    similarity = st.button("Similarity", use_container_width=True)
                    result_box = st.empty()   # result shown under the Similarity button

        if one or centers or everything or train:
            sentences = split_sentences(source_text, lowercase, sentence_markers)
            if stemmer is not None:
                sentences = [stem_tokens(s, stemmer) for s in sentences]
            tokens = [t for s in sentences for t in s]
            counts = Counter(tokens)
            variables = {
                "Sentences": sentences, "Tokens": tokens, "Counts": counts,
                "Vocabulary": sorted(counts), "Lowercase": lowercase, "Stemmer": stemmer,
                "WindowSize": window, "NegativeExamples": negatives, "Alpha": alpha,
                "EmbeddingDim": dim, "BatchSize": batch, "Epochs": epochs, "LearningRate": rate,
            }

            if len(set(counts) - {"<s>", "</s>"}) < 3:
                st.warning("Not enough different words.")
            elif train:
                try:
                    ns = tp8_script(**variables)
                except ImportError as error:
                    st.error(f"Missing package: {error}")
                else:
                    log = Log(view_box)
                    with redirect_stdout(log):
                        vectors = ns["TrainSGNS"]()
                    state.p6_model = (ns, vectors)
                    state.p6_similarity = None
                    state.p6_view = {"log": log.getvalue()}
            else:
                ns = tp7_script(**variables)
                if one:
                    with param_col:
                        center = read_word(ns, center_text)
                    if center:
                        state.p6_view = table((p for p in ns["Pairs"]() if p[0] == center), ["Center", "Context"])
                elif centers:
                    state.p6_view = table(ns["Pairs"](), ["Center", "Context"])
                else:
                    state.p6_view = table(ns["Examples"](), ["Center", "Context/noise word", "Label"])

        elif best or similarity:
            if state.p6_model is None:
                sim_col.warning("Run SGNS first.")
            else:
                ns, vectors = state.p6_model
                with sim_col:
                    word = read_word(ns, word_text)
                    other = read_word(ns, other_text) if similarity and word else None
                if word and best:
                    output = io.StringIO()
                    with redirect_stdout(output):
                        ns["BestSimilarWords"](vectors, word)
                    # printed lines: blank, header, then index <tab> word <tab> similarity
                    rows = [line.split("\t") for line in output.getvalue().strip().splitlines()[1:]]
                    state.p6_view = table(rows, ["Index", "Word", "Similarity"])
                elif other:
                    state.p6_similarity = ns["Cosine"](vectors[ns["Id"][word]], vectors[ns["Id"][other]])

        view = state.p6_view
        if view is not None:
            with view_box.container():
                if "log" in view:
                    st.code(view["log"], language="text")
                else:
                    st.dataframe(view["table"], hide_index=True, use_container_width=True, height=700)
                    if "note" in view:
                        st.caption(view["note"])
        if state.p6_similarity is not None:
            result_box.markdown(f"Similarity >\n\n**{state.p6_similarity}**")


st.divider()
show_sgns_part(source_text, lowercase, sentence_markers, variants[0][1])