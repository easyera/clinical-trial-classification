import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def basic_clean(text):
    """Lowercase, keep only letters, collapse extra spaces."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text):
    """Basic clean, remove stop words, lemmatize."""
    tokens = basic_clean(text).split()
    tokens = [LEMMATIZER.lemmatize(w) for w in tokens if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)