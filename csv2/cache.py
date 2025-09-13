import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required resources safely
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')