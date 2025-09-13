import nltk
from nltk.corpus import stopwords

# Download stop words
nltk.download('stopwords')

# Get the list of stop words
stop_words = set(stopwords.words('english'))

print(stop_words)