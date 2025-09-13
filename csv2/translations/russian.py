import pandas as pd
import nltk
from nltk.tokenize import RegexpTokenizer

# Download the required NLTK package
nltk.download('punkt')

# Initialize the tokenizer
tokenizer = RegexpTokenizer(r"[a-zA-Z]+(?:'[a-zA-Z]+)+|[a-zA-Z]+")

# Load CSV without headers — assign column numbers
df = pd.read_csv(r'C:\Users\Zekew\OneDrive\Documents\foodcore\csv2\language.csv', header=None)

# Convert both columns to lowercase strings
df[0] = df[0].astype(str).str.lower()  # Column 0 = English
df[1] = df[2].astype(str).str.lower()  # Column 1 = Spanish

# Build dictionary: english → spanish
translation_dict = dict(zip(df[0], df[1]))

# Tokenizer (preserves contractions like "don't")
tokenizer = RegexpTokenizer(r"[a-zA-Z]+(?:'[a-zA-Z]+)+|[a-zA-Z]+")

# Read text file and lowercase it
with open(r'C:\Users\Zekew\OneDrive\Documents\corpus example for tokenization\01 Harry Potter and the Sorcerers Stone.txt', 'r', encoding='utf-8') as f:
    raw_text = f.read().lower()

# Tokenize
tokens = tokenizer.tokenize(raw_text)

# Translate using dictionary (fallback to original if not found)
translated_tokens = [translation_dict.get(token, token) for token in tokens]

# Rejoin tokens into text
translated_text = ' '.join(translated_tokens)

# Print output
print(translated_text)
