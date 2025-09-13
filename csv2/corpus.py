from nltk.tokenize import RegexpTokenizer

# ✅ Regex allows apostrophes in the middle of words
tokenizer = RegexpTokenizer(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")

# Read the text file
with open(r'C:\Users\Zekew\OneDrive\Documents\corpus example for tokenization\01 Harry Potter and the Sorcerers Stone.txt', 'r', encoding='utf-8') as f:
    raw_text = f.read().lower()

# Tokenize
tokens = tokenizer.tokenize(raw_text)

# View results
print(tokens[:50])
