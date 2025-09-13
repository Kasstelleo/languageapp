import pandas as pd
import nltk
from nltk.corpus import brown

# Download NLTK corpus (only needed first time)
nltk.download('brown')

# === CONFIGURATION ===
csv_file = 'words.csv'            # Your existing CSV file
updated_csv_file = 'updated_words.csv'  # Output file name

# Load existing CSV
df = pd.read_csv(csv_file)

# Get current English words from CSV (assume first column is English)
existing_words = set(df['English'].str.lower())

# Load words from NLTK Brown corpus
corpus_words = set(word.lower() for word in brown.words() if word.isalpha())

# Find new words not in the CSV
new_words = sorted(corpus_words - existing_words)
print(f"Found {len(new_words)} new words.")

# Add new words as rows (leave translation column blank)
new_df = pd.DataFrame({'English': new_words, 'Spanish': [''] * len(new_words)})

# Combine old and new data
updated_df = pd.concat([df, new_df], ignore_index=True)

# Save updated CSV
updated_df.to_csv(updated_csv_file, index=False)
print(f"✅ Updated CSV saved as '{updated_csv_file}' with {len(updated_df)} total rows.")
