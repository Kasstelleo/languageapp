import pandas as pd
from collections import Counter
import re
import numpy as np
import os
import random

# === Config: paths ===
sentences_file = r"C:\Users\Zekew\OneDrive\Documents\sentences_5words_cleaned.csv"
frequency_file = "frequency_list.csv"  # will be generated here
output_dir = r"C:\Users\Zekew\OneDrive\Documents"  # folder for output CSVs

# === Utility: Create folder if missing ===
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# === Step 1: Load sentences CSV with no header ===
if not os.path.exists(sentences_file):
    raise FileNotFoundError(f"Input sentences file not found: {sentences_file}")

df = pd.read_csv(sentences_file, header=None)
print(f"📄 Columns in CSV: {df.columns.tolist()}")
print(f"📊 Total rows loaded: {len(df)}")

# === Step 2: Generate frequency list CSV ===
print("\n🔢 Generating frequency list from all text...")

all_text = ""
for col in df.columns:
    all_text += " ".join(df[col].dropna().astype(str)) + " "

# Clean text and extract words
words = re.findall(r"\b[a-zA-Z']+\b", all_text.lower())

# Count word frequencies
word_counts = Counter(words)

# Sort words by descending frequency and assign rank
sorted_words = word_counts.most_common()
frequency_list = [(word, rank + 1) for rank, (word, _) in enumerate(sorted_words)]

# Save frequency list CSV
freq_df = pd.DataFrame(frequency_list, columns=['Word', 'Rank'])
freq_df.to_csv(os.path.join(output_dir, frequency_file), index=False, encoding='utf-8-sig')
print(f"✅ Frequency list saved as '{frequency_file}' with {len(freq_df)} unique words.")

# === Step 3: Load frequency list into dict for scoring ===
frequency_df = pd.read_csv(os.path.join(output_dir, frequency_file))
frequency_df['Word'] = frequency_df['Word'].astype(str).str.lower().str.strip()
frequency_dict = frequency_df.set_index('Word')['Rank'].to_dict()

# === Step 4: Define scoring function for rows ===
def get_row_frequency_score(row, freq_dict, missing_rank=999999):
    all_words = []
    for cell in row:
        if pd.isnull(cell):
            continue
        try:
            words = str(cell).lower().strip().split()
            all_words.extend(words)
        except Exception:
            continue
    if not all_words:
        return missing_rank
    ranks = [freq_dict.get(word, missing_rank) for word in all_words]
    return int(np.mean(ranks))

# Apply scoring to dataframe
df['FrequencyScore'] = df.apply(lambda row: get_row_frequency_score(row, frequency_dict), axis=1)
print("📈 Frequency scoring applied to all rows.")

# === Step 5: Helper to get sentence length ===
def sentence_length(sentence):
    if pd.isnull(sentence):
        return 0
    return len(str(sentence).split())

# === Step 6: Scatter text function ===
def scatter_sentence(sentence):
    if pd.isnull(sentence):
        return ""
    words = str(sentence).split()
    random.shuffle(words)
    return " ".join(words)

# === Step 7: Process and save filtered/scattered CSVs ===
target_lengths = [3, 5, 7, 9]

for length in target_lengths:
    print(f"\n🔍 Processing sentences with {length} words...")

    # Filter sentences of target length
    filtered_df = df[df[0].apply(sentence_length) == length]
    print(f"   ➡ Found {len(filtered_df)} rows with {length} words.")

    # Sort by frequency score
    sorted_df = filtered_df.sort_values('FrequencyScore').reset_index(drop=True)

    # Save original ordered sentences
    output_file_ordered = os.path.join(output_dir, f"sentences_{length}words_cleaned_scored.csv")
    sorted_df.to_csv(output_file_ordered, index=False, encoding='utf-8-sig')
    print(f"   ✅ Ordered CSV saved: {output_file_ordered}")

    # Create scattered version
    scattered_df = sorted_df.copy()
    scattered_df[0] = scattered_df[0].apply(scatter_sentence)

    # Save scattered sentences CSV
    output_file_scattered = os.path.join(output_dir, f"sentences_{length}words_scattered.csv")
    scattered_df.to_csv(output_file_scattered, index=False, encoding='utf-8-sig')
    print(f"   🔀 Scattered CSV saved: {output_file_scattered}")

# === Done ===
print("\n🎉 All files created successfully!")
