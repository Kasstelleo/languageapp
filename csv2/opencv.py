from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd 
import numpy as np 
import nltk 
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download stopwords if not already downloaded
nltk.download('stopwords')
nltk.download('punkt')

# Load the CSV file
df = pd.read_csv(r"C:\Users\Zekew\OneDrive\Documents\foodcore\csv2\language.csv")

# Clean column names to remove extra spaces or weird characters
df.columns = df.columns.str.strip(" " ",")
df.rows = df.row.str.strip(" " ",")

# Show the column names to the user
print("Available columns:", df.columns.tolist())

# Define stop words
stop_words = set(stopwords.words('english'))

# Function to remove stop words from a text
def remove_stop_words(text):
    if isinstance(text, str):
        words = word_tokenize(text)
        filtered_words = [word for word in words if word.lower() not in stop_words]
        return ' '.join(filtered_words)
    return text

# Automatically find the column with the most text (as a guess)
# Feel free to manually set this if you know which one
text_col = max(df.columns, key=lambda col: df[col].astype(str).str.len().sum())
print(f"Applying stop word removal to column: '{text_col}'")

# Apply stop word removal
df[text_col] = df[text_col].apply(remove_stop_words)

# Combine the first two columns (you can adjust this if needed)
if df.shape[1] >= 2:
    df['combined'] = df.iloc[:, 0].astype(str) + ' ' + df.iloc[:, 1].astype(str)
else:
    print("Warning: Not enough columns to combine.")

# Save the cleaned CSV
output_path = r"C:\Users\Zekew\OneDrive\Documents\foodcore\csv2\language_cleaned.csv"
df.to_csv(output_path, index=False)
print(f"Cleaned CSV saved to: {output_path}")
