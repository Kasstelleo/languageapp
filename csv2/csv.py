import cv2 as cv
import seaborn as sns
import nltk  # Only if you need it
import numpy as np
import pandas as pd

# Properly escape backslashes OR use raw string with r""
df = pd.read_csv(r"C:\Users\Zekew\OneDrive\Documents\foodcore\csv2\language.csv")
# Combine the first two columns (index 0 and 1)
# Combine column 1 and 2 row-by-row
df['combined'] = df.iloc[:, 0].astype(str) + ' ' + df.iloc[:, 1].astype(str)

# Optional: remove pandas display limit (for interactive sessions only)
pd.set_option('display.max_rows', None)

# Print each combined row manually (best for large prints)
for row in df['combined']:
    print(row)

    