import pandas as pd
import keyboard
import time             
import random

# Load CSV
df = pd.read_csv(r"C:\Users\Zekew\OneDrive\Documents\foodcore\csv2\language.csv", header=None)

# DEBUG: print shape to verify columns
print("Shape:", df.shape)

# Force it to always have at least 3 columns
if df.shape[1] < 3:
    raise Exception("🚨 Your CSV does not have 3 columns (English=0, French=2). It has only {} columns.".format(df.shape[1]))

# Create flashcards: column 0 = English, column 2 = French
flashcards = list(zip(df.iloc[:, 0].fillna("").astype(str), df.iloc[:, 2].fillna("").astype(str)))

# Shuffle the flashcards
random.shuffle(flashcards)

def flashcard_program():
    print("🔥 English → French Flashcards 🔥")
    print("Press SPACE to reveal the answer. Press ESC to exit.\n")
    
    for question, answer in flashcards:
        print(f"\nQuestion: {question}")
        while True:
            if keyboard.is_pressed('space'):
                print(f"Answer: {answer}")
                time.sleep(0.5)  # Prevent accidental multiple presses
                break
            elif keyboard.is_pressed('esc'):
                print("\nExiting the program. Goodbye!")
                return
        time.sleep(1)  # Short pause before the next question
             
if __name__ == "__main__":
    flashcard_program()
    