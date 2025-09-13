import pandas as pd
import keyboard
import time             
import random

# Load CSV
df = pd.read_csv(r"C:\Users\Zekew\OneDrive\Documents\foodcore\csv2\language.csv")

# Create flashcards as a list of (question, answer) tuples
flashcards = list(zip(df.iloc[:, 0].astype(str), df.iloc[:, 1].astype(str)))

# Shuffle the flashcards
random.shuffle(flashcards)

def flashcard_program():
    print("Welcome to the Flashcard Program!")
    print("Press the SPACE BAR to reveal the answer. Press ESC to exit.\n")
    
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
                                  