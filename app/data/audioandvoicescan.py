import pandas as pd
import speech_recognition as sr
from gtts import gTTS
import playsound
import os
import time


df = pd.read_csv(r'C:\Users\Zekew\OneDrive\Documents\foodcore\csv2\language.csv', header=None)
flashcards = list(zip(df.iloc[:, 0].astype(str), df.iloc[:, 1].astype(str)))

recognizer = sr.Recognizer()


def speak(text):
    tts = gTTS(text=text, lang='es')  # 'es' for Spanish, change as needed
    filename = "temp.mp3"
    tts.save(filename)
    playsound.playsound(filename)
    time.sleep(1.5)  # Add delay to prevent PlaysoundException on Windows
    os.remove(filename)

def listen():
    with sr.Microphone() as source:
        print("Speak now...")
        audio = recognizer.listen(source)

        try:
            result = recognizer.recognize_google(audio, language="es-ES")  # Set language
            print(f"You said: {result}")
            return result.lower()
        except sr.UnknownValueError:
            print("Didn't catch that. Try again.")
            return None
        except sr.RequestError:
            print("Speech service error")
            return None

def flashcard_audio_game():
    for english, spanish in flashcards:
        print(f"Say the word for: {english}")
        speak(spanish)  # Play the Spanish word
        
        while True:
            user_said = listen()
            if user_said is None:
                continue
            if user_said == spanish.lower():
                print("✅ Correct!")
                break
            else:
                print("❌ Try again!")
                speak(spanish)

if __name__ == "__main__":
    flashcard_audio_game()