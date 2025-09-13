import os
import random
import torch
import pandas as pd
from tqdm import tqdm
from transformers import pipeline
from typing import List, Dict
import logging
import time
import re
import threading

# ===== CONFIGURATION =====
OUTPUT_CSV = r"C:/Users/Zekew/OneDrive/Documents/generated_125k_responses.csv"
MODEL_NAME = "gpt2-large"
GENERATE_COUNT = 125_000
GENERATE_MAX_TOKENS = 70
TEMPERATURE = 1.2          # Lower for better coherence
TOP_P = 0.8
REPETITION_PENALTY = 1.4
MIN_WORD_COUNT = 7
DEVICE = 0 if torch.cuda.is_available() else -1
SAVE_INTERVAL = 5000
LOG_FILE = "generation_log.txt"
THREAD_COUNT = 4           # Adjust to your GPU/CPU limits

# ===== LOGGING =====
logging.basicConfig(
    filename=LOG_FILE,
    filemode='a',
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

# ===== PROMPT POOL =====
base_prompts = [
    "Write an insightful and original sentence:",
    "Invent a clever one-liner with humor:",
    "Describe a surreal, dreamlike thought:",
    "Create a poetic image in one line:",
    "Compose a philosophical observation:",
    "Write a whimsical and creative sentence:",
    "Imagine an emotional scene and describe it briefly:",
    "Generate a striking metaphor or simile:",
    "Offer an unexpected but wise piece of advice:",
    "Write a vivid sentence full of sensory details:"
]

def get_random_prompt() -> str:
    return random.choice(base_prompts)

def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'[^\x00-\x7F]+', '', text)  # remove non-ASCII
    return text

def is_valid(text: str, existing_set: set) -> bool:
    words = text.split()
    if text in existing_set or len(words) < MIN_WORD_COUNT:
        return False
    if any(char.isdigit() for char in text):
        return False
    if text.lower().startswith(("http", "www")):
        return False
    return True

def save_progress(data: List[Dict], path: str, append: bool = False):
    mode = 'a' if append else 'w'
    header = not append
    df = pd.DataFrame(data)
    df.to_csv(path, index=False, encoding='utf-8', mode=mode, header=header)
    logging.info(f"Saved {len(data)} rows ({'append' if append else 'write'}) to {path}.")

# ===== SHARED STATE =====
generated_set = set()
generated_responses: List[Dict] = []
lock = threading.Lock()

def generate_sentences(thread_id: int):
    # Each thread has its own pipeline to avoid CUDA/thread conflicts
    logging.info(f"Thread-{thread_id}: loading model…")
    generator = pipeline("text-generation", model=MODEL_NAME, device=DEVICE)
    local_cache: List[Dict] = []
    local_count = 0

    while True:
        with lock:
            if len(generated_responses) >= GENERATE_COUNT:
                break
        prompt = get_random_prompt()
        try:
            outputs = generator(
                prompt,
                max_new_tokens=GENERATE_MAX_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY
            )
            text = clean_text(outputs[0]['generated_text'])
            with lock:
                if is_valid(text, generated_set):
                    generated_set.add(text)
                    record = {
                        'index': len(generated_responses) + 1,
                        'prompt': prompt,
                        'generated_text': text
                    }
                    generated_responses.append(record)
                    local_cache.append(record)
                    local_count += 1

                    if local_count % 100 == 0:
                        logging.info(f"Thread-{thread_id}: generated {local_count} sentences.")

                    if len(generated_responses) % SAVE_INTERVAL == 0:
                        # save only new chunk to reduce I/O
                        save_progress(local_cache, OUTPUT_CSV, append=os.path.exists(OUTPUT_CSV))
                        local_cache.clear()

        except Exception as e:
            logging.error(f"Thread-{thread_id} error: {e}")
            time.sleep(1)

    # flush leftovers
    if local_cache:
        save_progress(local_cache, OUTPUT_CSV, append=os.path.exists(OUTPUT_CSV))
    logging.info(f"Thread-{thread_id}: finished with {local_count} sentences.")

if __name__ == "__main__":
    print(f"✨ Generating {GENERATE_COUNT} unique sentences using {THREAD_COUNT} threads…")

    threads = []
    for i in range(THREAD_COUNT):
        t = threading.Thread(target=generate_sentences, args=(i + 1,))
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    print(f"💾 Final count: {len(generated_responses)} sentences saved to {OUTPUT_CSV}")
    logging.info("Generation completed successfully.")
