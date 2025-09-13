import os
import sys
import re
import time
import json
import random
import logging
import argparse
import sqlite3
import functools
import multiprocessing
from collections import Counter
from typing import List, Optional

import torch
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer, util

# ==== CONFIGURATION ====

DEFAULT_CONFIG = {
    "model_name": "gpt2-xl",
    "device": 0 if torch.cuda.is_available() else -1,
    "generation": {
        "count": 125000,
        "max_tokens": 100,
        "temperature": 1.5,
        "top_p": 0.9,
        "repetition_penalty": 1.2,
        "min_word_count": 8,
        "process_count": max(1, multiprocessing.cpu_count() - 1),
        "adaptive_sampling": {
            "enabled": True,
            "base_temperature": 1.5,
            "max_temperature": 2.0,
            "min_temperature": 0.7,
            "base_top_p": 0.9,
            "max_top_p": 1.0,
            "min_top_p": 0.6,
        }
    },
    "prompt_management": {
        "base_prompt_files": ["prompts/general_prompts.txt"],
        "template_files": ["prompts/templates.txt"],
        "weights": {
            "base_prompts": None,
            "templates": None
        }
    },
    "corrector_model": "t5-base",
    "mlm_model": "bert-base-uncased",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "output": {
        "format": "csv",
        "file_path": "generated_sentences.csv"
    },
    "logging": {
        "log_file": "generation.log",
        "level": "INFO"
    },
    "save_interval": 2000
}

# ==== LOGGING SETUP ====

def setup_logger(log_file: str, level: str, verbose: bool):
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        filename=log_file,
        filemode='w',
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=log_level
    )
    if verbose:
        console = logging.StreamHandler()
        console.setLevel(log_level)
        formatter = logging.Formatter('%(levelname)s - %(message)s')
        console.setFormatter(formatter)
        logging.getLogger().addHandler(console)

# ==== UTILS ====

def retry_with_backoff(max_retries=5, backoff_factor=2, initial_delay=1):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            retries = 0
            delay = initial_delay
            while True:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if retries >= max_retries:
                        logging.error(f"Function {func.__name__} failed after {max_retries} retries: {e}")
                        raise
                    logging.warning(f"Function {func.__name__} failed with error: {e}. Retrying in {delay}s...")
                    time.sleep(delay)
                    delay *= backoff_factor
                    retries += 1
        return wrapper
    return decorator

@retry_with_backoff(max_retries=3)
def safe_load_pipeline(task: str, model_name: str, device: int, **kwargs):
    return pipeline(task, model=model_name, device=device, **kwargs)

def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\x00-\x7F]+', '', text)  # Remove non-ascii
    text = text.strip()
    return text

def is_valid(text: str, seen: set, min_word_count: int) -> bool:
    if text in seen:
        return False
    words = text.split()
    if len(words) < min_word_count:
        return False
    if any(char.isdigit() for char in text):
        return False
    if text.lower().startswith(("http", "www")):
        return False
    if text.count('.') == 0:  # require at least one sentence ending
        return False
    return True

# ==== PROMPT MANAGEMENT ====

class PromptManager:
    def __init__(self, base_prompt_files: List[str], template_files: List[str], base_weights=None, template_weights=None):
        self.base_prompts = self._load_prompts(base_prompt_files)
        self.templates = self._load_prompts(template_files)
        self.base_weights = base_weights
        self.template_weights = template_weights

    def _load_prompts(self, filepaths: List[str]) -> List[str]:
        prompts = []
        for fp in filepaths:
            if os.path.exists(fp):
                with open(fp, 'r', encoding='utf-8') as f:
                    lines = [line.strip() for line in f if line.strip()]
                    prompts.extend(lines)
            else:
                logging.warning(f"Prompt file not found: {fp}")
        return prompts

    def sample_prompt(self) -> str:
        # 70% base prompt, 30% templated prompt with placeholder filled
        if random.random() < 0.7 and self.base_prompts:
            prompt = random.choices(self.base_prompts, weights=self.base_weights, k=1)[0]
        elif self.templates:
            template = random.choices(self.templates, weights=self.template_weights, k=1)[0]
            # Fill placeholders with random base prompt or words
            fill_text = random.choice(self.base_prompts) if self.base_prompts else "life"
            prompt = template.format(fill_text)
        else:
            prompt = "Write an original, creative sentence:"
        return prompt

# ==== GRAMMAR CORRECTION ====

class GrammarCorrector:
    def __init__(self, model_name: str, device: int):
        self.device = device
        self.pipe = safe_load_pipeline("text2text-generation", model_name, device=device)

    def correct(self, sentence: str) -> str:
        try:
            output = self.pipe(sentence, max_length=128, do_sample=False)
            corrected = output[0]['generated_text']
            return corrected
        except Exception as e:
            logging.warning(f"Grammar correction failed: {e}")
            return sentence

# ==== QUALITY SCORER WITH MLM ====

class MLMQualityScorer:
    def __init__(self, model_name: str, device: int):
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name).to(device)
        self.model.eval()

    def score(self, sentence: str) -> float:
        # Perplexity proxy via average masked LM negative log likelihood
        tokens = self.tokenizer.tokenize(sentence)
        if len(tokens) == 0:
            return float('inf')
        nlls = []
        for i in range(len(tokens)):
            masked_tokens = tokens.copy()
            masked_tokens[i] = self.tokenizer.mask_token
            masked_text = self.tokenizer.convert_tokens_to_string(masked_tokens)
            inputs = self.tokenizer(masked_text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
            mask_index = (inputs.input_ids == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[1]
            target_id = self.tokenizer.convert_tokens_to_ids(tokens[i])
            probs = torch.softmax(logits[0, mask_index, :], dim=-1)
            prob = probs[0, target_id].item()
            nlls.append(-torch.log(torch.tensor(prob + 1e-10)).item())
        avg_nll = sum(nlls) / len(nlls)
        return avg_nll  # Lower = better

# ==== SEMANTIC FILTER ====

class SemanticFilter:
    def __init__(self, model_name: str, device: int):
        self.device = device
        self.model = SentenceTransformer(model_name, device='cuda' if device >= 0 else 'cpu')
        self.seen_embeddings = []
        self.sim_threshold = 0.85

    def is_similar(self, text: str) -> bool:
        emb = self.model.encode(text, convert_to_tensor=True)
        if not self.seen_embeddings:
            self.seen_embeddings.append(emb)
            return False
        similarities = util.pytorch_cos_sim(emb, torch.stack(self.seen_embeddings))[0]
        max_sim = similarities.max().item()
        if max_sim > self.sim_threshold:
            return True
        self.seen_embeddings.append(emb)
        if len(self.seen_embeddings) > 5000:
            self.seen_embeddings.pop(0)
        return False

# ==== ADAPTIVE SAMPLER ====

class AdaptiveSampler:
    def __init__(self, config: dict):
        self.enabled = config.get("enabled", True)
        self.base_temp = config.get("base_temperature", 1.5)
        self.max_temp = config.get("max_temperature", 2.0)
        self.min_temp = config.get("min_temperature", 0.7)
        self.base_top_p = config.get("base_top_p", 0.9)
        self.max_top_p = config.get("max_top_p", 1.0)
        self.min_top_p = config.get("min_top_p", 0.6)
        self.history = []

    def update(self, quality_score: float):
        self.history.append(quality_score)
        if len(self.history) > 50:
            self.history.pop(0)

    def get_params(self):
        if not self.enabled or not self.history:
            return self.base_temp, self.base_top_p
        avg_score = sum(self.history) / len(self.history)
        # Poor quality -> increase temperature and top_p for creativity
        if avg_score > 4.0:
            temperature = min(self.max_temp, self.base_temp + 0.3)
            top_p = min(self.max_top_p, self.base_top_p + 0.1)
        # Good quality -> lower temperature and top_p for coherence
        elif avg_score < 2.0:
            temperature = max(self.min_temp, self.base_temp - 0.3)
            top_p = max(self.min_top_p, self.base_top_p - 0.1)
        else:
            temperature = self.base_temp
            top_p = self.base_top_p
        return temperature, top_p

# ==== OUTPUT MANAGER ====

class OutputManager:
    def __init__(self, output_format: str, file_path: str):
        self.format = output_format.lower()
        self.file_path = file_path

        if self.format == "sqlite":
            self._init_sqlite()
        else:
            self.conn = None

    def _init_sqlite(self):
        self.conn = sqlite3.connect(self.file_path)
        self.cursor = self.conn.cursor()
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS sentences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                process_id INTEGER,
                prompt TEXT,
                raw_text TEXT,
                cleaned_text TEXT,
                corrected_text TEXT,
                quality_score REAL,
                temperature REAL,
                top_p REAL,
                length INTEGER
            )
        ''')
        self.conn.commit()

    def save(self, data: List[dict]):
        if self.format == "csv":
            df = pd.DataFrame(data)
            header = not os.path.exists(self.file_path)
            df.to_csv(self.file_path, index=False, encoding='utf-8', mode='a', header=header)
        elif self.format == "json":
            with open(self.file_path, 'a', encoding='utf-8') as f:
                for record in data:
                    json.dump(record, f)
                    f.write('\n')
        elif self.format == "sqlite":
            records = [
                (
                    d["timestamp"],
                    d["process_id"],
                    d["prompt"],
                    d["raw_text"],
                    d["cleaned_text"],
                    d["corrected_text"],
                    d["quality_score"],
                    d["temperature"],
                    d["top_p"],
                    d["length"]
                ) for d in data
            ]
            self.cursor.executemany('''
                INSERT INTO sentences (
                    timestamp, process_id, prompt, raw_text, cleaned_text, corrected_text, quality_score, temperature, top_p, length
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', records)
            self.conn.commit()
        else:
            logging.warning(f"Unknown output format '{self.format}'. Data not saved.")

    def finalize(self):
        if self.conn:
            self.conn.close()

# ==== POST-GENERATION ANALYSIS ====

class PostGenAnalyzer:
    def __init__(self, filepath: str, output_format: str = "csv"):
        self.filepath = filepath
        self.format = output_format.lower()
        self.df = self._load_data()

    def _load_data(self) -> Optional[pd.DataFrame]:
        try:
            if self.format == "csv":
                return pd.read_csv(self.filepath)
            elif self.format == "json":
                return pd.read_json(self.filepath, lines=True)
            elif self.format == "sqlite":
                conn = sqlite3.connect(self.filepath)
                df = pd.read_sql_query("SELECT * FROM sentences", conn)
                conn.close()
                return df
            else:
                logging.error(f"Unsupported format for analysis: {self.format}")
                return None
        except Exception as e:
            logging.error(f"Failed to load data for analysis: {e}")
            return None

    def general_stats(self):
        if self.df is None or self.df.empty:
            print("No data to analyze.")
            return
        print("=== General Sentence Generation Statistics ===")
        print(f"Total sentences: {len(self.df)}")
        print(f"Average length (words): {self.df['length'].mean():.2f}")
        print(f"Median length (words): {self.df['length'].median():.2f}")
        print(f"Length stddev: {self.df['length'].std():.2f}")
        print(f"Average quality score: {self.df['quality_score'].mean():.2f}")
        print(f"Median quality score: {self.df['quality_score'].median():.2f}")
        print(f"Quality score stddev: {self.df['quality_score'].std():.2f}")
        print(f"Temperature range: {self.df['temperature'].min()} to {self.df['temperature'].max()}")
        print(f"Top-p range: {self.df['top_p'].min()} to {self.df['top_p'].max()}")

    def plot_histograms(self):
        if self.df is None or self.df.empty:
            print("No data to plot.")
            return
        plt.figure(figsize=(12, 8))
        plt.subplot(2, 2, 1)
        plt.hist(self.df['length'], bins=30, color='skyblue')
        plt.title('Sentence Length Distribution')
        plt.xlabel('Words')
        plt.ylabel('Count')

        plt.subplot(2, 2, 2)
        plt.hist(self.df['quality_score'], bins=30, color='lightgreen')
        plt.title('Quality Score Distribution')
        plt.xlabel('MLM Perplexity')
        plt.ylabel('Count')

        plt.subplot(2, 2, 3)
        self.df['temperature'].hist(bins=10, color='coral')
        plt.title('Sampling Temperature Distribution')
        plt.xlabel('Temperature')
        plt.ylabel('Count')

        plt.subplot(2, 2, 4)
        self.df['top_p'].hist(bins=10, color='plum')
        plt.title('Top-p Sampling Distribution')
        plt.xlabel('Top-p')
        plt.ylabel('Count')

        plt.tight_layout()
        plt.show()

    def prompt_usage(self):
        if self.df is None or self.df.empty:
            print("No data for prompt usage.")
            return
        prompt_counts = Counter(self.df['prompt'])
        most_common = prompt_counts.most_common(10)
        print("Top 10 prompts used:")
        for prompt, count in most_common:
            print(f"  \"{prompt[:50]}...\": {count} times")

# ==== PROMPT FILE GENERATOR ====

def create_prompt_file(filepath: str, prompts: List[str]):
    with open(filepath, 'w', encoding='utf-8') as f:
        for p in prompts:
            f.write(p.strip() + "\n")
    print(f"Prompt file created at {filepath}")

# ==== GENERATION WORKER ====

def worker(process_id: int, count: int, config: dict, shared_list, prompt_manager: PromptManager, corrector: GrammarCorrector,
           scorer: MLMQualityScorer, sem_filter: SemanticFilter, adaptive_sampler: AdaptiveSampler):

    local_data = []
    local_seen = set()
    device = config["device"]

    gen_pipe = safe_load_pipeline("text-generation", config["model_name"], device=device)

    save_interval = config.get("save_interval", 2000)
    min_word_count = config["generation"]["min_word_count"]
    rep_penalty = config["generation"]["repetition_penalty"]

    pbar = tqdm(total=count, desc=f"Worker-{process_id}")

    for _ in range(count):
        prompt = prompt_manager.sample_prompt()
        temperature, top_p = adaptive_sampler.get_params()
        try:
            outputs = gen_pipe(
                prompt,
                max_length=config["generation"]["max_tokens"],
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=rep_penalty,
                pad_token_id=gen_pipe.tokenizer.eos_token_id
            )
            raw_text = outputs[0]["generated_text"]

            cleaned = clean_text(raw_text)
            if not is_valid(cleaned, local_seen, min_word_count):
                continue
            if sem_filter.is_similar(cleaned):
                continue

            corrected = corrector.correct(cleaned)
            quality_score = scorer.score(corrected)

            adaptive_sampler.update(quality_score)

            length = len(corrected.split())
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

            record = {
                "timestamp": timestamp,
                "process_id": process_id,
                "prompt": prompt,
                "raw_text": raw_text,
                "cleaned_text": cleaned,
                "corrected_text": corrected,
                "quality_score": quality_score,
                "temperature": temperature,
                "top_p": top_p,
                "length": length
            }

            local_data.append(record)
            local_seen.add(cleaned)
            pbar.update(1)

            if len(local_data) >= save_interval:
                shared_list.extend(local_data)
                local_data.clear()
        except Exception as e:
            logging.error(f"Worker-{process_id} generation error: {e}")

    # Save leftovers
    if local_data:
        shared_list.extend(local_data)
    pbar.close()

# ==== CLI ARG PARSING ====

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ultra-Mega Custom Sentence Generator Framework"
    )
    parser.add_argument("--config", type=str, default=None, help="Config JSON file path")
    parser.add_argument("-o", "--output", type=str, help="Output file path (override)")
    parser.add_argument("-c", "--count", type=int, help="Total sentences to generate (override)")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose console logging")
    parser.add_argument("--analyze", action="store_true", help="Run post-generation analysis mode")
    parser.add_argument("--create-prompts", action="store_true", help="Create sample prompt files and exit")
    return parser.parse_args()

def load_config_file(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def merge_dicts(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and k in base:
            base[k] = merge_dicts(base[k], v)
        else:
            base[k] = v
    return base

# ==== MAIN FUNCTION ====

def main():
    args = parse_args()
    config = DEFAULT_CONFIG.copy()

    if args.config:
        try:
            file_cfg = load_config_file(args.config)
            config = merge_dicts(config, file_cfg)
            print(f"Config loaded from {args.config}")
        except Exception as e:
            print(f"Failed to load config: {e}")
            sys.exit(1)

    if args.output:
        config["output"]["file_path"] = args.output
    if args.count:
        config["generation"]["count"] = args.count

    setup_logger(config["logging"]["log_file"], config["logging"]["level"], args.verbose)

    if args.create_prompts:
        os.makedirs("prompts", exist_ok=True)
        create_prompt_file("prompts/general_prompts.txt", [
            "Write an elegant, original sentence:",
            "Invent a humorous one-liner:",
            "Describe a surreal and dreamlike image:",
            "Compose a poetic thought about nature:",
            "Offer an insightful philosophical idea:",
            "Create a striking metaphor in one line:",
            "Imagine an emotional scene described vividly:",
            "Give unexpected but wise advice:",
            "Write a cinematic opening sentence:",
            "Craft a thought-provoking question:"
        ])
        create_prompt_file("prompts/templates.txt", [
            "Write an original sentence inspired by: '{}'",
            "Compose a poetic thought about: '{}'",
            "Generate a surreal image with the theme: '{}'",
            "Offer an insightful idea about: '{}'",
            "Invent a clever line regarding: '{}'"
        ])
        print("Sample prompt files created. Exiting.")
        sys.exit(0)

    if args.analyze:
        analyzer = PostGenAnalyzer(config["output"]["file_path"], config["output"]["format"])
        analyzer.general_stats()
        analyzer.plot_histograms()
        analyzer.prompt_usage()
        sys.exit(0)

    print(f"Starting generation of {config['generation']['count']} sentences using {config['generation']['process_count']} processes...")

    prompt_manager = PromptManager(
        config["prompt_management"]["base_prompt_files"],
        config["prompt_management"]["template_files"],
        base_weights=config["prompt_management"]["weights"].get("base_prompts"),
        template_weights=config["prompt_management"]["weights"].get("templates")
    )
    corrector = GrammarCorrector(config["corrector_model"], config["device"])
    scorer = MLMQualityScorer(config["mlm_model"], config["device"])
    sem_filter = SemanticFilter(config["embedding_model"], config["device"])
    adaptive_sampler = AdaptiveSampler(config["generation"]["adaptive_sampling"])
    output_mgr = OutputManager(config["output"]["format"], config["output"]["file_path"])

    manager = multiprocessing.Manager()
    shared_list = manager.list()

    proc_count = config["generation"]["process_count"]
    count_per_proc = config["generation"]["count"] // proc_count

    procs = []
    for pid in range(proc_count):
        p = multiprocessing.Process(target=worker, args=(
            pid+1,
            count_per_proc,
            config,
            shared_list,
            prompt_manager,
            corrector,
            scorer,
            sem_filter,
            adaptive_sampler,
        ))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()

    final_data = list(shared_list)
    if final_data:
        output_mgr.save(final_data)
        print(f"✅ Saved {len(final_data)} sentences to {config['output']['file_path']}")
