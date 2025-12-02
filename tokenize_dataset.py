# tokenize.py
from datasets import load_from_disk
from transformers import AutoTokenizer
import itertools
from unsloth import FastLanguageModel

model_name = "unsloth/Qwen3-8B"
tokenizer = AutoTokenizer.from_pretrained(
    model_name, use_fast=True, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

ds = load_from_disk("textbook_dataset")


def tokenize_batch(batch):
    # Qwen‑3 uses a chat template; for pure language modelling we just use
    # .encode
    return tokenizer(batch["text"], truncation=False,
                     padding=False, return_attention_mask=False)


tokenized = ds.map(tokenize_batch, batched=True, remove_columns=["text"])
tokenized.save_to_disk("textbook_tokenized")
print("Tokenised dataset saved.")
