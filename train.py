# train.py  (continued)
# from unsloth import UnslothTrainingArguments as TrainingArguments, FastLanguageModel
from trl import SFTTrainer, SFTConfig
from datasets import load_from_disk
import torch
from transformers import TrainingArguments, AutoModelForCausalLM, AutoTokenizer

# 1️⃣ Load the model in bfloat16 (no quantization)
# model_name = "unsloth/Qwen3-14B"
model_name = "unsloth/Qwen3-8B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.bfloat16,
    use_cache=False,
)

# 3️⃣ Training arguments (Accelerate will read the yaml)
training_args = SFTConfig(
    output_dir="./checkpoints",
    per_device_train_batch_size=42,          # with FSDP you can keep batch‑size 1
    gradient_accumulation_steps=8,          # effective batch size = 8
    learning_rate=1e-5,
    max_grad_norm=0.3,
    num_train_epochs=5,
    bf16=True,

    max_length=8192,
    dataset_text_field="text",
    packing=False,

    gradient_checkpointing=False,
    fsdp="full_shard auto_wrap",
    fsdp_config="./fsdp_config.json",
    optim="adamw_torch",                      # AdamW with bfloat16 support
    logging_steps=10,
    save_steps=200,
    report_to=["tensorboard"]              # optional
    # keep everything else default
)

# model.gradient_checkpointing_enable(
#     gradient_checkpointing_kwargs={
#         'use_reentrant': True})

# 4️⃣ SFTTrainer – we tell it the dataset column is `input_ids`
trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    args=training_args,
    train_dataset=load_from_disk("textbook_tokenized"),
    # max_length=8192,
)

# 5️⃣ Launch training
trainer.train()
