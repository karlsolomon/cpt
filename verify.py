from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import torch

# Paths
CHECKPOINT_PATH = "./checkpoints/checkpoint-24"
BASE_MODEL = "unsloth/Qwen3-8B"  # Ensure this is the exact base model you used


def verify_model():
    print(f"🔧 Loading CLEAN config from base model: {CHECKPOINT_PATH}...")
    # 1. Load the correct config from the internet/cache
    # config = AutoConfig.from_pretrained(BASE_MODEL, trust_remote_code=True)
    # config = AutoConfig.from_pretrained(CHECKPOINT_PATH)

    print(f"🔄 Loading WEIGHTS from checkpoint: {CHECKPOINT_PATH}...")
    # 2. Load the weights from your checkpoint, but apply the CLEAN config
    model = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT_PATH,
        # config=config,           # <--- CRITICAL FIX: Overrides the
        # checkpoint's bad config
        torch_dtype=torch.float16,  # Keep float32 for safety during verification
        device_map="cuda:0",
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, trust_remote_code=True)

    # tokenizer = AutoTokenizer.from_pretrained(
    #     CHECKPOINT_PATH)

    # ... Proceed with generation test ...
    print("\n🧪 Running generation test with Force-Loaded Config...")
    inputs = tokenizer(
        "Obsessive-Compulsive Disorder is a condition where",
        return_tensors="pt").to(
        model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7
        )

    print("✅ Success!")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))


if __name__ == "__main__":
    verify_model()
