import modal

# --- CONFIGURATION ---
BASE_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
ADAPTER_REPO_ID = "Aksha-Drishti/qwen3vl-ft-caption-special"
MERGED_MODEL_DIR = "/data/models/merged-qwen-vl-caption"

# Create a fresh volume for merged model
vol = modal.Volume.from_name("vlm-weights-merged-caption-special", create_if_missing=True)

# We need recent transformers/peft for Qwen3-VL
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "transformers>=4.45.0",
        "peft",
        "torch",
        "torchvision",
        "huggingface_hub",
        "accelerate",
        "qwen-vl-utils"  # Required for Qwen3-VL
    )
)

app = modal.App("merge-qwen3-vl-caption-special")

@app.function(
    image=image,
    volumes={"/data/models": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
    # gpu="A100-80GB"  # High RAM needed to load base + adapter for merging
)
def merge_model():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import PeftModel
    
    print(f"🔄 Loading Base Model: {BASE_MODEL_ID}...")
    
    # 1. Load Base Model
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    print(f"🔄 Loading Adapter: {ADAPTER_REPO_ID}...")
    
    # 2. Load Adapter
    model = PeftModel.from_pretrained(base_model, ADAPTER_REPO_ID)
    
    print("🔄 Merging weights (this fixes the vLLM vision limitation)...")
    
    # 3. Merge Vision + Text weights permanently
    merged_model = model.merge_and_unload()
    
    print(f"💾 Saving merged model to {MERGED_MODEL_DIR}...")
    
    # 4. Save the Merged Model
    merged_model.save_pretrained(MERGED_MODEL_DIR, safe_serialization=True)
    
    # 5. Save the Processor/Tokenizer (CRITICAL for added tokens)
    print("💾 Saving processor and tokenizer...")
    processor = AutoProcessor.from_pretrained(
        ADAPTER_REPO_ID, 
        trust_remote_code=True,
        fix_mistral_regex=True  # Apply regex fix
    )
    processor.save_pretrained(MERGED_MODEL_DIR)
    
    # Verify files were saved
    import os
    if os.path.exists(MERGED_MODEL_DIR):
        file_count = len([f for f in os.listdir(MERGED_MODEL_DIR) if os.path.isfile(os.path.join(MERGED_MODEL_DIR, f))])
        print(f"✅ Verified: {file_count} files saved to {MERGED_MODEL_DIR}")
    else:
        raise RuntimeError(f"❌ Model directory {MERGED_MODEL_DIR} was not created!")
    
    # Commit the volume to persist changes
    # Get fresh reference to volume inside function (required for Modal)
    volume = modal.Volume.from_name("vlm-weights-merged-caption-special", create_if_missing=False)
    volume.commit()
    
    print("✅ Merge Complete! You can now serve this path.")

