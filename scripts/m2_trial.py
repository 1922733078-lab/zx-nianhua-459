#!/usr/bin/env python3
"""M2 = Qwen3-VL-8B-Instruct: load + single-image inference trial.
Single-image T1 inference sanity check for Qwen3-VL-8B-Instruct.
Writes results to stdout; caller records into logs/m2_trial.md.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import DATA_DIR, LOGS_DIR, MODELS_DIR
import json
import time
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

MODEL_DIR = str(MODELS_DIR / "M2")
IMAGE_PATH = str(DATA_DIR / "01_门神武将" / "001_举锏立姿秦琼像_IMG20260430102033.png")
QUESTION = (
    "Which category does this print belong to? (a) martial door god "
    "(b) infant/child motif (c) lady/beauty (d) civil-official deity "
    "(e) opera scene (f) auspicious non-figural. Answer with the letter."
)

def vram_mib():
    return torch.cuda.memory_allocated() / 1024**2, torch.cuda.max_memory_allocated() / 1024**2

def main():
    out = {}

    # --- GPU exclusivity check ---
    free, total = torch.cuda.mem_get_info()
    used_by_others = (total - free) / 1024**2
    out["gpu_used_before_mib"] = round(used_by_others, 1)
    out["gpu_total_mib"] = round(total / 1024**2, 1)
    print(json.dumps({"step": "gpu_check", **{k: out[k] for k in out}}, ensure_ascii=False))

    # --- Load ---
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    load_s = time.time() - t0
    alloc, peak = vram_mib()
    out["load_seconds"] = round(load_s, 1)
    out["vram_after_load_mib"] = round(alloc, 1)
    out["vram_peak_after_load_mib"] = round(peak, 1)
    print(json.dumps({"step": "loaded", **{k: out[k] for k in out}}, ensure_ascii=False))

    # --- Inference ---
    from PIL import Image
    image = Image.open(IMAGE_PATH).convert("RGB")
    out["image_size"] = list(image.size)

    messages = [
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": QUESTION}]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    gen_s = time.time() - t1
    _, peak2 = vram_mib()

    new_tokens = generated[0][inputs["input_ids"].shape[1]:]
    response = processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    n_new = int(new_tokens.shape[0])

    out["inference_seconds"] = round(gen_s, 2)
    out["new_tokens"] = n_new
    out["tokens_per_s"] = round(n_new / gen_s, 2)
    out["vram_peak_inference_mib"] = round(peak2, 1)
    out["response"] = response
    print(json.dumps({"step": "done", **out}, ensure_ascii=False, indent=2))

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOGS_DIR / "m2_trial_raw.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
