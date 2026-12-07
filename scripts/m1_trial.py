#!/usr/bin/env python3
"""M1 (JEV-27B-VL GGUF Q4_K_M) single-image trial, Phase 0.

R-condition single-image T1 sanity check.
Measures: load time, VRAM after load, VRAM peak during inference, per-call latency,
choice output + six-class probabilities (top-logprobs readout).
Writes JSON results to logs/m1_trial_raw.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import DATA_DIR, LOGS_DIR, MODELS_DIR
LOGS_DIR.mkdir(parents=True, exist_ok=True)
import base64
import json
import subprocess
import threading
import time

import llama_cpp

MODEL_PATH = str(MODELS_DIR / "M1" / "JEV-27B-VL.Q4_K_M.gguf")
MMPROJ_PATH = str(MODELS_DIR / "M1" / "JEV-27B-VL.mmproj-bf16.gguf")
IMG_SRC = str(DATA_DIR / "01_门神武将" / "001_举锏立姿秦琼像_IMG20260430102033.png")
IMG_SCALED = str(LOGS_DIR / "m1_trial_img_1344.png")
OUT_JSON = str(LOGS_DIR / "m1_trial_raw.json")

# §4.1 six-class definition text, verbatim (R condition)
R_DEFINITIONS = """(a) Martial door god: armored military figure(s) with banner-flags, painted or full-beard face,
wielding mace, whip, spear, saber, halberd or axe; single standing or mounted, or symmetric
confronting pairs (Qin Qiong / Yuchi Gong type).
(b) Infant/child motif: round-faced child(ren) with hair buns as the main subject, holding fish,
lotus, lantern or antiques; "surplus year after year" and "hundred sons" themes; armed children
still count.
(c) Lady/beauty: adult woman as the main subject, holding fan, flowers, willow branch or ruyi;
beauty portraits and spring-outing scenes.
(d) Civil-official deity: figure wearing official hat or crown and court robe, holding hu-tablet,
ruyi or gold ingot, seated or standing — wealth god, Tianguan, kitchen god, Fu-Lu-Shou, Guanyin,
Wenchang, Zhong Kui, and deities before altars.
(e) Opera scene: three or more figures in narrative interaction, generals in battle, chariot
fights and siege scenes, opera stages with title captions.
(f) Auspicious non-figural: no human subject — guardian tiger, lion, rooster, zodiac animals,
gourd and antique still-life, meridian figure charts, printing blocks and couplet fragments."""

CLASS_NAMES = ["a", "b", "c", "d", "e", "f"]

N_INSTRUCTIONS = (
    "Classify this Chinese New Year woodblock print into exactly one of six categories:\n"
    "(a) Martial door god\n"
    "(b) Infant/child motif\n"
    "(c) Lady/beauty\n"
    "(d) Civil-official deity\n"
    "(e) Opera scene\n"
    "(f) Auspicious non-figural\n\n"
    "Respond with ONLY the single lowercase letter of the chosen category."
)

R_INSTRUCTIONS = (
    "Classify this Chinese New Year woodblock print into exactly one of the six categories "
    "defined below. Apply the definitions exactly as written.\n\n"
    + R_DEFINITIONS
    + "\n\nRespond with ONLY the single lowercase letter of the chosen category."
)

class VRAMPoller:
    """Poll nvidia-smi for GPU memory used, track peak."""

    def __init__(self, interval=0.2):
        self.interval = interval
        self.peak = 0
        self.last = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip()
                mb = int(out.splitlines()[0])
                self.last = mb
                self.peak = max(self.peak, mb)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        return self.peak

def prep_image():
    from PIL import Image
    im = Image.open(IMG_SRC).convert("RGB")
    w, h = im.size
    long_side = max(w, h)
    if long_side > 1344:
        scale = 1344 / long_side
        im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    im.save(IMG_SCALED)
    return im.size

def img_data_url(path):
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return "data:image/png;base64," + b64

def extract_letter_probs(top_logprobs, letters=CLASS_NAMES):
    """Sum probabilities of first-token variants equal to target letters."""
    probs = {l: 0.0 for l in letters}
    if not top_logprobs:
        return probs, {}
    raw = {}
    for tok, logprob in top_logprobs[0].items():
        p = float(2.718281828459045 ** logprob)
        raw[tok] = p
        t = tok.strip()
        if t in probs and len(tok.strip(" ._")) <= 1:
            probs[t] += p
    return probs, raw

def main():
    results = {"model_path": MODEL_PATH, "mmproj": MMPROJ_PATH, "image": IMG_SRC}
    sz = prep_image()
    results["image_scaled_to"] = list(sz)
    print(f"[prep] image scaled to {sz}", flush=True)

    # GPU exclusivity check
    used = int(subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip())
    results["gpu_used_mb_before"] = used
    if used > 2048:
        print(f"[gpu] {used} MiB already in use - waiting up to 20 min", flush=True)
        deadline = time.time() + 20 * 60
        while time.time() < deadline:
            time.sleep(60)
            used = int(subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True).stdout.strip())
            if used <= 2048:
                break
        else:
            results["error"] = f"GPU still occupied ({used} MiB) after 20 min; trial skipped"
            Path(OUT_JSON).write_text(json.dumps(results, ensure_ascii=False, indent=2))
            sys.exit(2)

    poller = VRAMPoller()
    poller.start()

    print("[load] loading model...", flush=True)
    t0 = time.time()
    handler = llama_cpp.llama_chat_format.MTMDChatHandler(
        clip_model_path=MMPROJ_PATH, verbose=True)
    llm = llama_cpp.Llama(
        model_path=MODEL_PATH,
        n_gpu_layers=-1,
        n_ctx=8192,
        n_threads=8,
        flash_attn=True,
        verbose=True,
        chat_handler=handler,
        logits_all=True,  # required for top_logprobs readout
    )
    load_s = time.time() - t0
    results["load_seconds"] = round(load_s, 2)
    results["vram_after_load_mb"] = poller.last
    print(f"[load] done in {load_s:.1f}s, VRAM now {poller.last} MiB", flush=True)

    url = img_data_url(IMG_SCALED)

    def run_condition(name, instructions):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a six-class classification module. "
                    "Reply with exactly one lowercase letter (a, b, c, d, e, or f) "
                    "and nothing else."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": instructions},
                ],
            },
        ]
        kw = dict(
            messages=messages, max_tokens=8, temperature=0.0,
            logprobs=True, top_logprobs=20,
            enable_thinking=False,  # Qwen3.8 template: skip <think> block
        )
        t = time.time()
        try:
            out = handler(llama=llm, **kw)
        except Exception as e:
            print(f"[{name}] with logprobs failed: {e}", flush=True)
            kw.pop("logprobs"), kw.pop("top_logprobs")
            t = time.time()
            out = handler(llama=llm, **kw)
            out["_logprobs_error"] = str(e)
        dt = time.time() - t
        # OpenAI chat-style logprobs: choices[0].logprobs.content[i].top_logprobs
        choice0 = out["choices"][0]
        lp = choice0.get("logprobs") or {}
        content = lp.get("content") or []
        top = None
        if content:
            first = content[0]
            top = [{t["token"]: t["logprob"] for t in (first.get("top_logprobs") or [])}]
        text = choice0["message"]["content"]
        probs, raw = extract_letter_probs(top)
        rec = {
            "latency_seconds": round(dt, 3),
            "answer_text": text,
            "letter_probs": {k: round(v, 5) for k, v in probs.items()},
            "first_token_top20": {k: round(v, 5) for k, v in raw.items()},
            "choice": max(probs, key=probs.get),
            "usage": out.get("usage"),
        }
        print(f"[{name}] {dt:.2f}s answer={text!r} probs={rec['letter_probs']}", flush=True)
        return rec

    # first pass warms up (image encoder + prompt); record but mark as warmup
    results["N_warmup"] = run_condition("N_warmup", N_INSTRUCTIONS)
    results["N"] = run_condition("N", N_INSTRUCTIONS)
    results["R"] = run_condition("R", R_INSTRUCTIONS)
    results["R_rep"] = run_condition("R_rep", R_INSTRUCTIONS)

    results["vram_peak_mb"] = poller.stop()
    print(f"[done] VRAM peak {results['vram_peak_mb']} MiB", flush=True)

    Path(OUT_JSON).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"[done] results -> {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
