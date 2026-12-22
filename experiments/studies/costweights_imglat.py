"""Measure mean latency of 50 yes/no vision-model calls (llava-1.6-mistral-7b).

Used only to supply the IMAGE weight of the LATENCY weight set in
experiments/studies/costweights.py. SemBench ships no raw image files in this
snapshot (only paths), so the 50 images are real natural images taken from the
ScienceQA validation split; the resolutions used are recorded.

Run:  CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/studies/costweights_imglat.py
"""
from __future__ import annotations

import io, json, os, statistics, sys, time

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "costweights_imglat.json")
SQA = dict(repo_id="derek-thomas/ScienceQA", repo_type="dataset",
           revision="f18b0a70359ebfb41f658fd564208d0355b013f4",
           filename="data/validation-00000-of-00001-6c7328ff6c84284c.parquet")
MODEL = "llava-hf/llava-v1.6-mistral-7b-hf"
N = 50
PROMPT = "Does this image contain an animal? Answer yes or no."


def main():
    t0 = time.time()
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from PIL import Image
    import torch
    from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

    df = pd.read_parquet(hf_hub_download(**SQA), columns=["image"])
    imgs = []
    for v in df["image"]:
        if v is None:
            continue
        b = v["bytes"] if isinstance(v, dict) else v
        if not b:
            continue
        try:
            im = Image.open(io.BytesIO(b)).convert("RGB")
        except Exception:
            continue
        imgs.append(im)
        if len(imgs) >= N:
            break
    assert len(imgs) == N, f"only {len(imgs)} images"
    print(f"[{time.time()-t0:.0f}s] loaded {len(imgs)} images", flush=True)

    proc = LlavaNextProcessor.from_pretrained(MODEL)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.float16, low_cpu_mem_usage=True).to("cuda:0")
    model.eval()
    print(f"[{time.time()-t0:.0f}s] model loaded", flush=True)

    def one(im):
        conv = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(conv, add_generation_prompt=True)
        inputs = proc(images=im, text=text, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=3, do_sample=False)
        return proc.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    # warm up (excluded): 3 calls
    for im in imgs[:3]:
        one(im)
    torch.cuda.synchronize()
    print(f"[{time.time()-t0:.0f}s] warmed up", flush=True)

    lat, ans = [], []
    for i, im in enumerate(imgs):
        t = time.time()
        a = one(im)
        torch.cuda.synchronize()
        lat.append(time.time() - t)
        ans.append(a.strip()[:10])
        if (i + 1) % 10 == 0:
            print(f"[{time.time()-t0:.0f}s] {i+1}/{N} mean={statistics.mean(lat)*1000:.1f}ms",
                  flush=True)

    rec = {
        "model": MODEL, "n_calls": N, "prompt": PROMPT,
        "max_new_tokens": 3, "dtype": "float16", "device": "cuda",
        "batch_size": 1, "warmup_calls_excluded": 3,
        "image_source": "ScienceQA validation split (local HF cache); SemBench "
                        "ships no raw images in this snapshot",
        "image_sizes": [list(im.size) for im in imgs],
        "mean_image_px": statistics.mean(im.size[0] * im.size[1] for im in imgs),
        "latencies_s": lat,
        "mean_latency_ms": statistics.mean(lat) * 1000,
        "median_latency_ms": statistics.median(lat) * 1000,
        "stdev_latency_ms": statistics.stdev(lat) * 1000,
        "min_latency_ms": min(lat) * 1000, "max_latency_ms": max(lat) * 1000,
        "answers_sample": ans[:5],
        "wall_seconds": time.time() - t0,
    }
    with open(OUT, "w") as f:
        json.dump(rec, f, indent=2)
    print("MEAN_MS", rec["mean_latency_ms"], flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
