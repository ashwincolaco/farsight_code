"""In-process OpenAI-compatible chat-completions endpoint over a local HF model.

Used by ``experiments/studies/servedcost.py``. It stands up
an endpoint inside the experiment process (a daemon thread) with greedy decoding,
so the experiment makes real HTTP round trips to a real model and gets real token accounting:

    prompt_tokens     = unpadded length of the chat-templated prompt
    completion_tokens = generated tokens, excluding the end-of-turn token

Requests are micro-batched (window ``WINDOW`` seconds, at most ``MAX_BATCH``
requests, and only requests with equal ``max_tokens`` batch together) so a
concurrent client gets real throughput gains the way a served engine would.
Nothing here is imported by the farsight package or by any existing harness.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BATCH = 32
WINDOW = 0.008


class _Item:
    __slots__ = ("messages", "max_tokens", "ev", "out")

    def __init__(self, messages, max_tokens):
        self.messages = messages
        self.max_tokens = max_tokens
        self.ev = threading.Event()
        self.out = None


class LocalEndpoint:
    """Loads the model and serves ``/v1/chat/completions`` on ``port``."""

    def __init__(self, model_name: str, port: int, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.port = port
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16).to(device).eval()
        self.device = device
        self.q: queue.Queue = queue.Queue()
        self.eos_ids = {self.tok.eos_token_id}
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0:
                self.eos_ids.add(i)
        self.batch_sizes: list[int] = []   # observed server-side batch sizes
        threading.Thread(target=self._worker, daemon=True).start()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    # ---------------- generation ---------------- #

    def _run_batch(self, items):
        torch = self.torch
        with torch.inference_mode():
            prompts = [self.tok.apply_chat_template(
                it.messages, tokenize=False, add_generation_prompt=True)
                for it in items]
            enc = self.tok(prompts, return_tensors="pt",
                           padding=True).to(self.device)
            n_in = enc["input_ids"].shape[1]
            gen = self.model.generate(**enc, do_sample=False,
                                      max_new_tokens=items[0].max_tokens,
                                      pad_token_id=self.tok.pad_token_id)
        for k, it in enumerate(items):
            new = gen[k, n_in:].tolist()
            cut = len(new)
            for j, t in enumerate(new):
                if t in self.eos_ids or t == self.tok.pad_token_id:
                    cut = j
                    break
            text = self.tok.decode(new[:cut], skip_special_tokens=True)
            it.out = {
                "text": text,
                "prompt_tokens": int(enc["attention_mask"][k].sum().item()),
                "completion_tokens": cut,
            }
            it.ev.set()

    def _worker(self):
        while True:
            first = self.q.get()
            batch = [first]
            deadline = time.time() + WINDOW
            while len(batch) < MAX_BATCH:
                left = deadline - time.time()
                if left <= 0:
                    break
                try:
                    batch.append(self.q.get(timeout=left))
                except queue.Empty:
                    break
            groups: dict[int, list] = {}
            for it in batch:
                groups.setdefault(it.max_tokens, []).append(it)
            for grp in groups.values():
                self.batch_sizes.append(len(grp))
                try:
                    self._run_batch(grp)
                except Exception as e:       # never strand a waiting client
                    for it in grp:
                        it.out = {"text": "", "prompt_tokens": 0,
                                  "completion_tokens": 0, "error": repr(e)}
                        it.ev.set()

    # ---------------- HTTP ---------------- #

    def _handler(self):
        endpoint = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code, payload):
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.rstrip("/").endswith("/models"):
                    self._send(200, {"object": "list", "data": [
                        {"id": endpoint.model_name, "object": "model",
                         "owned_by": "local"}]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
                mt = req.get("max_tokens") or req.get("max_completion_tokens") or 512
                it = _Item(req.get("messages") or [], int(mt))
                endpoint.q.put(it)
                it.ev.wait()
                o = it.out
                self._send(200, {
                    "id": "chatcmpl-" + uuid.uuid4().hex[:24],
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.get("model", endpoint.model_name),
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant",
                                             "content": o["text"]}}],
                    "usage": {"prompt_tokens": o["prompt_tokens"],
                              "completion_tokens": o["completion_tokens"],
                              "total_tokens": (o["prompt_tokens"]
                                               + o["completion_tokens"])},
                })

        return H
