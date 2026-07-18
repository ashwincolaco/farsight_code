"""Counting stub for iPDB's LLM API (OpenAI chat-completions shape).

iPDB (purduedb/iPDB, arXiv:2601.16432) calls POST {base}chat/completions with a
batched prompt ("Respond with a JSON object for each the following N inputs")
and a response_format json_schema whose output_array items carry the extracted
attribute names/types (see third_party/predictors/llm_api/llm_batching.cpp and
llm_grammar.cpp in their repo). This stub speaks exactly that protocol, answers
from the benchmark's own gold labels (movie.genre / movie.lang /
review.sentiment keyed by the input text), and counts both API requests and
input tuples per attribute set, so iPDB's model-invocation counts are MEASURED,
not modeled.

Control endpoints: GET /stats, POST /reset.

Run: .venv/bin/python experiments/ipdb_stub_server.py [port]
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DATA = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "ipdb", "semantic_benchmark", "data")

# ---- gold label lookup tables, keyed by the text iPDB embeds in the prompt ----
csv.field_size_limit(10 ** 9)

def load_gold():
    title2lang, title2genre, id2movie = {}, {}, {}
    with open(f"{DATA}/movie.csv") as f:
        for r in csv.DictReader(f):
            title2lang[r["title"]] = r["lang"] or "Unknown"
            title2genre[r["title"]] = r["genre"] or "Unknown"
            id2movie[r["id"]] = r
    review2neg = {}
    with open(f"{DATA}/review.csv") as f:
        for r in csv.DictReader(f):
            review2neg[r["review"]] = (r["sentiment"] == "NEGATIVE")
    plot2genre = {}
    info_plot = None
    with open(f"{DATA}/info_type.csv") as f:
        for r in csv.DictReader(f):
            if r["info"] == "plot":
                info_plot = r["id"]
    with open(f"{DATA}/movie_info.csv") as f:
        for r in csv.DictReader(f):
            if r["info_type_id"] == info_plot:
                m = id2movie.get(r["movie_id"])
                plot2genre[r["info"]] = (m["genre"] if m and m["genre"] else "Unknown")
    return title2lang, title2genre, plot2genre, review2neg


TITLE2LANG, TITLE2GENRE, PLOT2GENRE, REVIEW2NEG = load_gold()

LOCK = threading.Lock()
STATS = {"requests": 0, "tuples": 0, "by_attrs": {}, "unparsed_inputs": 0}

def unsql(v: str) -> str:
    if len(v) >= 2 and v[0] == "'" and v[-1] == "'":
        return v[1:-1].replace("''", "'")
    return v


def answer(attrs: dict, inputs: dict) -> dict:
    """Gold-label answer for one input row. attrs: name -> json type."""
    out = {}
    for name, typ in attrs.items():
        n = name.lower()
        if n == "genre":
            key = inputs.get("plot") or inputs.get("info") or inputs.get("title")
            out[name] = PLOT2GENRE.get(key, TITLE2GENRE.get(key, "Unknown"))
        elif n in ("language", "lang"):
            key = inputs.get("title")
            out[name] = TITLE2LANG.get(key, "Unknown")
        elif n in ("negative", "is_negative"):
            key = inputs.get("review")
            out[name] = bool(REVIEW2NEG.get(key, False))
        elif n in ("is_hindi", "hindi"):
            key = inputs.get("title")
            out[name] = TITLE2LANG.get(key) == "Hindi"
        elif typ == "boolean":
            out[name] = False
        elif typ in ("integer", "number"):
            out[name] = 0
        else:
            out[name] = "Unknown"
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("stats"):
            with LOCK:
                self._send(200, json.loads(json.dumps(STATS)))
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/").endswith("reset"):
            with LOCK:
                STATS.update({"requests": 0, "tuples": 0, "by_attrs": {}, "unparsed_inputs": 0})
            self._send(200, {"ok": True})
            return
        if not self.path.rstrip("/").endswith("chat/completions"):
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n))
        user = next(m["content"] for m in req["messages"] if m["role"] == "user")

        rf = req.get("response_format") or {}
        schema = (rf.get("json_schema") or {}).get("schema") or {}
        batched = "output_array" in (schema.get("properties") or {})
        if batched:
            items = schema["properties"]["output_array"]["items"]
            attrs = {k: v.get("type", "string")
                     for k, v in (items.get("properties") or {}).items()}
            # each input row is "{col = `<sql-literal>`, col2 = `...`, },\n"
            body = user.split("inputs:\n[", 1)[-1]
            rows = []
            for b in re.findall(r"\{(.*?), \},\n", body, re.S):
                d = {}
                for cm in re.finditer(r"(\w+) = `(.*?)`(?:, |$)", b, re.S):
                    d[cm.group(1)] = unsql(cm.group(2))
                rows.append(d)
            m = re.search(r"following (\d+) inputs", user)
            n_rows = int(m.group(1)) if m else len(rows)
            if len(rows) != n_rows:
                with LOCK:
                    STATS["unparsed_inputs"] += abs(n_rows - len(rows))
                while len(rows) < n_rows:
                    rows.append({})
                rows = rows[:n_rows]
            out = [answer(attrs, r) for r in rows]
            content = json.dumps({"output_array": out})
        else:
            attrs = {k: v.get("type", "string")
                     for k, v in (schema.get("properties") or {}).items()}
            mrow = {cm.group(1): unsql(cm.group(2))
                    for cm in re.finditer(r"(\w+) = `(.*?)`(?:;\n|, |$)", user, re.S)}
            n_rows = 1
            content = json.dumps(answer(attrs, mrow))

        with LOCK:
            STATS["requests"] += 1
            STATS["tuples"] += n_rows
            key = ",".join(sorted(attrs)) or "?"
            ba = STATS["by_attrs"].setdefault(key, {"requests": 0, "tuples": 0})
            ba["requests"] += 1
            ba["tuples"] += n_rows

        self._send(200, {
            "id": "stub", "object": "chat.completion", "model": req.get("model", "stub"),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": max(1, len(user) // 4),
                      "completion_tokens": max(1, len(content) // 4),
                      "total_tokens": max(2, (len(user) + len(content)) // 4)},
        })


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8917
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"stub listening on 127.0.0.1:{port}", flush=True)
    srv.serve_forever()
