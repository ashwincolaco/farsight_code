"""Palimpzest with and without sentinel sampling on SemBench medical Q5.

Runs the ACTUAL Palimpzest package (v1.5.3) on SemBench medical
Q5 in two written filter orders, WITH sentinel sampling enabled (a gold-label
Validator supplied to Dataset.optimize_and_run) and WITHOUT it (the paper's
configuration, Dataset.run with no validator) as the control.

Everything about the dataset, the program, and the counting oracle is reused
from experiments/palimpzest_baseline.py: the same MemoryDataset schema, the same
two sem_filters, and the same in-process counting stub that answers every
semantic filter from the dataset's own gold labels keyed by the patient_id in
the prompt CONTEXT block. Only two things are added here:

  1. GoldFilterValidator: a pz.Validator subclass whose filter_score_fn scores a
     filter output against the SAME gold labels the stub answers from (1.0 if
     the operator's boolean matches gold, 0.0 otherwise). Because the score
     function is implemented, Palimpzest never falls back to its default
     LLM-judge path, so the validator itself makes zero model calls.
  2. A phase flag flipped around SentinelExecutionStrategy.execute_sentinel_plan
     so that every stub request can be attributed to the sentinel-sampling phase
     or to the final-plan execution phase.

The stub runs on its own port (not palimpzest_baseline's 8941) so this can run
alongside the other experiments; OPENAI_API_BASE is re-pointed after
importing the harness.

Run, in the Palimpzest venv:
    .venv-pz/bin/python experiments/studies/pz_sentinel.py

Writes results/studies/pz_sentinel.json after every run.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import socket
import sys
import threading
import time
import traceback
from collections import Counter
from http.server import ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, ROOT)

import palimpzest_baseline as pzb  # noqa: E402  (sets OPENAI_API_* and imports pz)

STUB_PORT = int(os.environ.get("PZ_SENTINEL_PORT", "8951"))
os.environ["OPENAI_API_BASE"] = f"http://127.0.0.1:{STUB_PORT}/v1"
os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{STUB_PORT}/v1"

import palimpzest as pz  # noqa: E402
from palimpzest.query.execution.all_sample_execution_strategy import (  # noqa: E402
    AllSamplingExecutionStrategy,
)
from palimpzest.query.execution.mab_execution_strategy import (  # noqa: E402
    MABExecutionStrategy,
)

OUT_DIR = os.path.join(ROOT, "results", "studies")
OUT_JSON = os.path.join(OUT_DIR, "pz_sentinel.json")

AUDIO_TEXT = ("The patient's lung sound recording is abnormal (shows crackles, "
              "wheezes, or another abnormality).")
XRAY_TEXT = ("The patient's chest X-ray is abnormal (shows a finding other "
             "than normal).")

# --------------------------------------------------------------------------- #
# phase attribution for stub requests
# --------------------------------------------------------------------------- #

MOA_BRANCH = {"on": True}
PHASE = {"name": "final"}
PHASE_STATS: dict = {}
_orig_record = pzb._record


def _phase_record(key: str, pk, model: str):
    _orig_record(key, pk, model)
    with pzb.LOCK:
        ph = PHASE_STATS.setdefault(PHASE["name"],
                                    {"requests": 0, "by_op": Counter(),
                                     "models": Counter()})
        ph["requests"] += 1
        ph["by_op"][key] += 1
        ph["models"][model] += 1


pzb._record = _phase_record  # StubHandler looks _record up in pzb's globals


class MoAAwareStubHandler(pzb.StubHandler):
    """palimpzest_baseline's stub plus one branch.

    When Palimpzest's optimizer picks a MixtureOfAgentsFilter, the aggregator
    prompt contains the proposer models' answers and the FILTER CONDITION but NO
    record CONTEXT block, so the harness stub cannot key it to a patient and
    counts it as an unknown request (answering FALSE). Here the aggregator is
    answered the only way it can be: by majority vote over the proposers'
    TRUE/FALSE answers, which are themselves gold-label lookups. Every other
    request shape is handled by the harness stub unchanged (the body is replayed
    into it so no parsing logic is duplicated).
    """

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        try:
            req = json.loads(raw)
        except Exception:
            req = {}
        texts = []
        for m in req.get("messages", []):
            c = m.get("content")
            if isinstance(c, str):
                texts.append(c)
            elif isinstance(c, list):
                texts.extend(b.get("text", "") for b in c
                             if isinstance(b, dict))
        user = "\n".join(texts)
        is_moa_agg = ("FILTER CONDITION:" in user
                      and "MODEL RESPONSE 1:" in user
                      and "CONTEXT:" not in user.rsplit("MODEL RESPONSE 1:", 1)[-1])
        if MOA_BRANCH["on"] and is_moa_agg:
            cond = re.findall(r"FILTER CONDITION:\s*(.+)", user)[-1].strip()
            # proposer answers are in the instance prompt, after the example
            block = user.rsplit("MODEL RESPONSE 1:", 1)[-1]
            answers = re.findall(r"ANSWER:\s*(TRUE|FALSE)", block)
            n_true = sum(a == "TRUE" for a in answers)
            verdict = "TRUE" if n_true * 2 >= len(answers) and answers else "FALSE"
            pzb._record(f"moa-aggregator: {cond}", None, req.get("model", "?"))
            content = (f"majority of {len(answers)} proposer answers.\n\n"
                       f"ANSWER: {verdict}\n---")
            body = json.dumps({
                "id": "stub", "object": "chat.completion",
                "created": int(time.time()), "model": req.get("model", "?"),
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant",
                                         "content": content}}],
                "usage": {"prompt_tokens": max(1, len(user) // 4),
                          "completion_tokens": max(1, len(content) // 4),
                          "total_tokens": max(2, (len(user) + len(content)) // 4)},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        orig_rfile = self.rfile
        self.rfile = io.BytesIO(raw)
        try:
            super().do_POST()
        finally:
            self.rfile = orig_rfile


def _reset_phase():
    PHASE_STATS.clear()
    PHASE["name"] = "final"


def _wrap_sentinel(cls):
    orig = cls.execute_sentinel_plan

    def wrapped(self, *a, **kw):
        PHASE["name"] = "sentinel"
        BOUNDARY["sentinel_start"] = dict(pzb.STATS_TOTALS())
        try:
            return orig(self, *a, **kw)
        finally:
            BOUNDARY["sentinel_end"] = dict(pzb.STATS_TOTALS())
            PHASE["name"] = "final"

    cls.execute_sentinel_plan = wrapped


BOUNDARY: dict = {}


def _stats_totals():
    with pzb.LOCK:
        return {"requests": pzb.STATS["requests"],
                "unknown_requests": pzb.STATS["unknown_requests"]}


pzb.STATS_TOTALS = _stats_totals
_wrap_sentinel(MABExecutionStrategy)
_wrap_sentinel(AllSamplingExecutionStrategy)


# --------------------------------------------------------------------------- #
# data + validator
# --------------------------------------------------------------------------- #

def load_medical():
    """Same load as palimpzest_baseline.q_medical_q5."""
    rows, gold_audio, gold_xray = [], {}, {}
    with open(pzb.MED_CSV) as f:
        for r in csv.DictReader(f):
            pid = int(r["patient_id"])
            rows.append({"patient_id": pid, "age": float(r["age"]),
                         "gender": r["gender"],
                         "smoking_history": r["smoking_history"],
                         "did_family_have_cancer":
                             float(r["did_family_have_cancer"])})
            gold_audio[pid] = r["audio_diagnosis"]
            gold_xray[pid] = r["x_ray_diagnosis"]
    return rows, gold_audio, gold_xray


class GoldFilterValidator(pz.Validator):
    """Scores an LLMFilter's boolean output against the dataset's gold labels.

    Implementing filter_score_fn means Palimpzest uses it instead of its default
    LLM-judge scorer, so the validator spends no model calls of its own; every
    call it makes is counted here.
    """

    def __init__(self, gold_fns, pk_field="patient_id"):
        super().__init__()
        self.gold_fns = gold_fns          # list of (marker, fn(pk) -> bool)
        self.pk_field = pk_field
        self.calls = 0
        self.no_rule = 0
        self.errors = 0
        self.agree = 0
        self.lock = threading.Lock()

    def filter_score_fn(self, filter_str, input_record, output):
        try:
            fn = next((f for m, f in self.gold_fns if m in filter_str), None)
            if fn is None:
                with self.lock:
                    self.no_rule += 1
                return None
            pk = int(input_record[self.pk_field])
            score = float(bool(fn(pk)) == bool(output))
            with self.lock:
                self.calls += 1
                self.agree += int(score == 1.0)
            return score
        except Exception:
            with self.lock:
                self.errors += 1
            return None


def build_dataset(rows, order):
    ds = pz.MemoryDataset(
        id="sembench-medical", vals=rows,
        schema=[{"name": "patient_id", "type": int, "desc": "patient id"},
                {"name": "age", "type": float, "desc": "patient age"},
                {"name": "gender", "type": str, "desc": "patient gender"},
                {"name": "smoking_history", "type": str,
                 "desc": "smoking history (Never / Former / Current)"},
                {"name": "did_family_have_cancer", "type": float,
                 "desc": "1.0 if family cancer history"}])
    ds = ds.filter(lambda r: r["smoking_history"] == "Never")
    for which in order:
        ds = ds.sem_filter(AUDIO_TEXT if which == "audio" else XRAY_TEXT)
    return ds


# --------------------------------------------------------------------------- #
# plan inspection
# --------------------------------------------------------------------------- #

def classify_filter(detail: str) -> str:
    if "lung sound" in detail:
        return "audio"
    if "chest X-ray" in detail:
        return "xray"
    return "nonllm"


def final_plan_info(stats):
    """Execution-ordered operator list for the final (non-sentinel) plan."""
    out = []
    for plan_id, ps in stats.plan_stats.items():
        ops = []
        for uid, op in ps.operator_stats.items():
            topo = int(uid.split("-", 1)[0])
            details = " | ".join(f"{k}={v}" for k, v in op.op_details.items())
            llm_calls = sum(getattr(r, "total_llm_calls", 0) or 0
                            for r in op.record_op_stats_lst)
            ops.append({"topo_idx": topo, "op_name": op.op_name,
                        "records_processed": len(op.record_op_stats_lst),
                        "pz_reported_llm_calls": llm_calls,
                        "model": str(op.op_details.get("model", "")),
                        "filter": str(op.op_details.get("filter", "")),
                        "op_details": details[:400]})
        ops.sort(key=lambda d: d["topo_idx"])
        out.append({"plan_id": plan_id, "operators": ops})
    return out


def llm_filter_order(plan_info):
    """The execution order of the two LLM filters in the final plan."""
    order = []
    for plan in plan_info:
        for op in plan["operators"]:
            if "LLMFilter" in op["op_name"] or "Filter" in op["op_name"]:
                tag = classify_filter(op["filter"])
                if tag in ("audio", "xray"):
                    order.append(tag)
    return order


def sentinel_plan_info(stats):
    out = []
    for plan_id, ps in stats.sentinel_plan_stats.items():
        logical = []
        for uid, phys in ps.operator_stats.items():
            entries = []
            for full_op_id, op in phys.items():
                n = len(op.record_op_stats_lst)
                if n == 0:
                    continue
                entries.append({"full_op_id": full_op_id, "op_name": op.op_name,
                                "model": str(op.op_details.get("model", "")),
                                "filter": str(op.op_details.get("filter", ""))[:120],
                                "records_processed": n,
                                "pz_reported_llm_calls": sum(
                                    getattr(r, "total_llm_calls", 0) or 0
                                    for r in op.record_op_stats_lst)})
            entries.sort(key=lambda d: -d["records_processed"])
            logical.append({"unique_logical_op_id": uid,
                            "physical_ops_executed": entries})
        out.append({"plan_id": plan_id, "logical_ops": logical})
    return out


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #

def run_one(label, order, use_validator, rows, gold_audio, gold_xray,
            cfg_kwargs=None):
    gold_fns = [("lung sound",
                 lambda pid: gold_audio[pid] not in pzb.AUDIO_NORMAL),
                ("chest X-ray",
                 lambda pid: gold_xray[pid] not in pzb.XRAY_NORMAL)]
    pzb.ACTIVE.update({"pk_field": "patient_id",
                       "filters": tuple(gold_fns), "fields": {}})
    pzb.reset_stats()
    _reset_phase()
    BOUNDARY.clear()

    ds = build_dataset(rows, order)
    cfg = pz.QueryProcessorConfig(progress=False, **(cfg_kwargs or {}))
    validator = GoldFilterValidator(gold_fns) if use_validator else None

    print(f"\n[{label}] starting (order={order}, "
          f"validator={'gold' if use_validator else 'none'})", flush=True)
    t0 = time.time()
    err = None
    try:
        if use_validator:
            out = ds.optimize_and_run(config=cfg, validator=validator)
        else:
            out = ds.run(cfg)
    except Exception as e:
        err = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        print(f"[{label}] FAILED: {e}", flush=True)
        return {"label": label, "written_order": order,
                "validator": "gold" if use_validator else "none",
                "failed": True, "error": err,
                "wall_seconds": round(time.time() - t0, 1)}
    wall = time.time() - t0
    df = out.to_df()
    stats = out.execution_stats

    with pzb.LOCK:
        by_op = {k: {"requests": v["requests"],
                     "unique_records": len(v["records"])}
                 for k, v in pzb.STATS["by_op"].items()}
        measured = {"stub_requests": pzb.STATS["requests"],
                    "unknown_requests": pzb.STATS["unknown_requests"],
                    "by_operator": by_op,
                    "models": dict(pzb.STATS["models"])}
        phases = {ph: {"requests": d["requests"],
                       "by_op": dict(d["by_op"]),
                       "models": dict(d["models"])}
                  for ph, d in PHASE_STATS.items()}

    sent_start = BOUNDARY.get("sentinel_start")
    sent_end = BOUNDARY.get("sentinel_end")
    sentinel_total = (None if sent_start is None or sent_end is None else
                      sent_end["requests"] - sent_start["requests"])
    sentinel_unknown = (None if sent_start is None or sent_end is None else
                        sent_end["unknown_requests"] - sent_start["unknown_requests"])

    gold_ids = sorted(pid for pid in gold_audio
                      if ROW_BY_PID[pid]["smoking_history"] == "Never"
                      and gold_audio[pid] not in pzb.AUDIO_NORMAL
                      and gold_xray[pid] not in pzb.XRAY_NORMAL)
    got_ids = sorted(int(x) for x in df["patient_id"].tolist()) if len(df) else []

    plan_info = final_plan_info(stats)
    order_exec = llm_filter_order(plan_info)

    entry = {
        "label": label,
        "written_order": order,
        "validator": "gold" if use_validator else "none",
        "failed": False,
        "config_overrides": dict(cfg_kwargs or {}),
        "stub_moa_aggregator_branch": MOA_BRANCH["on"],
        "wall_seconds": round(wall, 1),
        "rows_out": len(df),
        "answer_ids": got_ids,
        "gold_ids": gold_ids,
        "answer_match_gold": got_ids == gold_ids,
        "measured": measured,
        "phase_requests": phases,
        "sentinel_phase_stub_requests": sentinel_total,
        "sentinel_phase_unknown_requests": sentinel_unknown,
        "final_phase_stub_requests": (None if sentinel_total is None else
                                      measured["stub_requests"] - sentinel_total),
        "final_plan_llm_filter_execution_order": order_exec,
        "reordered_vs_written": (order_exec != [o for o in order]
                                 if len(order_exec) == len(order) else None),
        "final_plans": plan_info,
        "sentinel_plans": sentinel_plan_info(stats),
        "pz_execution_stats": {
            "optimization_time_s": round(stats.optimization_time, 2),
            "optimization_cost_usd": stats.optimization_cost,
            "plan_execution_time_s": round(stats.plan_execution_time, 2),
            "plan_execution_cost_usd": stats.plan_execution_cost,
            "total_execution_cost_usd": stats.total_execution_cost,
            "final_plan_strs": dict(stats.plan_strs),
            "sentinel_plan_strs": dict(stats.sentinel_plan_strs),
        },
    }
    if validator is not None:
        entry["validator_stats"] = {
            "gold_score_calls": validator.calls,
            "scores_agreeing_with_gold": validator.agree,
            "calls_with_no_gold_rule": validator.no_rule,
            "errors": validator.errors,
            "validator_llm_calls": 0,
        }
    print(f"[{label}] stub_requests={measured['stub_requests']} "
          f"(sentinel={sentinel_total}, final={entry['final_phase_stub_requests']}) "
          f"unknown={measured['unknown_requests']} rows_out={len(df)} "
          f"match_gold={entry['answer_match_gold']} "
          f"exec_order={order_exec} wall={round(wall, 1)}s", flush=True)
    for op, c in by_op.items():
        print(f"    {op[:70]}: requests={c['requests']} "
              f"unique={c['unique_records']}", flush=True)
    return entry


ROW_BY_PID: dict = {}


def port_free(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def main():
    if not port_free(STUB_PORT):
        raise SystemExit(f"port {STUB_PORT} busy; set PZ_SENTINEL_PORT")
    srv = ThreadingHTTPServer(("127.0.0.1", STUB_PORT), MoAAwareStubHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"stub listening on 127.0.0.1:{STUB_PORT}", flush=True)

    # optional smoke-test knobs: limit=N (subsample rows), only=label,label
    limit, only = None, None
    for arg in sys.argv[1:]:
        if arg.startswith("limit="):
            limit = int(arg.split("=", 1)[1])
        elif arg.startswith("only="):
            only = arg.split("=", 1)[1].split(",")

    rows, gold_audio, gold_xray = load_medical()
    if limit is not None:
        rows = rows[:limit]
        keep = {r["patient_id"] for r in rows}
        gold_audio = {k: v for k, v in gold_audio.items() if k in keep}
        gold_xray = {k: v for k, v in gold_xray.items() if k in keep}
    ROW_BY_PID.update({r["patient_id"]: r for r in rows})
    print(f"loaded {len(rows)} patients from {pzb.MED_CSV}", flush=True)

    import importlib.metadata as md
    out = {
        "name": "pz_sentinel",
        "question": "does enabling Palimpzest sentinel sampling "
                    "(a validator) let its optimizer reorder the two semantic "
                    "filters of SemBench medical Q5, and at what call cost?",
        "provenance": {
            "system": "Palimpzest (mitdbg/palimpzest pip package)",
            "palimpzest_version": md.version("palimpzest"),
            "litellm_version": md.version("litellm"),
            "dataset": f"SemBench medical, {len(rows)} patients ({pzb.MED_CSV})",
            "program": "MemoryDataset >> filter(smoking_history=='Never') "
                       "[non-LLM UDF] >> sem_filter(A) >> sem_filter(B)",
            "oracle": "experiments/palimpzest_baseline.py counting stub "
                      "(OpenAI chat-completions shape, answers every semantic "
                      "filter from the dataset's gold labels keyed by the "
                      "patient_id in the prompt CONTEXT block)",
            "control_config": "QueryProcessorConfig(progress=False), "
                              "Dataset.run(): pareto optimizer, MaxQuality "
                              "policy, parallel execution, no validator => "
                              "sentinel_execution_strategy resolves to None",
            "sentinel_config": "QueryProcessorConfig(progress=False), "
                               "Dataset.optimize_and_run(validator=...): same "
                               "defaults, but a validator is supplied so "
                               "sentinel_execution_strategy 'auto' resolves to "
                               "MAB, with defaults k=6, j=4, sample_budget=100, "
                               "seed=42; train_dataset defaults to the root "
                               "MemoryDataset",
            "validator": "GoldFilterValidator(pz.Validator) whose "
                         "filter_score_fn scores the operator's boolean against "
                         "the same gold labels the stub answers from; because "
                         "the hook is implemented, PZ never uses its default "
                         "LLM-judge, so the validator spends 0 model calls",
            "stub_extension": "MoAAwareStubHandler: when PZ picks a "
                              "MixtureOfAgentsFilter, its aggregator prompt has "
                              "no record CONTEXT block, so the harness stub "
                              "cannot key it to a patient. This subclass "
                              "answers the aggregator by majority vote over the "
                              "proposers' (gold) TRUE/FALSE answers and counts "
                              "it under a 'moa-aggregator: <condition>' key; "
                              "every other request shape is replayed into the "
                              "unmodified harness stub.",
            "phase_attribution": "SentinelExecutionStrategy.execute_sentinel_plan "
                                 "is wrapped to flip a phase flag, so each stub "
                                 "request is attributed to sentinel sampling or "
                                 "final-plan execution",
            "stub_port": STUB_PORT,
            "gpu_used": False,
        },
        "runs": {},
        "caveats": [
            "The counting stub answers every semantic call from the dataset's "
            "gold labels, so every physical operator that Palimpzest samples "
            "scores perfect quality. Call counts are therefore structural "
            "(they depend on plan shape, not on model accuracy); with a real "
            "model the optimizer's quality estimates, and hence its plan "
            "choice, could differ.",
            "The validator is an oracle built from the same gold labels: it is "
            "the most favourable sentinel signal possible, it is never wrong, "
            "and it costs 0 model calls. A real Palimpzest user supplies "
            "either labelled training data or PZ's default LLM judge, whose "
            "calls are not counted here.",
            "sample_budget=100, k=6, j=4, seed=42 are Palimpzest's defaults; a "
            "larger sample budget would spend more sentinel calls.",
            "One run per configuration, single seed. Variability of the MAB "
            "sampler's plan choice across seeds is not measured.",
            "The machine was running other experiments concurrently, so "
            "wall-clock seconds are not comparable across runs or to the "
            "paper; only the call counts are.",
            "Under Palimpzest's default operator flags the optimizer may pick "
            "multi-call physical operators (mixture-of-agents, "
            "critique-and-refine), which changes calls per record as well as "
            "filter order. The 'plain' runs disable those flags "
            "(allow_mixtures / allow_critic / allow_rag_reduction / "
            "allow_split_merge all False) so that the sentinel and control "
            "runs use the same single-call LLMFilter and only the order "
            "differs.",
            "No Farsight run is part of this experiment, so there is no "
            "Farsight-vs-Offline assertion to make; every Palimpzest answer is "
            "checked against the gold answer set computed from the same CSV "
            "(answer_match_gold), which is the identical ground truth the "
            "paper's Offline baseline computes.",
        ],
    }
    os.makedirs(OUT_DIR, exist_ok=True)

    # plain = only single-call LLMFilter implementations are available, so the
    # sentinel and control runs use the SAME physical operator class and any
    # difference in call counts is due to filter order alone.
    PLAIN = {"allow_mixtures": False, "allow_critic": False,
             "allow_rag_reduction": False, "allow_split_merge": False,
             "allow_bonded_query": True, "allow_model_selection": True}
    plan = [
        ("control_audio_first", ["audio", "xray"], False, None),
        ("control_xray_first", ["xray", "audio"], False, None),
        ("sentinel_audio_first", ["audio", "xray"], True, None),
        ("sentinel_xray_first", ["xray", "audio"], True, None),
        ("control_plain_audio_first", ["audio", "xray"], False, PLAIN),
        ("control_plain_xray_first", ["xray", "audio"], False, PLAIN),
        ("sentinel_plain_audio_first", ["audio", "xray"], True, PLAIN),
        ("sentinel_plain_xray_first", ["xray", "audio"], True, PLAIN),
    ]
    if only:
        plan = [p for p in plan if p[0] in only]
    out_json = OUT_JSON
    if limit is not None:
        out["provenance"]["SMOKE_TEST"] = f"limit={limit} only={only}"
        out_json = os.path.join(OUT_DIR, "pz_sentinel_smoke.json")
    elif os.path.exists(out_json):
        # merge new runs into an existing results file (resume / extend)
        with open(out_json) as f:
            prev = json.load(f)
        out["runs"].update(prev.get("runs", {}))
        print(f"merging into existing {out_json} "
              f"({len(out['runs'])} prior runs)", flush=True)
    t_all = time.time()
    for label, order, use_val, cfg_kwargs in plan:
        entry = run_one(label, order, use_val, rows, gold_audio, gold_xray,
                        cfg_kwargs)
        out["runs"][label] = entry
        out["total_wall_seconds"] = round(time.time() - t_all, 1)
        with open(out_json, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"wrote {out_json}", flush=True)

    print(f"\ndone in {out['total_wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
