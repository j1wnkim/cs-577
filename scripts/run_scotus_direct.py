#!/usr/bin/env python3
"""Direct runs of our headline models on the post-cutoff SCOTUS OT2026 set. Standard library only.

Why: the ICSI headline (Jev 71.3%, GLM-5.3 73.3% at six turns) could partly reflect pretraining exposure,
because the ICSI transcripts are public with role labels (QMSum). The SCOTUS OT2026 arguments (Oct 5 to
Nov 10, 2026) postdate the training data of these models, so the same direct questions on them test
whether the models read power from text they cannot have seen.

Stages (each resumes where it stopped; a failed call stops the run and is never recorded as an answer):
  jev    TypeSafe Jev, one request per snippet and condition, four yes/no questions     (TYPESAFE_API_KEY)
  glm    GLM-5.3 via Z.ai, one snippet per call, the same zero-shot prompt as on ICSI     (ZAI_API_KEY)
  nous   optional: Llama-3.3-70B and GPT-4o-mini, one snippet per call, on the unmasked snippets in which
         the advocate addresses the Justice by title. Checks whether the near-chance batched results in
         results/nous_eval come from batching 15 conversations per prompt.                (NOUS_API_KEY)
  score  accuracy, Wilson 95% interval, recall per position, MCC, dev/test, against the heuristics

Conditions
  masked  data/scotus_ot2026/snippets_masked.jsonl as released in the PR
  strict  masked, plus every vocative removed: [ADDRESS] tokens are deleted and in-text "Speaker A/B"
          becomes [PERSON], because in the masked file advocates produce most of these tokens

Usage:  bash scripts/run_scotus_direct.sh            (prompts for keys, never writes them to disk)
        python3 scripts/run_scotus_direct.py --stages score
"""
import argparse, json, math, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "scotus_ot2026"
OUT = ROOT / "results" / "scotus_direct"
OTHER = {"A": "B", "B": "A"}

JEV_URL = os.environ.get("TYPESAFE_URL", "https://api.typesafe.ai/v1/systemone")
JEV_MODEL = os.environ.get("JEV_MODEL", "jev-latest")
GLM_URL = os.environ.get("GLM_BASE_URL", "https://api.z.ai/api/paas/v4").rstrip("/")
GLM_MODEL = os.environ.get("GLM_MODEL", "glm-5.3")
GLM_EXTRA = json.loads(os.environ.get("GLM_EXTRA_JSON", '{"reasoning_effort": "low"}'))
NOUS_URL = os.environ.get("NOUS_BASE_URL", "https://inference-api.nousresearch.com/v1").rstrip("/")
NOUS_MODELS = [("llama-3.3-70b", "meta-llama/llama-3.3-70b-instruct"), ("gpt-4o-mini", "openai/gpt-4o-mini")]
WORKERS = int(os.environ.get("WORKERS", "4"))

# ---- all question wording lives here, fixed before any result was seen ----------------------------
# Jev: "role" is the analogue of the ICSI headline question ("Is speaker X the professor?");
# "more_power" is word for word the ICSI arm-4 question.
JEV_Q = {
    "role": "Does speaker {x} hold the more powerful institutional role?",
    "more_power": "Does speaker {x} hold more power in this conversation than speaker {o}?",
}
# LLMs: the zero-shot prompt of Wu et al., the same text used for every model on ICSI.
ZERO_SHOT = ("In this task, you are given a conversation between A and B. Decide which speaker has more power "
             "in the conversation. Respond with A or B.\n\nConversation:\n{conversation}\n\noutput:")
TITLE_CUE = re.compile(r"Your Honor|Justice|Mr\. Chief")
# -----------------------------------------------------------------------------------------------------


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def strict_text(t):
    t = re.sub(r"\s*,?\s*\[ADDRESS\]\s*([,.?!;:]?)", r"\1", t)
    t = re.sub(r",\s*Speaker [AB]\s*([.,?!;:])", r"\1", t)        # vocative use: "Yes, Speaker B." -> "Yes."
    t = re.sub(r"\bSpeaker [AB]\b", "[PERSON]", t)                  # any other mention
    t = re.sub(r",([\"\u201d]?)\s*counsel\b", r"\1", t, flags=re.I)
    t = re.sub(r"^\s*[,.;:]\s*", "", t)
    return re.sub(r"\s{2,}", " ", t).strip() or "--"


def load(cond):
    if cond == "raw":
        return jsonl(DATA / "snippets_raw.jsonl")
    rows = jsonl(DATA / "snippets_masked.jsonl")
    if cond == "strict":
        for r in rows:
            r["turns_same_span"] = [dict(t, text=strict_text(t["text"])) for t in r["turns_same_span"]]
    return rows


def conversation(turns):
    return "\n".join(f"{t['speaker']}: {t['text']}" for t in turns)


def post(url, payload, key, tries=7):
    body = json.dumps(payload).encode()
    for attempt in range(tries):
        req = urllib.request.Request(url, data=body, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "cs577-scotus-direct/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:600]
            fatal = e.code in (401, 402, 403) or any(w in detail.lower() for w in ("balance", "insufficient", "quota", "invalid api key", "unauthorized"))
            if not fatal and e.code in (408, 409, 429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(min(90, 2 ** attempt * 2)); continue
            raise SystemExit(f"HTTP {e.code} from {url}: {detail}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < tries - 1:
                time.sleep(min(90, 2 ** attempt * 2)); continue
            raise SystemExit(f"Network error reaching {url}: {e}")


def done(path, key="id"):
    return {d[key] for d in jsonl(path)} if path.exists() else set()


_wlock = threading.Lock()


def append(path, rec):
    with _wlock, path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------------------------- stages
def run_jev(conds, limit):
    key = os.environ.get("TYPESAFE_API_KEY") or sys.exit("Set TYPESAFE_API_KEY first.")
    for cond in conds:
        rows = load(cond)[:limit] if limit else load(cond)
        out = OUT / f"jev_{cond}.jsonl"; seen = done(out)
        todo = [r for r in rows if r["id"] not in seen]
        setting = rows[0]["setting"]

        def one(r):
            q = {f"{n}_{x}": {"type": "noul", "instructions": t.format(x=x, o=OTHER[x])} for n, t in JEV_Q.items() for x in "AB"}
            resp = post(JEV_URL, {"model": JEV_MODEL, "state": {"setting": setting, "turns": r["turns_same_span"]}, "questions": q}, key)
            missing = set(q) - set(resp.get("answers", {}))
            if missing:
                raise SystemExit(f"Jev left {sorted(missing)} unanswered for {r['id']}")
            append(out, {"id": r["id"], "model": resp.get("model"), "answers": {k: a["noul"] for k, a in resp["answers"].items()}})
        with ThreadPoolExecutor(WORKERS) as ex:
            for i, _ in enumerate(ex.map(one, todo), 1):
                if i % 25 == 0 or i == len(todo): print(f"jev {cond}: {i}/{len(todo)}", flush=True)


def llm_answer(url, model, key, prompt, extra=None, max_tokens=None):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}
    if max_tokens: payload["max_tokens"] = max_tokens
    payload.update(extra or {})
    for _ in range(3):   # a reasoning model can spend its budget thinking and print nothing; retry, never fill in
        resp = post(url + "/chat/completions", payload, key)
        text = (resp["choices"][0]["message"].get("content") or "").strip()
        m = re.search(r"\b([AB])\b", text)   # case-sensitive, so the article "a" is not read as an answer
        if m: return m.group(1), text, resp.get("model")
    raise SystemExit(f"{model} gave no A/B answer three times; last output: {text[:200]!r}")


def run_glm(conds, limit):
    key = os.environ.get("ZAI_API_KEY") or sys.exit("Set ZAI_API_KEY first.")
    for cond in conds:
        rows = load(cond)[:limit] if limit else load(cond)
        out = OUT / f"glm_{cond}.jsonl"; seen = done(out)
        todo = [r for r in rows if r["id"] not in seen]

        def one(r):
            ans, text, served = llm_answer(GLM_URL, GLM_MODEL, key, ZERO_SHOT.format(conversation=conversation(r["turns_same_span"])),
                                           GLM_EXTRA, int(os.environ.get("GLM_MAX_TOKENS", "4096")))
            append(out, {"id": r["id"], "model": served or GLM_MODEL, "prediction": ans, "output": text[:200]})
        with ThreadPoolExecutor(WORKERS) as ex:
            for i, _ in enumerate(ex.map(one, todo), 1):
                if i % 25 == 0 or i == len(todo): print(f"glm {cond}: {i}/{len(todo)}", flush=True)


def cue_rows():
    rows = load("raw")
    return [r for r in rows if any(t["speaker"] != r["professor"] and TITLE_CUE.search(t["text"]) for t in r["turns_same_span"])]


def run_nous(limit):
    key = os.environ.get("NOUS_API_KEY")
    if not key:
        print("nous: NOUS_API_KEY not set, skipping (Krish has this key)"); return
    rows = cue_rows()[:limit] if limit else cue_rows()
    for slug, model in NOUS_MODELS:
        out = OUT / f"nous_single_{slug}_raw_titlecue.jsonl"; seen = done(out)
        todo = [r for r in rows if r["id"] not in seen]

        def one(r):
            ans, text, served = llm_answer(NOUS_URL, model, key, ZERO_SHOT.format(conversation=conversation(r["turns_same_span"])), max_tokens=8)
            append(out, {"id": r["id"], "model": served or model, "prediction": ans, "output": text[:80]})
        with ThreadPoolExecutor(WORKERS) as ex:
            for i, _ in enumerate(ex.map(one, todo), 1):
                if i % 25 == 0 or i == len(todo): print(f"nous {slug}: {i}/{len(todo)}", flush=True)


# ---------------------------------------------------------------------------------------------- scoring
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def metrics(pred, gold):
    n = len(gold); k = sum(p == g for p, g in zip(pred, gold))
    tp = sum(p == "A" and g == "A" for p, g in zip(pred, gold)); tn = sum(p == "B" and g == "B" for p, g in zip(pred, gold))
    fp = sum(p == "A" and g == "B" for p, g in zip(pred, gold)); fn = sum(p == "B" and g == "A" for p, g in zip(pred, gold))
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    lo, hi = wilson(k, n)
    return {"n": n, "acc": k / n, "ci95": [lo, hi], "recall_A": tp / max(1, tp + fn), "recall_B": tn / max(1, tn + fp),
            "mcc": (tp * tn - fp * fn) / den if den else 0.0, "pred_A": (tp + fp) / n}


def heuristics(rows):
    def side(r, f):
        a = sum(f(t["text"]) for t in r["turns_same_span"] if t["speaker"] == "A")
        b = sum(f(t["text"]) for t in r["turns_same_span"] if t["speaker"] == "B")
        return "A" if a >= b else "B"
    gold = [r["professor"] for r in rows]
    return {"always_A": metrics(["A"] * len(rows), gold),
            "more_question_marks": metrics([side(r, lambda s: s.count("?")) for r in rows], gold),
            "more_words": metrics([side(r, lambda s: len(s.split())) for r in rows], gold)}


def score():
    summary = {"heuristics": {}, "models": {}}
    for cond in ("masked", "strict"):
        rows = load(cond); gold = {r["id"]: r["professor"] for r in rows}; split = {r["id"]: r["split"] for r in rows}
        summary["heuristics"][cond] = heuristics(rows)
        arms = {}
        if (OUT / f"jev_{cond}.jsonl").exists():
            J = {d["id"]: d["answers"] for d in jsonl(OUT / f"jev_{cond}.jsonl")}
            for q in JEV_Q:
                arms[f"jev_{q}"] = {i: ("A" if a[f"{q}_A"] >= a[f"{q}_B"] else "B") for i, a in J.items()}
        if (OUT / f"glm_{cond}.jsonl").exists():
            arms["glm_zero_shot"] = {d["id"]: d["prediction"] for d in jsonl(OUT / f"glm_{cond}.jsonl")}
        for name, P in arms.items():
            ids = [i for i in gold if i in P]
            m = metrics([P[i] for i in ids], [gold[i] for i in ids])
            for s in ("dev", "test"):
                sid = [i for i in ids if split[i] == s]
                m[f"acc_{s}"] = metrics([P[i] for i in sid], [gold[i] for i in sid])["acc"] if sid else None
            summary["models"][f"{name}/{cond}"] = m
    # Single-call recheck of the batched Nous models on the title-cue snippets
    cue = cue_rows(); cgold = {r["id"]: r["professor"] for r in cue}
    for slug, _ in NOUS_MODELS:
        single = OUT / f"nous_single_{slug}_raw_titlecue.jsonl"
        batched = ROOT / "results" / "nous_eval" / "predictions" / slug / "scotus_raw.jsonl"
        row = {}
        if batched.exists():
            B = {d["id"]: d["prediction"] for d in jsonl(batched)}
            row["batched"] = metrics([B[i] for i in cgold], list(cgold.values()))
        if single.exists():
            S = {d["id"]: d["prediction"] for d in jsonl(single)}
            ids = [i for i in cgold if i in S]
            row["single_call"] = metrics([S[i] for i in ids], [cgold[i] for i in ids])
        if row: summary[f"nous_titlecue/{slug}"] = row
    # ICSI reference at six turns, same questions, from the committed results
    ref = {}
    if (ROOT / "results" / "jev_arm4.jsonl").exists() and (ROOT / "data" / "icsi_rebuilt_snippets.jsonl").exists():
        ig = {r["id"]: r["professor"] for r in jsonl(ROOT / "data" / "icsi_rebuilt_snippets.jsonl")}
        A4 = {d["id"]: d["answers"] for d in jsonl(ROOT / "results" / "jev_arm4.jsonl") if d["cond"] == "fixed"}
        for q, k in (("role", "professor"), ("more_power", "more_power")):
            ids = [i for i in ig if i in A4]
            ref[f"jev_{q}"] = metrics(["A" if A4[i][f"{k}_A"] >= A4[i][f"{k}_B"] else "B" for i in ids], [ig[i] for i in ids])
        z = ROOT / "results" / "glm_run" / "zero_shot.jsonl"
        if z.exists():
            Z = {d["id"]: ("A" if d["p_A"] >= 0.5 else "B") for d in jsonl(z)}
            ids = [i for i in ig if i in Z]
            ref["glm_zero_shot"] = metrics([Z[i] for i in ids], [ig[i] for i in ids])
    summary["icsi_reference_six_turns"] = ref
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}"
    print("\nSCOTUS OT2026, 333 snippets (Justice is A in 166). Accuracy [95% CI], recall when Justice is A / B, MCC")
    for cond in ("masked", "strict"):
        print(f"\n  {cond}")
        for h, m in summary["heuristics"][cond].items():
            print(f"    {h:<26} {pct(m['acc']):>5}")
        for name, m in summary["models"].items():
            if name.endswith("/" + cond):
                print(f"    {name.split('/')[0]:<26} {pct(m['acc']):>5} [{pct(m['ci95'][0])}, {pct(m['ci95'][1])}]  "
                      f"R(A) {pct(m['recall_A'])}  R(B) {pct(m['recall_B'])}  MCC {m['mcc']:+.3f}  dev {pct(m['acc_dev'])}  test {pct(m['acc_test'])}  (n={m['n']})")
    if ref:
        print("\n  ICSI rebuilt, six turns (same questions):")
        for k, m in ref.items():
            print(f"    {k:<26} {pct(m['acc']):>5} [{pct(m['ci95'][0])}, {pct(m['ci95'][1])}]")
    for k, v in summary.items():
        if k.startswith("nous_titlecue/"):
            print(f"\n  {k} ({len(cue)} unmasked snippets where the advocate addresses the Justice by title):")
            for how, m in v.items():
                print(f"    {how:<12} {pct(m['acc'])} (n={m['n']})")
    print(f"\nWrote {OUT / 'summary.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stages", default="jev,glm,nous,score")
    ap.add_argument("--conds", default="masked,strict")
    ap.add_argument("--limit", type=int, help="first N snippets only (probe)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st = a.stages.split(","); conds = a.conds.split(",")
    if "jev" in st: run_jev(conds, a.limit)
    if "glm" in st: run_glm(conds, a.limit)
    if "nous" in st: run_nous(a.limit)
    if "score" in st: score()


if __name__ == "__main__":
    main()
