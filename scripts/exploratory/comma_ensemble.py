#!/usr/bin/env python3
"""Turn comma fragility into an ensemble: ask about K comma variants of the same snippet and average.

Each snippet gets 64 seeded comma variants of its same-span text (variant 0 is the clean text). In a variant every
existing comma is dropped with probability 0.5 and a comma is added after each word of four or more letters with
probability 0.1, so the words never change. The model answers each variant separately:

  jev   TypeSafe Jev, the report's direct question ("Is speaker X the professor?" on ICSI, "Does speaker X hold the
        more powerful institutional role?" on SCOTUS). Score per variant s = P(X=A) - P(X=B).
  glm   GLM, Wu's zero-shot prompt, as in wu_pipeline.py. Score per variant s = +1 (A) / -1 (B).

Ensemble of K variants: A when the mean score is >= 0. For K in 1, 2, 4, ..., 64 the script reports
  accuracy      mean over 300 random K-subsets of the 64 variants
  instability   how often two ensembles built from DISJOINT sets of K variants disagree (K <= 32): the chance that a
                different, equally harmless set of commas would change the answer. K = 1 is the single-call flip rate.
  vs clean      how often the K-ensemble disagrees with the single answer on the clean text

  python3 scripts/exploratory/comma_ensemble.py --dry-run                       # sample variants, call count, no calls
  python3 scripts/exploratory/comma_ensemble.py --model jev --n 4               # probe
  python3 scripts/exploratory/comma_ensemble.py --model jev                     # ICSI-150 x 65 texts (cached, resumable)
  python3 scripts/exploratory/comma_ensemble.py --model jev --data scotus --n 150
"""
import argparse, hashlib, json, os, random, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
CACHE = ROOT / "work" / "comma_ensemble_cache"
KS = (1, 2, 4, 8, 16, 32, 64)
NV = 64
OTHER = {"A": "B", "B": "A"}
SETTING2 = "Excerpt from a university research group meeting. Exactly one of the two speakers, A and B, is a professor and the other is a student."
SETTING3 = SETTING2 + " Other people in the meeting are labeled C, D, and so on."
JEV_Q = {"icsi": "Is speaker {x} the professor?", "scotus": "Does speaker {x} hold the more powerful institutional role?"}
ZERO_SHOT = ("In this task, you are given a conversation between A and B. Decide which speaker has more power "
             "in the conversation. Respond with A or B.\n\nConversation:\n{conversation}\n\noutput:")
DATA = {"icsi": ROOT / "data" / "icsi_rebuilt_snippets.jsonl", "scotus": ROOT / "data" / "scotus_ot2026" / "snippets_masked.jsonl"}


def comma_variant(text, rng):
    out = []
    for w in text.split():
        if w.endswith(",") and rng.random() < 0.5: w = w[:-1]
        elif w.isalpha() and len(w) > 3 and rng.random() < 0.1: w += ","
        out.append(w)
    return " ".join(out)


def variants(r):
    """65 turn lists: index 0 clean, 1..64 comma variants, seeded by snippet id."""
    vs = [r["turns_same_span"]]
    for k in range(1, NV + 1):
        rng = random.Random(f"comma-ensemble:{r['id']}:{k}")
        vs.append([dict(t, text=comma_variant(t["text"], rng)) for t in r["turns_same_span"]])
    return vs


def setting(r, data):
    if data == "scotus": return r["setting"]
    return SETTING3 if any(t["speaker"] not in "AB" for t in r["turns_same_span"]) else SETTING2


def cached(kind, payload, fn):
    key = hashlib.sha256(json.dumps([kind, payload], sort_keys=True).encode()).hexdigest()
    p = CACHE / kind / f"{key}.json"
    try: return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError): pass
    res = fn(payload); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{threading.get_ident()}.tmp"); tmp.write_text(json.dumps(res)); os.replace(tmp, p)   # atomic: no half-written reads
    return res


def ask_jev(r, turns, data):
    import jev_collect as jc
    q = {f"q_{x}": {"type": "noul", "instructions": JEV_Q[data].format(x=x, o=OTHER[x])} for x in "AB"}
    payload = {"model": jc.MODEL, "state": {"setting": setting(r, data), "turns": turns}, "questions": q}
    resp = cached("jev", payload, lambda p: jc.call(p, os.environ["TYPESAFE_API_KEY"]))
    a = resp["answers"]; return float(a["q_A"]["noul"]) - float(a["q_B"]["noul"])


def ask_glm(r, turns, data):
    import wu_pipeline as wp
    prompt = ZERO_SHOT.format(conversation=wp.conversation(turns))
    resp = cached("glm", {"model": wp.LLM_MODEL, "prompt": prompt}, lambda p: {"text": wp.chat(p["prompt"])[0]})
    m = re.search(r"\b([AB])\b", resp["text"]); return 0.0 if not m else (1.0 if m.group(1) == "A" else -1.0)


def analyse(S, gold, ids, seed=2026, draws=300):
    rng = np.random.default_rng(seed); out = {}
    g = np.array([gold[i] == "A" for i in ids]); clean = np.array([S[i][0] >= 0 for i in ids])
    V = np.array([S[i][1:] for i in ids])                       # snippets x 64 variant scores
    out["clean_single"] = dict(accuracy=round(100 * float((clean == g).mean()), 1))
    for K in KS:
        acc, vsc, inst = [], [], []
        for _ in range(draws if K < NV else 1):
            perm = rng.permutation(NV)
            e1 = V[:, perm[:K]].mean(1) >= 0
            acc.append((e1 == g).mean()); vsc.append((e1 != clean).mean())
            if 2 * K <= NV: inst.append((e1 != (V[:, perm[K:2 * K]].mean(1) >= 0)).mean())
        out[K] = dict(accuracy=round(100 * float(np.mean(acc)), 1), vs_clean=round(100 * float(np.mean(vsc)), 1),
                      instability=round(100 * float(np.mean(inst)), 1) if inst else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("jev", "glm"), default="jev"); ap.add_argument("--data", choices=tuple(DATA), default="icsi")
    ap.add_argument("--n", type=int, default=150); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(DATA[a.data]) if l.strip()]
    if a.data == "scotus": rows = random.Random(2026).sample(rows, min(a.n, len(rows)))
    else: rows = rows[: a.n]
    if a.dry_run:
        r = rows[0]; vs = variants(r)
        for k in (0, 1, 2): print(f"variant {k}: {vs[k][0]['text'][:200]}")
        words = np.mean([sum(len(t["text"].split()) for t in r["turns_same_span"]) for r in rows])
        print(f"\n{len(rows)} snippets x {NV + 1} texts = {len(rows) * (NV + 1):,} {a.model} calls, ~{len(rows) * (NV + 1) * (words * 1.4 + 150) / 1e6:.1f}M input tokens")
        return
    need = "TYPESAFE_API_KEY" if a.model == "jev" else "LLM_API_KEY"
    if not os.environ.get(need): sys.exit(f"Set {need} first (or source ~/.cs577_keys).")
    ask = ask_jev if a.model == "jev" else ask_glm
    jobs = [(r, k, t) for r in rows for k, t in enumerate(variants(r))]
    S = {r["id"]: [None] * (NV + 1) for r in rows}; lock = threading.Lock(); done = [0]
    def work(job):
        r, k, t = job; s = ask(r, t, a.data)
        with lock:
            S[r["id"]][k] = s; done[0] += 1
            if done[0] % 100 == 0: print(f"{done[0]}/{len(jobs)}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(work, jobs))
    gold = {r["id"]: r["professor"] for r in rows}; ids = list(gold)
    res = analyse(S, gold, ids)
    print(f"\n{a.model} on {a.data}, {len(ids)} snippets (always A {sum(v == 'A' for v in gold.values())}); clean single call {res['clean_single']['accuracy']}%")
    print(f"{'K':>3s} {'accuracy':>9s} {'instability':>12s} {'vs clean':>9s}")
    for K in KS:
        x = res[K]; print(f"{K:3d} {x['accuracy']:8.1f}% {('%11.1f%%' % x['instability']) if x['instability'] is not None else '          -':>12s} {x['vs_clean']:8.1f}%")
    dest = ROOT / "results" / f"comma_ensemble_{a.model}_{a.data}.json"
    json.dump(dict(model=a.model, data=a.data, n=len(ids), results={str(k): v for k, v in res.items()}, scores=S, gold=gold), open(dest, "w"), indent=1)
    print("wrote", dest)


if __name__ == "__main__":
    main()
