#!/usr/bin/env python3
"""Do the four aggregation algorithms damp or amplify small changes in the model's scores? No model is called.

A comma edit changes the text, which nudges every probability the scorer returns. This script imitates that nudge on
the stored Jev scores (ICSI rebuilt, same span) and counts how often each method's decision flips:

  direct      Jev "is X the professor", A when P(A) >= P(B)                        (2 numbers per snippet)
  typed XOR   typed-statement factor graph, Jev arm 4 statements                  (24 numbers)
  Wu XOR      Wu factor graph, reasons + rebuttals, Terra / Haiku arguments       (96 numbers)
  grounded    preference-based grounded extension, same arguments
  QBAF        DF-QuAD, flat, prior 0.5, same arguments

Noise is added in logit space. Two noise models:
  independent   every probability gets its own N(0, sigma)
  correlated    every probability about speaker X also gets a shared shift d_X ~ N(0, sigma), plus N(0, sigma/2) of its own
                (an edit that makes one speaker "sound" different moves all of that speaker's scores together)

  python3 scripts/exploratory/score_noise_robustness.py   # needs pulp, numpy
"""
import json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from factor_graph import xor
from grounded_extension import decide as grounded_decide, strengths_jev
from qbaf import claim_strength, dfquad
from analyze import typed_arguments, ASPECTS

L = lambda p: math.log(max(p, 1e-6))


def jsonl(p): return [json.loads(l) for l in open(p) if l.strip()]


def side_of(key):
    """Which speaker a stored score is about (for the correlated noise model)."""
    if "|" in key:                       # Wu keys: aspect|rv|A0
        tag = key.split("|")[2]
        return tag[0] if tag[0] in "AB" else None
    return key[-1] if key[-2:] in ("_A", "_B") else None


def noisy(ans, rng, sigma, mode):
    if sigma == 0: return ans
    shift = {s: (rng.normal(0, sigma) if mode == "correlated" else 0.0) for s in "AB"}
    own = sigma / 2 if mode == "correlated" else sigma
    out = {}
    for k, p in ans.items():
        p = min(max(float(p), 1e-4), 1 - 1e-4)
        z = math.log(p / (1 - p)) + rng.normal(0, own) + shift.get(side_of(k), 0.0)
        out[k] = 1 / (1 + math.exp(-z))
    return out


def wu_args(J):
    args = []
    for ai, a in enumerate(ASPECTS):
        base = 2 + 24 * ai
        for si, s in enumerate("AB"):
            for j in range(3):
                args.append(dict(variable=base + 3 * si + j, kind="reason", side=s, validity=L(J[f"{a}|rv|{s}{j}"]), grounding=L(J[f"{a}|rg|{s}{j}"])))
                args.append(dict(variable=base + 6 + 3 * si + j, kind="rebuttal", side=s, validity=L(J[f"{a}|ba|{s}{j}"]), grounding=L(J[f"{a}|bg|{s}{j}"])))
    return args


def main(sigmas=(0.25, 0.5, 1.0), draws=8, seed=2026):
    rules = (ROOT / "work" / "rules.txt").read_text()
    D = jsonl(ROOT / "data" / "icsi_rebuilt_snippets.jsonl"); ids = [d["id"] for d in D]
    gold = {d["id"]: d["professor"] for d in D}
    A4 = {d["id"]: d["answers"] for d in jsonl(ROOT / "results" / "jev_arm4.jsonl") if d["cond"] == "fixed"}
    W = {w: {d["id"]: d["answers"] for d in jsonl(ROOT / "results" / f / "jev_scores.jsonl")} for w, f in (("Terra", "wu_graph_terra"), ("Haiku", "wu_graph_claude"))}

    methods = {
        "direct (Jev)": (A4, lambda J: "A" if J["professor_A"] >= J["professor_B"] else "B"),
        "typed-statement XOR graph": (A4, lambda J: xor(typed_arguments(J), [], rules)),
    }
    for w in W:
        methods[f"Wu XOR graph ({w} args)"] = (W[w], lambda J: xor(wu_args(J), [], rules))
        methods[f"grounded, preference ({w} args)"] = (W[w], lambda J: grounded_decide(strengths_jev(J), "preference")[0])
        methods[f"QBAF DF-QuAD flat ({w} args)"] = (W[w], lambda J: "A" if claim_strength(J, dfquad, False, 0.5) >= 0.5 else "B")

    out = {}
    for name, (S, f) in methods.items():
        clean = {i: f(S[i]) for i in ids}
        acc = 100 * np.mean([clean[i] == gold[i] for i in ids])
        row = dict(clean_accuracy=round(acc, 1))
        for mode in ("independent", "correlated"):
            for sg in sigmas:
                rng = np.random.default_rng(seed)
                flips, accs = [], []
                for _ in range(draws):
                    pred = {i: f(noisy(S[i], rng, sg, mode)) for i in ids}
                    flips.append(100 * np.mean([pred[i] != clean[i] for i in ids])); accs.append(100 * np.mean([pred[i] == gold[i] for i in ids]))
                row[f"{mode} s={sg}"] = dict(flip=round(float(np.mean(flips)), 1), acc=round(float(np.mean(accs)), 1))
        out[name] = row
        print(f"{name:36s} clean {acc:5.1f}%  " + "  ".join(f"{k}: flip {v['flip']:4.1f}%" for k, v in row.items() if k != "clean_accuracy"), flush=True)
    dest = ROOT / "results" / "score_noise_robustness.json"
    json.dump(dict(sigmas=sigmas, draws=draws, seed=seed, methods=out), open(dest, "w"), indent=1)
    print("wrote", dest)


if __name__ == "__main__":
    main()
