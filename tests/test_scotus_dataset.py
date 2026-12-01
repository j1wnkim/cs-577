"""Unit and data-integrity tests for the SCOTUS OT2026 post-cutoff dataset, Table 4 P/R/MCC, and 30-arm Table 5 results."""
import json, math, unittest
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_scotus_dataset as b
import perturb_and_metrics as pm
from factor_graph import xor


def _fmt_metrics(m):
    pb = None if m["class_B"]["precision"] is None else round(100 * m["class_B"]["precision"], 1)
    return (
        round(100 * m["accuracy"], 1),
        round(100 * m["balanced_accuracy"], 1),
        round(100 * m["class_A"]["precision"], 1),
        round(100 * m["class_A"]["recall"], 1),
        pb,
        round(100 * m["class_B"]["recall"], 1),
        round(100 * m["macro_f1"], 1),
        round(m["mcc"], 3),
    )


class TestScotusDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = ROOT / "data" / "scotus_ot2026"
        cls.man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        cls.raw = [json.loads(l) for l in (out / "snippets_raw.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.masked = [json.loads(l) for l in (out / "snippets_masked.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.icsi = [json.loads(l) for l in (ROOT / "data" / "icsi_rebuilt_snippets.jsonl").read_text(encoding="utf-8").splitlines()]
        cls.summary = json.loads((ROOT / "results" / "nous_eval" / "summary.json").read_text(encoding="utf-8"))

    def test_post_cutoff_dates(self):
        for r in self.raw:
            self.assertGreaterEqual(r["argument_date"], "2026-10-01")

    def test_counts_and_balance(self):
        self.assertEqual(len(self.raw), 333)
        self.assertEqual(len(self.masked), 333)
        a_count = sum(r["professor"] == "A" for r in self.masked)
        self.assertEqual(a_count, 166)

    def test_non_overlapping_same_span_within_case(self):
        by_case = {}
        for r in self.raw:
            by_case.setdefault(r["meeting"], []).append(tuple(r["turn_index"]))
        for docket, spans in by_case.items():
            spans.sort()
            for (a, b_), (c, d) in zip(spans, spans[1:]):
                self.assertLessEqual(b_, c, f"overlapping spans in {docket}: {(a, b_)} vs {(c, d)}")

    def test_case_and_advocate_disjoint_splits(self):
        dev_cases = {r["meeting"] for r in self.raw if r["split"] == "dev"}
        test_cases = {r["meeting"] for r in self.raw if r["split"] == "test"}
        self.assertFalse(dev_cases & test_cases)
        dev_adv = {b.surname_of(n) for d in dev_cases for n in self.man["cases"][d]["advocates_from_appearances"]}
        test_adv = {b.surname_of(n) for d in test_cases for n in self.man["cases"][d]["advocates_from_appearances"]}
        self.assertFalse(dev_adv & test_adv, f"shared advocates across split: {dev_adv & test_adv}")

    def test_focal_only_turns_and_label_consistency(self):
        for r, m in zip(self.raw, self.masked):
            self.assertEqual(r["id"], m["id"])
            self.assertEqual(r["professor"], m["professor"])
            self.assertEqual(r["roles"][r["professor"]], "justice")
            self.assertEqual(r["roles"][pm.swap_ab(r["professor"])], "advocate")
            for w in ("turns_same_span", "turns_pm15", "turns_pm60"):
                self.assertTrue(all(t["speaker"] in ("A", "B") for t in m[w]))
                self.assertGreaterEqual(len(m[w]), 4)

    def test_zero_role_and_surname_leaks_in_masked(self):
        for scope in ("same_span", "all_windows"):
            for k, v in self.man["leak_check_masked"][scope].items():
                self.assertEqual(v, 0, f"leak in {scope}.{k}: {v}")

    def test_perturbations_preserve_turns_and_swap_flips_gold(self):
        s = self.masked[0]
        for kind in pm.PERTURBATIONS:
            p = pm.perturb_snippet(s, kind)
            self.assertEqual(len(p["turns_same_span"]), len(s["turns_same_span"]))
            if kind == "no_commas":
                self.assertTrue(all("," not in t["text"] for t in p["turns_same_span"]))
            if kind == "letter_swap":
                self.assertNotEqual(p["professor"], s["professor"])

    def test_two_class_metrics(self):
        m = pm.classification_metrics([("A", "A"), ("A", "A"), ("A", "B"), ("B", "A")])
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(m["class_A"]["precision"], 2 / 3)
        self.assertAlmostEqual(m["class_A"]["recall"], 2 / 3)
        self.assertAlmostEqual(m["class_B"]["recall"], 0.0)

    def test_table4_icsi_pr_mcc_exact(self):
        gold = {r["id"]: r["professor"] for r in self.icsi}
        ids = [r["id"] for r in self.icsi]

        def load_zero_dir(rel_dir):
            out = {}
            for f in sorted((ROOT / rel_dir).glob("*.json")):
                for k, v in json.loads(f.read_text(encoding="utf-8")).items():
                    out[k] = v["answer"]
            return out

        haiku = load_zero_dir("results/wu_graph_claude/zero_haiku")
        sonnet = load_zero_dir("results/wu_graph_claude/zero_sonnet")
        terra = {r["id"]: pm.parse_answer(r) for r in map(json.loads, (ROOT / "results/wu_graph_terra/zero_shot.jsonl").read_text(encoding="utf-8").splitlines())}
        glm = {r["id"]: pm.parse_answer(r) for r in map(json.loads, (ROOT / "results/glm_run/zero_shot.jsonl").read_text(encoding="utf-8").splitlines())}

        arm4 = {}
        for r in map(json.loads, (ROOT / "results/jev_arm4.jsonl").read_text(encoding="utf-8").splitlines()):
            arm4.setdefault(r["cond"], {})[r["id"]] = "A" if r["answers"]["professor_A"] >= r["answers"]["professor_B"] else "B"

        vote = {}
        for i in ids:
            # Ties go to Jev, matching scripts/qbaf.py
            son_pred = "A" if float(next(
                v["p_A"]
                for f in sorted((ROOT / "results/wu_graph_claude/zero_sonnet").glob("*.json"))
                for k, v in json.loads(f.read_text(encoding="utf-8")).items()
                if k == i
            )) >= 0.5 else "B"
            v_cnt = sum(1 for m in (glm[i], terra[i], son_pred, arm4["fixed"][i]) if m == "A")
            vote[i] = arm4["fixed"][i] if v_cnt == 2 else ("A" if v_cnt > 2 else "B")

        expected_rows = {
            "Always A": ({i: "A" for i in ids}, (56.7, 50.0, 56.7, 100.0, None, 0.0, 36.2, 0.000)),
            "Claude Haiku": (haiku, (68.0, 67.8, 72.8, 69.4, 62.3, 66.2, 67.6, 0.354)),
            "Jev direct": (arm4["fixed"], (71.3, 69.1, 70.2, 85.9, 73.9, 52.3, 69.3, 0.410)),
            "GPT-6.1 Terra": (terra, (72.7, 72.4, 76.8, 74.1, 67.6, 70.8, 72.3, 0.447)),
            "GLM-5.3 direct": (glm, (73.3, 73.6, 79.2, 71.8, 67.1, 75.4, 73.2, 0.467)),
            "Claude Sonnet": (sonnet, (76.0, 76.7, 83.6, 71.8, 68.8, 81.5, 75.9, 0.528)),
            "4-Model Vote": (vote, (77.3, 76.7, 79.3, 81.2, 74.6, 72.3, 76.8, 0.537)),
            "Jev ±15": (arm4["ctx15"], (84.7, 84.1, 85.2, 88.2, 83.9, 80.0, 84.3, 0.687)),
            "Jev ±60": (arm4["ctx60"], (89.3, 89.3, 91.6, 89.4, 86.6, 89.2, 89.2, 0.784)),
        }
        for label, (pred_map, exp) in expected_rows.items():
            got = _fmt_metrics(pm.classification_metrics([(gold[i], pred_map[i]) for i in ids]))
            self.assertEqual(got, exp, f"Table 4 mismatch for {label}: got {got}, expected {exp}")

        # Nous 3 models on icsi_clean
        nous_exp = {
            "gpt-4o-mini": (62.0, 62.9, 70.6, 56.5, 54.9, 69.2, 62.0, 0.256),
            "llama-3.3-70b": (64.0, 63.7, 69.1, 65.9, 58.0, 61.5, 63.6, 0.273),
            "gemma-4-26b": (64.0, 64.6, 71.8, 60.0, 57.0, 69.2, 63.9, 0.290),
        }
        for slug, exp in nous_exp.items():
            got = _fmt_metrics(self.summary["models"][slug]["arms"]["icsi_clean"])
            self.assertEqual(got, exp, f"Table 4 mismatch for {slug}: got {got}, expected {exp}")

        # Terra->Jev factor graph row (if rules.txt is available from sources/ or work/)
        rules_path = ROOT / "work" / "rules.txt"
        if not rules_path.exists():
            rules_path = ROOT / "sources" / "rules.txt"
        if rules_path.exists():
            rules = rules_path.read_text(encoding="utf-8")
            j_scores = {d["id"]: d["answers"] for d in map(json.loads, (ROOT / "results/wu_graph_terra/jev_scores.jsonl").read_text(encoding="utf-8").splitlines())}
            aspects = ["style", "content", "coordination", "engagement"]
            logp = lambda p: math.log(max(p, 1e-6))
            tj = {}
            for i in ids:
                args, rels, j = [], [], j_scores[i]
                for ai, a in enumerate(aspects):
                    base = 2 + 24 * ai
                    for si, s in enumerate("AB"):
                        for k in range(3):
                            args.append(dict(variable=base + 3 * si + k, kind="reason", side=s, validity=logp(j[f"{a}|rv|{s}{k}"]), grounding=logp(j[f"{a}|rg|{s}{k}"])))
                            args.append(dict(variable=base + 6 + 3 * si + k, kind="rebuttal", side=s, validity=logp(j[f"{a}|ba|{s}{k}"]), grounding=logp(j[f"{a}|bg|{s}{k}"])))
                    sc = [j[f"{a}|sim|{p}{q}"] for p in range(3) for q in range(p, 3)] + [j[f"{a}|cA|{pq}"] for pq in ("01", "02", "12")] + [j[f"{a}|cB|{pq}"] for pq in ("01", "02", "12")]
                    rels += [dict(variable=base + 12 + k, score=v) for k, v in enumerate(sc)]
                tj[i] = xor(args, rels, rules)
            got = _fmt_metrics(pm.classification_metrics([(gold[i], tj[i]) for i in ids]))
            self.assertEqual(got, (72.0, 70.0, 71.3, 84.7, 73.5, 55.4, 70.3, 0.424))

    def test_nous_eval_30_arms_and_table5_numbers(self):
        s = self.summary
        self.assertEqual(set(s["models"].keys()), {"gemma-4-26b", "llama-3.3-70b", "gpt-4o-mini"})
        for m in s["models"]:
            self.assertEqual(len(s["models"][m]["arms"]), 10)

        expected_acc = {
            "gemma-4-26b": {
                "icsi_clean": 64.0, "icsi_no_commas": 66.7, "icsi_extra_commas": 66.7,
                "icsi_no_disfluencies": 66.7, "icsi_letter_swap": 71.3,
                "scotus_masked": 66.7, "scotus_raw": 72.1, "scotus_masked_no_commas": 65.8,
                "scotus_masked_extra_commas": 68.5, "scotus_masked_letter_swap": 66.4,
            },
            "llama-3.3-70b": {
                "icsi_clean": 64.0, "icsi_no_commas": 66.7, "icsi_extra_commas": 64.7,
                "icsi_no_disfluencies": 67.3, "icsi_letter_swap": 66.7,
                "scotus_masked": 50.2, "scotus_raw": 50.8, "scotus_masked_no_commas": 50.5,
                "scotus_masked_extra_commas": 46.8, "scotus_masked_letter_swap": 50.8,
            },
            "gpt-4o-mini": {
                "icsi_clean": 62.0, "icsi_no_commas": 62.0, "icsi_extra_commas": 60.0,
                "icsi_no_disfluencies": 61.3, "icsi_letter_swap": 64.7,
                "scotus_masked": 45.9, "scotus_raw": 49.2, "scotus_masked_no_commas": 47.7,
                "scotus_masked_extra_commas": 46.5, "scotus_masked_letter_swap": 49.5,
            },
        }
        expected_flips = {
            "gemma-4-26b": {
                "icsi_no_commas": 6.7, "icsi_extra_commas": 6.7, "icsi_no_disfluencies": 4.0, "icsi_letter_swap": 11.3,
                "scotus_raw": 16.8, "scotus_masked_no_commas": 13.5, "scotus_masked_extra_commas": 12.0, "scotus_masked_letter_swap": 24.9,
            },
            "llama-3.3-70b": {
                "icsi_no_commas": 2.7, "icsi_extra_commas": 3.3, "icsi_no_disfluencies": 3.3, "icsi_letter_swap": 9.3,
                "scotus_raw": 36.6, "scotus_masked_no_commas": 32.7, "scotus_masked_extra_commas": 35.7, "scotus_masked_letter_swap": 41.4,
            },
            "gpt-4o-mini": {
                "icsi_no_commas": 5.3, "icsi_extra_commas": 3.3, "icsi_no_disfluencies": 6.0, "icsi_letter_swap": 14.7,
                "scotus_raw": 21.3, "scotus_masked_no_commas": 21.0, "scotus_masked_extra_commas": 24.0, "scotus_masked_letter_swap": 40.2,
            },
        }
        for slug, arms in expected_acc.items():
            for arm, val in arms.items():
                self.assertEqual(round(100 * s["models"][slug]["arms"][arm]["accuracy"], 1), val, f"{slug}.{arm}")
        for slug, flips in expected_flips.items():
            for arm, val in flips.items():
                self.assertEqual(round(100 * s["models"][slug]["flips"][arm]["flip_rate"], 1), val, f"{slug}.flip.{arm}")

        # SCOTUS dev/test split and heuristics cited in Section 4.1
        g_scotus = s["models"]["gemma-4-26b"]["arms"]["scotus_masked"]
        self.assertEqual(g_scotus["n"], 333)
        self.assertEqual(round(g_scotus["mcc"], 3), 0.336)
        self.assertEqual(round(g_scotus["dev"]["accuracy"] * 100, 1), 71.4)
        self.assertEqual(round(g_scotus["test"]["accuracy"] * 100, 1), 65.4)
        self.assertEqual(round(g_scotus["test"]["macro_f1"] * 100, 1), 65.2)

        heur_scotus = pm.heuristic_baselines(self.masked)
        self.assertEqual(round(100 * heur_scotus["always_A"]["accuracy"], 1), 49.8)
        self.assertEqual(round(100 * heur_scotus["more_words"]["accuracy"], 1), 48.3)
        self.assertEqual(round(100 * heur_scotus["more_questions"]["accuracy"], 1), 86.8)
        heur_icsi = pm.heuristic_baselines(self.icsi)
        self.assertEqual(round(100 * heur_icsi["more_words"]["accuracy"], 1), 66.7)


if __name__ == "__main__":
    unittest.main()
