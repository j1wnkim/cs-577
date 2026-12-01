#!/usr/bin/env python3
"""One command for the whole offline reproduction: sources -> datasets -> every number & test in the report.

  bash setup.sh && source .venv/bin/activate
  python3 scripts/reproduce.py

Steps
  1. get_sources.py                              download the five ICSI inputs and verify their SHA-256
  2. build_dataset.py --check                    rebuild ICSI snippets from sources and compare byte for byte
  3. build_dataset.py                            write the ICSI work files used by analysis scripts
  4. convert_released_cache.py                   convert the released argument cache to JSON
  5. analyze.py --check                          recompute ICSI tables/paired tests and verify 60/60 report values
  6. grounded_extension.py                       Dung's grounded extension on the rebuilt ICSI snippets
  7. grounded_policy_search.py                   288-policy search with selection on held-out meetings
  8. data_differences.py                         per-snippet differences between released file and rebuilt set
  9. score_run.py --run glm_run                  rescore the stored GLM-5.3 run and compare with results.json
 10. grounded_policy_search.py --run glm_run     288-policy search over the GLM arguments
 11. qbaf.py                                     gradual argumentation (QBAF) and 4-model majority vote
 12. judge_run.py --score                        rescore the stored debate-with-judge answers of GLM-5.3
 13. build_scotus_dataset.py --download --check  fetch 13 OT2026 PDFs, verify SHA-256, rebuild & check 0 leaks
 14. run_scotus_and_perturbations.py --score-only recompute all 30 Nous API evaluation arms & perturbation flips
 15. python3 -m unittest discover -s tests -v    verify dataset integrity, Table 4 P/R/MCC, and Table 5 results

No step calls a model API. Model outputs are read from results/. Exit status is non-zero if any step fails.
"""
import subprocess, sys
from pathlib import Path

S = Path(__file__).resolve().parent
ROOT = S.parent
STEPS = [
    (S, [str(S / "get_sources.py")]),
    (S, [str(S / "build_dataset.py"), "--check"]),
    (S, [str(S / "build_dataset.py")]),
    (S, [str(S / "convert_released_cache.py")]),
    (S, [str(S / "analyze.py"), "--check"]),
    (S, [str(S / "grounded_extension.py")]),
    (S, [str(S / "grounded_policy_search.py")]),
    (S, [str(S / "data_differences.py")]),
    (S, [str(S / "score_run.py"), "--run", "glm_run", "--name", "glm-5.3"]),
    (S, [str(S / "grounded_policy_search.py"), "--run", "glm_run"]),
    (S, [str(S / "qbaf.py")]),
    (S, [str(S / "judge_run.py"), "--run", "glm_run", "--name", "glm-5.3", "--score"]),
    (ROOT, [str(S / "build_scotus_dataset.py"), "--download", "--check"]),
    (ROOT, [str(S / "run_scotus_and_perturbations.py"), "--score-only"]),
    (ROOT, ["-m", "unittest", "discover", "-s", "tests", "-v"]),
]
for i, (cwd, cmd) in enumerate(STEPS, 1):
    label = " ".join(Path(cmd[0]).name if cmd[0].endswith(".py") else c for c in ([cmd[0]] + cmd[1:]) if not cmd[0].startswith("-") or c != cmd[0])
    if cmd[0] == "-m":
        label = "python3 " + " ".join(cmd)
    else:
        label = " ".join([Path(cmd[0]).name, *cmd[1:]])
    print(f"\n=== step {i} of {len(STEPS)}: {label} ===", flush=True)
    if subprocess.run([sys.executable, *cmd], cwd=cwd).returncode:
        sys.exit(f"step {i} failed")
print("\nAll steps passed.")
