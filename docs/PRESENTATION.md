# 5-Minute Recorded Presentation Guide

**Title:** *Who Said What? Speaker Attribution, Argumentation, and Post-Cutoff Generalization in Conversational Power Prediction*  
**Presenters:** Muttaqi Ahmad Alladin, Krish Patel, Jiwon Kim (Purdue University — CS 577)  
**Target Duration:** **5:00** (300 seconds across 6 slides; ~100 seconds per speaker)  
**Companion Artifacts:** [Final Report (PDF)](../report/report.pdf) | [Figure 1 Vector PDF](../report/fig_scotus_transfer.pdf)

---

## Slide-by-Slide Plan & Timed Script

### Slide 1 (0:00–0:40 | 40s) — **Muttaqi**: The Puzzle & Project Pivot
**Visuals on Slide:**
- Title, group names, link to Wu et al. (NAACL 2025) task: *"Which speaker (A or B) in a 6-turn meeting excerpt is the professor?"*
- Bar comparison: Majority baseline `55.0%` vs. PhD humans `46.3%`, GPT-3.5 `49.0%`, Wu XOR graph `54.3%` — and our initial proposal methods (`42.4%` quote filter, `45.7%` Dung grounded).

**Script (~95 words):**
> "Hi everyone—our CS 577 project revisits Wu et al. (NAACL 2025), which predicts which of two speakers in a six-turn ICSI meeting excerpt is the professor. The paper reported that PhD judges, GPT-3.5, and an XOR factor graph all hovered near 50%, suggesting the task is nearly impossible. We originally set out to beat that baseline using verbatim quote filtering and Dung's grounded extension. When both scored below chance—42.4% and 45.7%—we audited the raw ICSI corpus and uncovered a benchmark bug that completely reshaped our project."

---

### Slide 2 (0:40–1:30 | 50s) — **Muttaqi**: Forensic Audit & Rebuilding ICSI
**Visuals on Slide:**
- Abridged `Table 1` example (`Bro025`, showing `Shown A` vs. `Said by: professor / other` off-by-one boundary).
- Key stat callout: **`57.6%` of words (`7,596 / 13,185`) shown under the wrong speaker letter** across 128 two-speaker snippets; `all_obj.pkl` matches the corrupted `meeting.csv` byte-for-byte.
- `Table 2` summary bars: Rebuilding `150` clean snippets raises Jev `48.0% -> 71.3%` (same span) -> `84.7%` ($\pm 15$ segs) -> `89.3%` ($\pm 60$ segs, typed graph `90.7%`).

**Script (~120 words):**
> "Aligning all 151 released snippets back to the original ICSI `.mrt` transcripts revealed that every turn in `meeting.csv` ends with the first segment of the *next* speaker. As a result, 57.6% of words appear under the wrong speaker letter, and Wu et al.'s cached GPT-3.5 arguments were generated on that corrupted text. Once we rebuilt the 150 valid snippets cleanly from the raw corpus, zero-parameter word counts jumped from 46.0% to 66.7%, direct prompting with Jev jumped from 48.0% to 71.3%, and adding $\pm 60$ surrounding turns raised accuracy to 89.3%—or 90.7% with a typed-statement graph. The ceiling wasn't algorithmic; it was speaker attribution."

---

### Slide 3 (1:30–2:30 | 60s) — **Jiwon**: Why Argumentation Graphs Didn't Beat Direct Prompting
**Visuals on Slide:**
- Condensed `Table 3` comparing Direct Prompting (`68.0%–76.0%`, 4-Model Vote `77.3%`) vs. Wu XOR Graph (`68.0%–72.0%`), Preference-Based Grounded Extension (`64.7%–73.3%`), 24 QBAF runs (`68.7%–74.0%`), and GLM debate judge (`67.3%–69.3%`).
- 3 crisp bullet takeaways explaining the structural collapse.

**Script (~140 words):**
> "On clean transcripts, we tested whether formal argumentation outperforms direct prompting across three argument writers—GPT-6.1 Terra, GLM-5.3, and Claude Haiku—plus Claude Sonnet. The answer is consistently no: direct prompting hits 68% to 76%, and a simple four-model majority vote reaches 77.3%, while neither the Wu factor graph, 24 gradual QBAF variants, a GLM debate judge, nor 288 cross-validated Dung grounded policies reliably beats asking directly. We identify two formal causes: first, in Wu et al.'s rule generator, similarity edges share variable order with contradiction edges and alter 0 of 150 predictions; second, in unweighed Dung graphs, unattacked rebuttals render every reason `OUT`, collapsing all 150 decisions to the tie-breaker. Even after fixing this with preference-based attacks, structured graphs add complexity without accuracy gains."

---

### Slide 4 (2:30–3:20 | 50s) — **Krish**: Two-Class Precision/Recall Exposes Position Bias
**Visuals on Slide:**
- Highlighted rows from `Table 4`:
  - `Jev direct (6 turns)`: `71.3%` Acc, **`R(A) = 85.9%` vs. `R(B) = 52.3%`**, `MCC = .410`
  - `Terra->Jev graph`: **`R(A) = 84.7%` vs. `R(B) = 55.4%`**, `MCC = .424`
  - `Claude Sonnet`: `76.0%` Acc, `R(A) = 71.8%`, `R(B) = 81.5%`, `MCC = .528`
  - `Jev ±60`: `89.3%` Acc, **`R(A) = 89.4%` vs. `R(B) = 89.2%`**, **`MCC = .784`**

**Script (~120 words):**
> "Overall accuracy alone hides severe label bias. When we compute two-class precision, recall, macro-$F_1$, and MCC, we see that at six turns Jev predicts Speaker A 69% of the time—achieving 85.9% recall when the professor is A, but only 52.3% when the professor is B. Factor graphs scored by Jev inherit that exact skew, whereas Claude Sonnet and GLM-5.3 remain balanced across both classes. Encouragingly, adding $\pm 60$ segments of context completely eliminates Jev's position bias, pushing recall on both classes to 89% and MCC to 0.784. We also observed a 22% A/B order-flip rate in the GLM debate judge, motivating our systematic perturbation suite."

---

### Slide 5 (3:20–4:25 | 65s) — **Krish**: Post-Cutoff SCOTUS OT2026 & Perturbation Brittleness
**Visuals on Slide:**
- Embed **Figure 1 (`report/fig_scotus_transfer.pdf`)**:
  - Panel (a): ICSI-150 vs. SCOTUS-333 Masked (`More words` drops `66.7% -> 48.3%`; Llama-3.3 `50.2%`, GPT-4o-mini `45.9%`, **Gemma-4-26B `66.7%` / MCC `+0.336`**).
  - Panel (b): Decision flip rates (`no_commas` / `extra_commas` flip `12%–36%` on SCOTUS; `A/B swap` flips `25%–41%`).
- Dataset badge: `333 non-overlapping snippets` from all 13 Oct–Nov 2026 SCOTUS arguments, role-masked with `0` leaks.

**Script (~155 words):**
> "Because the ICSI corpus has been public since 2003, no older model can rule out pretraining exposure. To test true generalization after training cutoffs, we built a fresh benchmark of 333 non-overlapping, role-masked dyadic exchanges from all 13 October–November 2026 U.S. Supreme Court oral arguments, verified to have zero title or surname leaks. Across 30 Nous API runs—nearly 7,000 judgments—Gemma-4-26B improves from 64.0% on ICSI to 66.7% on masked post-cutoff SCOTUS transcripts, ruling out memorization. In contrast, Llama-3.3-70B and GPT-4o-mini collapse to chance. Why? In ICSI, professors speak more words, whereas in SCOTUS, advocates speak more while Justices ask questions. Gemma-4 tracks questioning cues, while the other two over-rely on verbosity—and simply inserting or deleting commas flips 12% to 36% of decisions."

---

### Slide 6 (4:25–5:00 | 35s) — **Jiwon**: Takeaways, Looking Forward, & Reproducibility
**Visuals on Slide:**
- 3 bullet summary of takeaways + Looking Forward roadmap:
  1. **1 Month:** Calibrate quote verification on human-labeled **Google BEGIN** (`1,229 dev / 11,059 test`).
  2. **3 Months:** Evaluate perceived behavioral dominance on **AMI DOME** (participant-disjoint splits).
  3. **6 Months:** Collect IRB-consented post-cutoff university research meetings.
- Bottom banner: `bash setup.sh && python3 scripts/reproduce.py` (15-step end-to-end verification + `10/10` unit tests, zero API keys needed).

**Script (~85 words):**
> "To summarize: clean speaker attribution, calibrated direct prompting, two-class metrics, and post-cutoff testing matter far more than complex argument graphs. Going forward, we plan to calibrate evidence verification on Google BEGIN, separate institutional rank from perceived behavioral dominance using AMI DOME annotations, and collect new IRB-consented research meetings for a domain-matched post-cutoff test. All code, datasets, unit tests, and cached model outputs are packaged with `uv` so one command—`reproduce.py`—verifies every table, figure, and statistical test end to end. Thank you!"
