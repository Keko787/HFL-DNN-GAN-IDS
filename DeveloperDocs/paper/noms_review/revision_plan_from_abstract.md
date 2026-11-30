# Ferry NOMS Paper: Revision Plan from the Abstract Feedback

*29 Nov 2026. A copy of the live plan document, exported during step 3; the author byline is left out.*

## Overview

Steps 1 and 2 are done: the introduction, methods, evaluation, results and conclusion now follow the abstract (both on 28 Nov, a day ahead of plan). Most of step 3 is done too (28–29 Nov), and the paper is now the full-paper set (main\_submission\_fullpaper.tex): 12 pages, the main text and AI disclosure on 8. What remains is the advisor's comments, the author block, the final checks on Overleaf and submission, before the firm deadline of Nov 30, 2026.

- **Target file:** `main_with_Risk_price_dwell_step2.tex`, the Overleaf copy, revised in commits ceab830 (step 1) and fd56fcc (step 2).
- **Sources:** the abstract rewrite in commit a755132 (kept by e5732d4) and the advisor's comments on the abstract at the 19 Nov meeting, paraphrased here.
- **Line numbers** are those of the file at e5732d4, before steps 1 and 2. They have drifted since, so use the passage each to-do names.
- **Repo copy:** `DeveloperDocs/paper/noms_review/revision_plan_from_abstract.md` on branch `claude/abstract-revision-plan-hdnv6d`.

Each to-do carries one of three tags:

| Tag | Meaning |
| --- | --- |
| **\[asked\]** | The advisor said it directly. |
| **\[carry-over\]** | What the advisor asked of the abstract, applied to this section. |
| **\[cleanup\]** | A typo or inconsistency found while reading the draft for this plan. |

## Steps and schedule

The revision runs in three steps. Steps 1 and 2 were both done on Sat 28 Nov, a day ahead of plan, so step 3 can start on Sun 29 Nov and finish before the deadline of Nov 30, 2026.

| Step | When | Covers | Status | Commit |
| --- | --- | --- | --- | --- |
| **Step 1** | Sat 28 Nov | [Decisions](#decisions-to-make-before-rewriting) D1–D4; [Front matter](#front-matter-title-keywords-preamble): keywords and the abstract's baseline groups; [I. Introduction](#i-introduction-l188280-priority-1); [Table 1](#table-1-related-work-comparison-l292393) | Done | ceab830 |
| **Step 2** | Sat 28 Nov (planned for Sun 29 Nov) | [III. Methodology](#iii-methodology-l4741136); [IV. Evaluation Methodology](#iv-evaluation-methodology-l11371376) with Table 2; [V. Results](#v-results-l15311769) with Table 3; [VI. Conclusion](#vi-conclusion-and-future-work-l17701800); the RL training details moved to Appendix B | Done | fd56fcc |
| **Step 3** | Sun 29 – Mon 30 Nov | The eight items below | In progress | 8a775c4, 1b80d60, 1a56bc7, 47a7436, 1be485d, 5797a20, 16ab42f, 21e9122, 29e94cd, b6e2811, 92d71dc, 4a24182, 49badc9, 7d46173, 0596f23, 24828fa, fbc9f6b, 320749f, fa7970f, e919803, e9b3015, eeff2fd, 682d00d, 0a890bc, 29420ec, 4ca56f2 (so far) |

Step 3, in order:

- [ ] **The advisor's comments on the introduction**, folded in when they arrive. Confirm the title (D8) at the same time ([Front matter](#front-matter-title-keywords-preamble)).
- [x] **[II. Related Works](#ii-related-works-l410472):** all six to-dos, including the UAV-to-drone note and the novelty sentence.
- [x] **[Acknowledgment](#acknowledgment-l18031810):** check NOMS's AI-disclosure policy.
- [ ] **[Found while editing](#found-while-editing):** the five open items, including where Deadline-Heuristic comes from.
- [x] **[Numbers that must agree everywhere](#numbers-that-must-agree-everywhere):** check Related Works and the appendix against the abstract.
- [ ] **[Page budget](#page-budget):** compile on Overleaf and make the remaining cuts until the main text fits in 8 pages. The overview figure (D7) and a concept figure went in on 29 Nov, and the paper fits without the author block; eight authors fit in IEEE's compact author form with no further cuts. As of 4ca56f2 the main text ends on page 8 with 3 lines spare and page 12 has about 11, so what remains is the compile on Overleaf.
- [x] **[Appendix](#appendix-l18152263-after-the-main-text-if-time-allows):** the terminology pass, only if time allows.
- [ ] **[Front matter](#front-matter-title-keywords-preamble):** hide the change notes, drop the blue, and submit.

**NOMS 2027 rules (length confirmed 29 Nov).** The length rule is confirmed from the call for papers you shared on 29 Nov. The review and AI-use rules still come from web-search summaries, as the call's text doesn't state them.

- **Length:** 8 pages of main text, then references and an optional appendix (reproducibility details, proofs, pseudo-code), 12 pages in total. The main text must be self-contained: reviewers need not read past it. The registration form (29 Nov) names the category "Full Paper (8 pages excluding references and appendix)", which matches.
- **Review:** single-blind, so the PDF needs the author block, matching the submission system.
- **AI use:** disclosed in a section titled "Use of AI Disclosure" before the references. It names the tool, the parts it was used for, and how. It counts toward the page limit. Checked 29 Nov through a web search of the NOMS 2027 submission-guidelines page (the page itself would not load here): as it comes before the references, it is part of the 8-page main text; use only for editing or grammar need not be disclosed.

**Where the paper stands** (commit acb6031, the full-paper set, notes hidden): the submission copy is 12 pages; the main text and the AI disclosure end on page 8 with 3 lines spare (checked by adding filler lines), and page 12 has about 11 lines spare after the 29 Nov appendix trim. Eight authors fit in IEEE's compact author form (names with affiliation marks, then the affiliations and one email line) at no cost, as IEEEtran already reserves that space; a commented template sits above \\maketitle. One box per author would push the main text about 27 lines onto page 9. The working set is now the full-paper set, three files kept in step; the 8-page set (as of 0a890bc) and the older main\_with\_Risk\_price\_dwell\_step2 set stay as they were:

- `main_review_fullpaper.tex`, the review copy, with changes in blue and reasons in orange. Edit this one.
- `main_submission_fullpaper.tex`, the clean copy, built from it by `make_submission.py`.
- `main_review_diff_fullpaper.tex`, the comparison with the 20 Nov draft, built from it by `make_diff.py`: new text in blue, deleted text in grey, reasons in red, and removed figures and tables shown whole in grey.
- `ferry_noms_fullpaper_overleaf.zip` (sent 29 Nov, not kept in the repo): the three files, biblio.bib, a README, and the Figures/ folder laid out as the files expect, compiled from an empty folder with the same text as the PDFs. The diff copy also needs fig\_exp5\_learning.pdf and fig\_exp5\_scale\_bars.pdf, which it shows in grey; both are in the zip.

**Done in step 3 so far (28–29 Nov):**

- Related Works rewritten, and Deadline-Heuristic described as your own reference scheduler.
- The Acknowledgment replaced by a "Use of AI Disclosure" section, in draft wording.
- The appendix's terms updated, and cuts made to fit 8 + 12 pages, with reproducibility details moved to a new Appendix D.
- Every numbered cross-reference to a section or appendix removed (29 Nov), with the intro's roadmap paragraph.
- The freshness result restored in V.A, narrowed to what study s58 shows: under the stress budget at N = 6, Ferry-Plan's update age is 0.78 flights against 1.06 for MAX-AoI and 1.07 for Value-Aware FL; FedEx's 0.72 is not significantly different. The 109 s detail stays out.
- Appendix A corrected: the stress-budget update ages are at N = 6, not N = 12.
- Table V's last column renamed from "Additional Reference" to "Other Baselines" (29 Nov), because it lists the other baselines' times to target.
- The mechanism figure's caption (now Figure 3) gives each panel's setting (29 Nov): (a) and (b) are at N = 6 and the knee budget, while (c) covers 6, 12 and 24 data sources at both budgets and 12 data sources with three drones. V.B cites (a), (b) and (c) where it uses each. The main text moved down about two lines but still ends on page 8.
- Two new figures (29 Nov): your drafts, redrawn as vector PDFs with the paper's terms by `figures/make_figures.js`. Figure 1, the setting, is in the Introduction at column width, 68 pt tall with labels about 6.8 pt. Figure 2, the overview (D7), is at full width at the start of Section III. The old Figures 1–3 are now Figures 3–5.
- Text cut to make room (29 Nov): 20 main-text paragraphs shortened, with the old text kept as comments, and the Section IV opening paragraph removed. The cuts come from what the figures now show, the intro's related-work citations (kept in Related Works), setup details the appendix has, the per-population times Figure 4 shows, and the conclusion's restatement of the intro. Headline numbers are unchanged.
- Figure 2 made shorter and the key cut text restored (29 Nov): the overview is re-laid out at the same text size, 160 pt tall instead of 226. The space went back to the main text: the fairness details (the band-fixed baselines match Ferry-Plan, so its lead comes from the band; what the two learned policies share in training; each method's band-fixed time), what the band model is based on, why more drones help, the conclusion's full first paragraph, what the plan fixes before takeoff, why the main runs use 1 MB, and the aspects prior work treats separately. Six appendix passages that repeated the main text or a table were shortened to stay within 12 pages. The intro's list of 10 related-work citations is still cut.
- NOMS length rule confirmed and the 8-page set made (29 Nov): `main_review_8pages.tex`, with `main_submission_8pages.tex` and `main_review_diff_8pages.tex` built from it. A commented template for eight authors in IEEE's compact form fits at no cost.
- Figures 3–5 revised (29 Nov), all built by `scripts/exp5/paper_figures.py` and now in Arial like Figures 1–2. Figure 3 prints "flight time", has a Ferry-RL row, and keeps only (a) and (b) at N = 6. Its band panel is now Figure 4(d), beside the scalability bars in one full-width figure. The appendix's learning figure is removed, as Table III and Figure 3 hold its numbers. Table VI is now Figure 5, a dumbbell chart from the recorded to the stricter contact model that shows Ferry-Adapt's 19–26 s lead over the narrow-band baselines.
- Kept on purpose: the feasibility-check equations (3)–(5) stay in the main text, as they define the method; Ferry-RL is not added to Figure 4, as it was flown in only 2 of its 9 settings.
- Narrow-band baselines shown (29 Nov). Figure 3 has rows for FedEx and Deadline-Heuristic flown on the narrow band, beside Ferry-Plan's; all three take 184 s to target, so the main text now shows that baselines given Ferry's band match it. Figure 5 gives the narrow-band baselines rows of their own, as they had been read as other baselines when drawn on the wide-band rows. V.B's Deadline-Heuristic medium-band time is corrected from 192 to 191 s (mean 191.49 s).
- Final review (29 Nov): every text-level finding of two independent reviews is fixed; the open decisions are in the Final review section below.
- Final-accuracy columns in Table III (29 Nov): at the knee budget every approach but FedEx-Merge ends at 83.6–83.9%, so Ferry's gain is speed; under the stress budget four baselines average 80.0–81.9% against 83.3%, but only FedEx-Merge's gap is significant. IV.D and V.A say so.
- Energy and speed (29 Nov): V.B says Ferry's shorter flights use 15–20% less propulsion energy at the knee budget although hovering draws 17% more power; the limitations say a faster drone, like a larger update, should shrink the advantage. `scripts/exp5/accuracy_energy_stats.py` reproduces the accuracy and energy numbers with the paper's paired test.
- Table III at full width (29 Nov): about 8 pt instead of 5, with energy columns, at the top of page 7. The room came from Figures 3 and 4 drawn 0.29 and 0.20 in shorter, captions a line shorter, the conclusion's short summary, the Ferry-Adapt and Ferry-RL times in V.A that the table gives, and the future work's repeat of the pricing variant.
- Appendix trimmed for margin on page 12 (29 Nov): five passages that repeat the main text or restate their own paragraph are cut, with the old text kept as comments: the opening of App. B's learning paragraph, the closing summaries of the placement, larger-field and payload paragraphs, and the compute-delay caveat, now one sentence. Page 12 went from full to about 11 lines spare.
- The 82% target in IV.D (29 Nov): after τ is defined, one sentence says that at a stricter 82% target, also fixed in advance, Ferry-Plan is significantly faster than every baseline (by 92–153 s at the knee budget, over trials where both reach it). It answers the concern that τ = 0.71 sits close to the all-benign 66.7%.
- Full-paper set (29 Nov), for the registration's "Full Paper (8 pages excluding references and appendix)": the 8-page set copied as `main_review_fullpaper.tex` with its submission and diff copies. The appendix was checked for anything the main text needs: nothing. The main text states every abstract claim with its numbers, and its five pointers to the appendix are for parameter values, training settings and the simulator's differences. The one change: III.A's energy pointer names Section IV.B instead of the appendix.
- AI disclosure (29 Nov): it now lists the figures with the prototype, simulator and analysis code, as IEEE's rule covers figures. It stays within the 8 pages, ending on page 8 with 3 lines spare; the references start on page 9.
- Abstract's last two sentences reworded to read more positively (29 Nov, full-paper set), still 249 words: "By choosing a longer-range band, Ferry cuts travel between stops by 87%, from about 140 s to 18 s; baselines given that band match its plan, …" and "From 2 MB updates or with two or three drones, Ferry stays on par with the baselines." The facts are unchanged: in no main comparison is a baseline significantly faster than Ferry-Plan. The introduction and conclusion keep their plainer wording of the same limit.
- Energy in the abstract (29 Nov, full-paper set): the band sentence adds that Ferry "uses 15–20% less energy per flight" (Table III, knee budget). To stay at 249 words, the baseline list ends "plus our own deadline-based scheduler" and the exploratory result reads "per-stop band choice gains a further 19–26 s". The 19–26 s result is kept.
- Author block (30 Nov): nine authors in IEEE's compact form (two lines of names, both affiliations on one line, emails on two). It is only in the with-authors files and zip sent that day, as the repo is public. It cost about 12 lines of main text, paid for by cuts on page 8: V.E and V.F shorter (the 19–26 s and its CIs kept), the last limitation sentence removed as the future work says it, the conclusion as one shorter paragraph, Figure 4 0.16 in shorter with a one-line-shorter caption, and the AI disclosure tightened. With the block the main text ends on page 8 with 3 lines spare.

**Still open:** the advisor's comments on the intro and the title; uploading the files to Overleaf, most simply from the full-paper zip (fig\_exp5\_mechanism and fig\_exp5\_scale\_bands changed again that day: Figures 3 and 4 are shorter, and the old ones push the main text onto page 9); checking the nine-author block in the with-authors zip (name order for the two authors given surname first, the departments, which are not stated, and the umsystem.edu address listed under Missouri); a rebuttal answer on τ and F1, the one item left from the final review, now drafted in its own section; telling the advisor the abstract is now the 249-word version; checking the review type, which the call's text doesn't state (the AI-use rule is on the NOMS 2027 submission-guidelines page); compiling with your Overleaf bibliography; telling the advisor about the abstract change; confirming the AI-disclosure wording.

## Final review (29 Nov)

Two independent reviews of the submission copy, a skeptical NOMS reviewer and a line-by-line consistency check, found 6 errors and about 30 smaller issues. Every text-level finding is fixed in commit 320749f; five decisions remain for you and the advisor. The reviewer scored the paper as it stood a weak reject, borderline once its must-fix items were addressed.

**Fixed:**

- **Claims made exact.** The lead is not significant from 2 MB, not only at 10 MB. FedEx-Merge is a variant, so there are seven baselines. Ferry-Plan's own 29% stress overruns sit beside FedEx's 84%. The 19–26 s lead carries its CIs and p-value in the main text. The learned-policy claim is softened.
- **Terms defined.** Occupied bandwidths (18, 4.5, 1.08 MHz) behind the 6.0 and 12.2 dB; the channel's symbols; the recorded contact model; the time-varying backhaul; four flights per trial; the dock position and upload time; the plan score renamed J, as V is the model version.
- **Inconsistencies fixed.** The outage estimate feeds the plan score, not the feasibility check. The coverage ablation removes the served-weight priority as well as U. FedBuff is 218 s slower, not similar. The straggler is 1 of 6, not 20%. Figure 3's flight time covers both passes, which is why it exceeds the budget.
- **Limitations and related work.** The 5 m/s speed and one bandwidth per flight are stated as limitations. Data MULEs, message ferrying, and Gong et al. (JSAC 2018) are cited.
- **Layout and references.** Table II's width, IEEE caption style, and Figure 5's label. Issue years for six references, the right journal for Yemini et al., McMahan's and Agüera y Arcas's names, and acronym and venue capitals.
- **Room for the fixes.** The Section V opening paragraph, two redundant sentences, and two caption lengths were cut.

**Open decisions:**

| Issue | Reviewer's concern | Recommendation |
| --- | --- | --- |
| Abstract (the advisor's) | The lead is not significant from 2 MB, not only at 10 MB; "seven baselines drawn from" three lines of work includes our own scheduler; "a more detailed radio model" differs from the results' "stricter contact model"; 450 words against IEEE's 150–250. | Done 29 Nov: the 249-word version below is now the paper's abstract, and the introduction and conclusion describe the baselines the same way. Tell the advisor. |
| Accuracy evidence | τ = 0.71 is 4 points above labelling everything benign (0.667) and is reached in about one flight; the baselines' final accuracy and F1 are not reported. | Done 29 Nov: Table III now has final-accuracy columns for the knee and stress budgets. Only FedEx-Merge differs significantly (78.6%); at the knee all others end at 83.6–83.9%. The 82% result is in Section IV.D, and a rebuttal answer on τ and F1 is drafted in the section below. |
| Operating point | The 5 m/s speed and 60 m reference range are never varied, and the narrow band covers the whole default field. | Done 29 Nov: the limitation now says a faster drone, like a larger update, should shrink the advantage. A speed sweep needs new runs and new knee budgets, so it waits until after submission. |
| Energy | Ferry trades travel for hovering, which draws more power; energy appears only in the appendix. | Done 29 Nov: V.B gives energy per flight. Ferry uses 15–20% less at the knee budget (22.7 against 26.8–28.3 kJ, all significant); under stress only FedEx uses significantly more. |
| Table III legibility | Resizing printed the main results table at about 5 pt once it had the two accuracy columns (about 6 pt before). | Done 29 Nov: Table III is full width at about 8 pt, with energy columns, at the top of page 7. Room came from shorter Figures 3 and 4, shorter captions, the short conclusion summary, and trimmed repeats; 3 lines spare since the 82% sentence went in. Upload the new fig_exp5_mechanism.pdf and fig_exp5_scale_bands.pdf to Overleaf. |

**Short abstract for the submission form (249 words):**

> Federated learning (FL) needs every data source to reach the server, but disasters and cyber attacks can cut data sources off, so their updates never arrive. Drones can act as data mules, carrying updates to the server and the new model back. We present Ferry, an RF-aware route planning framework for such drones. A narrower radio band reaches data sources from farther away but transfers more slowly, so Ferry plans the band together with the route. Before each flight, a range and transfer-rate model chooses the band and stops that fit the flight's time limit; during the flight, Ferry can switch bands or revise the remaining stops. We evaluate Ferry on intrusion detection with CICIoT2023, in a prototype with simulated drone movement and channels, against seven baselines: six adapted from FL participant selection, freshness-aware scheduling, and drone-based update collection, plus our own deadline-based scheduler. With six data sources, one drone, and a 1 MB update, FL without a drone ends at 69.3% accuracy and never reaches the 71% target, while Ferry ends at 83.7% and reaches it 23–32% sooner than the baselines. By choosing a longer-range band, Ferry cuts travel between stops by 87%, from about 140 s to 18 s, and uses 15–20% less energy per flight; baselines given that band match its plan, and per-stop band choice gains a further 19–26 s in exploratory runs with a stricter contact model. From 2 MB updates or with two or three drones, Ferry stays on par with the baselines.

## Rebuttal answer: τ and F1

The draft below answers a reviewer who finds τ = 0.71 too close to the all-benign 66.7%, or asks for F1. Apart from the 82% knee-budget result, now in Section IV.D, its numbers are not in the paper; `scripts/exp5/accuracy_energy_stats.py` reproduces them. Use it if the review allows a response; otherwise see the last note below.

> **Target accuracy (τ = 0.71) and F1.** τ was fixed before the main experiments by a stated rule: the largest value, on a 0.01 grid, that at least 80% of the reference scheduler's trials reach at every population's knee budget. One τ serves 6, 12 and 24 data sources; with 24, accuracy levels off near 0.71. The model starts at 35.8%, so reaching τ takes real training, not only beating the all-benign classifier (66.7%). The conclusions do not depend on τ.
>
> *A stricter target.* 82% was our original target and is scored for every trial; for six data sources alone, the same rule gives 0.82. With six data sources and one drone, Ferry-Plan reaches 82% 92–153 s sooner than each baseline at the knee budget and 59–153 s sooner under the stress budget (FedEx-Merge: 320 and 336 s), paired by trial over the trials where both reach it. Every difference is significant after the Holm correction (p ≤ 0.012). Ferry-Plan reaches 82% in 88% of trials at the knee budget, as the baselines do (88–93%), and in 82% under the stress budget (baselines 68–93%).
>
> *The end point.* Table III reports final accuracy: after four flights, every approach except FedEx-Merge ends at 83.6–83.9% at the knee budget, so Ferry's gain is reaching it sooner. The threshold-free AUC agrees: 0.944 for Ferry-Plan against 0.943–0.945 for the baselines, with only FedEx-Merge lower (0.863). Under the stress budget Ferry-Plan keeps 0.942, while Deadline-Heuristic falls to 0.903 (significant after the Holm correction).
>
> F1 was not recorded in these runs. [Optional, see below: We will report precision, recall and F1 for this comparison in the final version.]

Notes before using it:

- **F1 needs new runs.** The evaluation code computes TPR, FPR, precision and F1 only when the test set carries attack-family labels, which the main runs did not use. Keep the bracketed promise only if you can re-run the six-data-source comparison before the final version.
- **The 82% result is now in the paper.** Done 29 Nov: Section IV.D now says that at a stricter 82% target, also fixed in advance, Ferry-Plan is significantly faster than every baseline (by 92–153 s at the knee budget, over trials where both reach it). It cost one of the spare lines on page 8; 3 remain. A response can point to it and add the stress-budget figures.
- **Numbers checked 29 Nov** against the scored trials (40 per approach), with the paper's paired bootstrap CI (2,000 resamples) and Wilcoxon test, Holm across the eight baselines.

## What the advisor asked

The advisor made 13 points about the abstract. The new abstract answers each one, and each also applies to the rest of the paper.

| # | The advisor's point (paraphrased) | What the 20 Nov abstract does | What it means for the body |
| --- | --- | --- | --- |
| A1 | The paper is a **route planning** framework. "Mission" is overused, and "route planning" suits the title better. Don't call it a "Federated RF-aware Routing framework". | The title says *RF-Aware Route Planning*. Ferry is "an RF-aware route planning framework". | Section titles and prose use *route planning* and *flight*, not *mission*. The intro still says "Federated RF-aware Routing" (L214). |
| A2 | Ferry is just a name. It isn't an acronym and needs no odd capitals (FeRRy). | `\sysname` is Ferry, with no expansion. | Remove the expansion (L214). Use one spelling for the simulator: `FeRRYSim` at L1139, `FerrySim` elsewhere. |
| A3 | **"Device" is confusing.** The paper means *data sources* that are spread out and need to be federated. | It says "data sources" throughout. | Live text outside the abstract still says device(s) about 97 times. |
| A4 | Use **one word for the vehicle: drone**. The title says drone, so don't switch between UAV and drone. | It says "drone(s)" throughout. | The body still says UAV about 46 times and mule about 57 times. |
| A5 | **Motivation chain:** FL needs reliable connectivity from data sources to the server. That fails in **disaster or disrupted** environments (natural events or cyber attacks). "Remote" is a different kind of thing and shouldn't be listed beside them. | Sentences 1–2 follow that chain, and "remote" is gone. | Intro paragraph 1 opens with application domains, "tactical operations", "edge devices" and DDIL (L190–200). The keywords still say "tactical edge computing" (L185). |
| A6 | **Explain why drones fix it.** The data source's problem is distance and signal strength, and a drone that flies close gets a usable signal. Define the drone as a data mule **early**. | Sentence 3 defines the mule's role and why it works, before Ferry is introduced. | Intro paragraph 2 names mules, then turns straight to their limits. The method defines the mule only in passing. |
| A7 | **Don't put the drones' own problems in the problem statement.** Limited flight time and range are the framework's *challenges*. They come **after** the claim, followed by the contributions. | It dropped "each UAV has limited mission time…". | The intro needs a *challenges* paragraph after Ferry is introduced, and the contributions should answer it. L204–206 currently puts the limits in the problem. |
| A8 | **State the claim:** Ferry gives drones the RF awareness to keep communication reliable in uncertain conditions. FL then stays *fast and accurate* over a large area. Back it with the result. | "…so that FL stays fast and accurate under uncertain communication", then the 23–32% result. | The intro and conclusion state the same claim in the same words. |
| A9 | **Say plainly how it decides, and on what basis.** RF awareness means switching the band, or revising the route on a band, when the channel differs from what was expected. Is the decision made by ML, by a theoretical model, or by something else? Drop the buzzwords (mission budget, expected communication time, device deadlines). | It names a model of each band's range and transfer rate, the band and stops chosen within the flight's time limit, and switching or revising in flight. | The method opens with the basis: an analytic radio model and a feasibility check, not learning. A learned variant was tested and isn't needed. |
| A10 | **Define every term before using it.** Energy appeared with no introduction. Mission time and communication time are undefined and confused with each other. The budget is never defined. | Energy, mission time and the budget are gone, replaced by "the flight's time limit". | The body uses mission budget, knee and stress budgets, dwell, communication time and energy without plain definitions. See D3 on energy. |
| A11 | **Make the comparison fair.** Are the baselines drone mules or FL methods? It reads as apples against oranges. | "seven baselines drawn from FL participant selection (e.g., Oort, FedCS) and drone-based update collection (e.g., FedEx), each adapted to fly the same drone over the same layouts, channel conditions, and time limit". | Section IV.C explains the adaptation and why the comparison is fair. Table 2's count and grouping match "seven" (see D4). |
| A12 | **Name the FL application first, then the dataset.** Intrusion detection is the FL application used to validate Ferry, and CICIoT2023 is its data. *Accuracy* means intrusion-detection accuracy. Say what each of the other experiments tests, such as how adaptation responds to the channel. | "We validate Ferry with intrusion detection as the FL application…". The result gives 69.3% and 83.7% *intrusion-detection* accuracy. | Section IV.A leads with the application, and IV.D defines accuracy. Each results subsection says what question it answers. |
| A13 | Keep the message **simple and direct**. Don't assume the reader already knows the definitions. | — | Applies to every section. |

## The abstract's nine-part arc

The introduction and conclusion should follow the abstract's sentence order, which runs in nine parts.

1. **Setting:** data sources are spread over a large area. FL sends their model updates, not raw data, to a server, so each data source needs reliable connectivity to it.
2. **Problem:** in disaster or disrupted environments (natural events, cyber attacks), some data sources lose that connectivity, and their updates never arrive.
3. **Drones as data mules:** a drone that flies close to a data source gets a usable signal. It collects the update, carries it back, and later returns the new global model.
4. **Ferry and the claim:** Ferry is an RF-aware route planning framework that lets drones ferry updates, so that FL stays fast and accurate under uncertain communication.
5. **How it works:** the band and the route are planned together, because a narrower band reaches farther but transfers more slowly. Before each flight, a model of range and transfer rate picks the band and the stops that fit the time limit. During the flight, Ferry can switch bands or revise the stops when the channel differs from the plan.
6. **Validation:** intrusion detection is the FL application, trained on CICIoT2023. The prototype runs the server, drones and data sources as separate processes. Drone movement and the channel are simulated.
7. **Baselines:** seven, from FL participant selection and drone-based collection. Each is adapted to the same drone, layouts, channel and time limit.
8. **Result:** with no drone, FL reaches 69.3% and never hits the 71% target. Ferry reaches 83.7%, and hits the target 23–32% sooner than the baselines.
9. **Why, and where the lead shrinks:** the band cuts travel from about 140 s to 18 s, and baselines on the same band match Ferry's plan. Choosing the band again at each stop adds 19 s, or 26 s under strong interference (exploratory runs). The lead shrinks at 10 MB and with two or three drones.

| Introduction paragraph | Parts it covers |
| --- | --- |
| P1 | 1–2 |
| P2 | 3 |
| P3 | 4 |
| P4, challenges (new, per A7) | the drones' limits, framed as what Ferry must solve |
| P5 | 5 |
| P6 | 6–9 |
| Contributions | answers to the P4 challenges |

The conclusion covers parts 4–9 in the past tense, then future work.

## Decisions to make before rewriting

Seven of the eight are settled. You chose D1–D4 on 28 Nov and D7 on 29 Nov, and D5 and D6 followed the recommendations; D8 is still open.

| # | Decision | Chosen | Why |
| --- | --- | --- | --- |
| D1 | What replaces **"mission"** | **flight** for one drone trip, **round** for an FL round, and the **collection** and **delivery passes**. "Budget" stays as the name for the flight time limit, and the **knee** and **stress** budgets keep their names, defined in plain words. | The abstract says "before each flight" and "the flight's time limit". Two figures print "knee budget", "stress budget" and "mission time", so renaming those would make text and figures disagree. |
| D2 | **"RF class"** or **"band"** | **band**, defined in III.A as a channel bandwidth (20, 5 or 1.4 MHz) on one carrier; IV.B names them wide, medium and narrow | The abstract says band, and the definition stops readers taking it for a frequency band. |
| D3 | What the **time limit** is, and where **energy** fits | The flight time limit T\_lim stands in for the drone's battery. Energy is a small cost in the plan score and is reported, not imposed (III.A, IV.B). | The paper's budget is a time in seconds with no battery limit, so it can't be called energy. |
| D4 | **"Seven baselines"** and their groups | Three groups in the abstract and intro (participant selection, freshness-aware scheduling, drone-based collection). Table 2 groups all seven by origin, plus FedEx-Merge and Live-FL. | MAX-AoI, Value-Aware FL, Model-Aided RL and Deadline-Heuristic fit neither of the abstract's first two groups. |
| D5 | Keep **DDIL** in the intro? | Dropped | A5 and A13 |
| D6 | Weight of **in-flight adaptation** and **Ferry-RL** | Secondary: part of the planner contribution. Ferry-RL is one paragraph in V.E, and its training is in Appendix B. | Not significant in the main comparison (168 against 179 s); +19 to 26 s only under the stricter contact model. |
| D7 | An **overview figure** (Fig. 2) | Adopted 29 Nov: your overview figure, redrawn with the paper's terms, is Figure 2 at the start of Section III, and your concept figure is Figure 1 in the Introduction. | Room was made by shortening main-text paragraphs; Figure 2 was then made shorter (160 pt) and the key text restored. The paper fits 8 + 12 pages without the author block. |
| D8 | **Title** | Open: "Ferry: RF-Aware Route Planning for Federated Learning with Drones as Data Mules" kept, to confirm with the advisor. | The advisor asked for a better title and suggested *route planning*. |

## Terminology sheet

Do this as one pass over every section once D1–D3 are settled. Counts are for live (uncommented) text at e5732d4, in the order Intro / Related / Method / Eval / Results / Conclusion / Appendix.

| Now | Use | Live counts | Notes |
| --- | --- | --- | --- |
| device(s), field device(s) | **data source(s)** | 11 / 7 / 36 / 21 / 5 / 4 / 13 | The symbol 𝒟 can stay. Related Works may keep "client selection", with "client (data source)" on first use. |
| UAV(s) | **drone(s)** | 11 / 8 / 6 / 7 / 1 / 9 / 4 | Add one line in Related Works: prior work says UAV, this paper says drone. UAV-titled citations then don't read as switching terms. |
| mule(s) as a noun ("the mule", "K mules") | **drone(s)**, with "data mule" only as the role, defined once | 5 / 1 / 22 / 9 / 17 / 1 / 2 | Table 3's headers say "K=1 mule". |
| mission (plan, time, clock, round), in-mission | **flight**, **in-flight** (D1) | 9 / 5 / 26 / 23 / 16 / 7 / 23 | Includes the titles of III.A, III.B, III.C and IV.B. |
| mission budget T\_miss, knee budget, stress budget | **flight time limit**, the **default limit** (knee) and the **tight limit** (stress) | 4 / 2 / 4 / 13 / 18 / 3 / 15 (budget) | Define each once in plain words (IV.B), and rename Table 3's columns to match. |
| RF class | **band** (D2) | 3 / 0 / 9 / 10 / 6 / 1 / 3 |  |
| communication time, dwell, expected communication time | **transfer time** |  | The advisor asked what "expected communication time" means (A10). |
| device deadline, service window | **deadline**, defined in plain words before the formula |  | The advisor asked what a device deadline is (A10). |
| scheduler(s), scheduling approaches | **baselines** | 2 / 6 / 1 / 5 / 6 / 1 / 1 | V.A's title is "Comparison with Existing Schedulers". |
| participant(s) | **data source(s)** (or "participating data sources") | 1 / 9 / 0 / 3 / 2 / 0 / 3 |  |
| contact, contact location | **visit**, **stop** (or keep "contact", defined once) | 2 / 4 / 13 / 4 / 7 / 1 / 15 | The abstract says "stops". |
| update yield, round-close rate | "updates collected per round", "rounds that produce a new model" |  | Plain glosses, at least on first use. |
| edge server | **server** | 0 / 0 / 3 / 1 / 0 / 1 / 0 | The abstract says server. |
| tactical, remote, DDIL | **disaster or disrupted** (natural events or cyber attacks) | keywords and intro | At the meeting you said you didn't want the paper to sound tactical. |
| Federated RF-aware Routing, FeRRy, FeRRYSim | **Ferry**, **FerrySim** | intro L214, eval L1139 |  |

When the pass is done, grep the live text for `device|UAV|\bmule|mission|RF class|budget|FeRR`. Every remaining hit should be justified, for example a cited work's own name.

**Status, 28 Nov:** applied to the abstract, Table 1 and Sections I and III–VI, and the grep over Sections III–VI is clean. Related Works and the appendix still use the old terms. One exception, from D1: "budget", "knee" and "stress" stay as defined names, and the mechanism figure's caption (now Figure 3) explains the plotted "mission time".

## To-dos by section

The Introduction comes first, because the advisor reviews it next. Tick each item off as it lands in Overleaf.

### Front matter (title, keywords, preamble)

- [x] **Keywords (L184–186):** restore a755132's set, "Federated learning, drone data mules, RF-aware route planning, disrupted networks, intrusion detection". e5732d4 brought back the old set, with *UAV* and *tactical*. \[carry-over A4, A5\]
- [ ] **Title (L102):** confirm when the abstract is approved (D8). \[asked\]
- [x] **Abstract:** widen the baseline groups if D4 calls for it. Otherwise leave it, since it is the template.
- [x] Remove the stale comment at L101 ("TODO(title)… the old title named HERMES"). \[cleanup\]
- [ ] Before submitting, hide the change notes (uncomment L84) and drop the `\textcolor{blue}{…}` wrappers. \[cleanup\]

### I. Introduction (L188–280), priority 1

- [x] **P1, setting and problem (L190–200):** rewrite as parts 1–2. Data sources are spread over a large area, and FL needs reliable connectivity to send their updates. That connectivity fails in disaster or disrupted environments (natural events, cyber attacks). Drop "tactical operations", "edge devices" and DDIL (D5). Keep the citations (zeng2016wireless, song2022comprehensive, gupta2015survey, mcmahan2017communication, kostage2025hifins, li2020federated). \[asked A3, A5\]
- [x] **P2, drones as data mules (L202–212):** define the drone as a data mule and say *why* it restores connectivity. Distance and signal strength are the data source's problem, and a drone flying close solves it. **Remove** "However, a mule has limited flight time and energy…" (L204–206) from here; it moves to P4. Keep the prior-work gap sentence and its citations, in plain words. \[asked A6, A7\]
- [x] **P3, Ferry and the claim (L214–224):** "We present Ferry, an RF-aware route planning framework that lets drones ferry model updates… so that FL stays fast and accurate under uncertain communication." Delete "a Federated RF-aware Routing framework" and "part of the mission decision". \[asked A1, A2, A8\]
- [x] **P4, challenges (new):** present the drone's constraints as what Ferry must solve. \[asked A7\]
  1. The band trade-off: a narrower band reaches farther but transfers more slowly, so the band decides which stops are needed and how long each takes.
  2. A drone has a limited flight time, so not every data source can be visited on every flight.
  3. The channel during the flight differs from the one planned for.
- [x] **P5, how it works and on what basis:** use the abstract's words. Before each flight, a model of each band's range and transfer rate (path loss → SNR → rate) picks the band and the stops that fit the time limit. It favors data sources that have waited longest. During the flight, the measured signal can trigger a band switch or a revision of the remaining stops. Say explicitly that this is **model-based** (an analytic radio model and a feasibility check), not learned. A learned variant was tested and didn't beat the rule. Name Plan, Adapt and RL here in one sentence, or leave them to IV.C. \[asked A9\]
- [x] **P6, validation and results (L226–237):** start with intrusion detection as the FL application, then CICIoT2023, then the prototype. Describe the baselines with the abstract's fairness clause. Then the results in the abstract's order. \[carry-over A10–A12\]
  - 69.3% against 83.7%, and the 71% target
  - 23–32% sooner
  - travel cut from 140 s to **18 s** (the intro now says "under 20 s")
  - baselines on the same band match the plan
  - +19/26 s from choosing the band at each stop (exploratory)
  - the lead shrinks at 10 MB and with 2–3 drones

  Drop "Under tighter budgets, Ferry also improves update freshness" (the abstract dropped it) and the bare names "FedEx and Deadline-Heuristic".
- [x] **Contributions (L239–274):** rewrite so each answers a P4 challenge. Remove "finite mission budget", "participant coverage" and "feasibility test", or define them. \[carry-over A1, A7, A10, A11\]
  1. The band as a route-planning decision (the range against rate trade-off).
  2. A planner that picks the band and stops from a range and transfer-rate model within the flight time limit, and revises them in flight from the measured signal. It uses the same check before and during the flight.
  3. A prototype that trains a real intrusion-detection model, with the server, drones and data sources as separate processes. FerrySim runs the same planning logic for up to 96 data sources.
  4. A fair comparison with seven adapted baselines, showing where the gain comes from and where it shrinks.
- [x] **Roadmap (L276–280):** match the renamed section titles. \[cleanup\]
- [x] **Done when:** every term is defined before it is used, the intro follows the abstract's order, and every number matches the abstract (see the numbers check below).

### Table 1, related-work comparison (L292–393)

- [x] Caption: "…FL, **UAV** Mobility, and RF-Aware…" becomes **drone**. The column "In-Mission Replanning" becomes **In-Flight Replanning**. \[carry-over A4, A1\]
- [x] Row labels with "UAV" (UAV Multi-Community FL, UAV-Enabled Asynchronous FL, Value-Aware UAV FL): keep them as the cited works' own terms and rely on the note in Related Works, or rename them. Pick one and apply it everywhere. \[carry-over A4\]
- [x] Check that each column matches a challenge named in intro P4, so the table supports the claim. \[carry-over A7\]

### II. Related Works (L410–472)

- [x] Add one line where drones first appear: prior work says UAV, and this paper says drone. \[carry-over A4\]
- [x] Use "data source" when describing *our* setting. Keep "client" when describing FL client-selection works, glossed once. \[carry-over A3\]
- [x] Replace "part of the mission decision itself" (L435) and "remaining mission budget" and "finite mission budget" (L460, L472) with route-planning and time-limit wording. \[carry-over A1, A10\]
- [x] **Align the novelty sentence with the abstract's claim.** \[carry-over A8\]

  L447–450 says Ferry "does not claim RF-aware trajectory planning itself as novel", and that its distinction is how the RF choice changes the feasibility and duration of carrying FL updates. Keep that honesty, but word it the way intro P3 and P4 do. What is new is choosing the band as part of the route for ferrying FL updates, judged by time to model accuracy. Otherwise a reviewer reads "RF-aware route planning framework" in the abstract and "not novel" here.
- [x] **Set up the fairness argument early:** end each paragraph by naming which baseline in IV.C comes from that line of work. \[carry-over A11\]
  - participant selection: Oort and FedCS
  - physical transport: FedEx
  - learned trajectories: Model-Aided RL
  - freshness: MAX-AoI and Value-Aware FL
- [x] Grammar \[cleanup\]:
  - "heteroge- neous" (L417)
  - "can eventually forwards a communication path" (L424–425)
  - "should be jointly optimize" (L438)
  - "equired" (L459)
  - "asynchronous and hierarchical FL study address" (L462)

### III. Methodology (L474–1136)

- [x] **Section title and opening (L889–891):** rename "Ferry Methodology" to something like "The Ferry Framework". Open by stating **the basis of every decision**: \[asked A9\]
  - a radio range model (Eq. 1) and a transfer-time model (Eq. 2)
  - an outage estimate (Eq. 6)
  - a feasibility check (Eqs. 3–5)
  - a search over bands and stop orders, scored by Eq. 4
  - in flight, a deterministic rule driven by the measured SNR
  - a learned ranking, evaluated only as an alternative
- [x] Point to the overview figure here if D7 is adopted. Done 29 Nov: the opening cites Figure 2.

**III.A System Model and Mission Workflow (L893–916)**, to become *System Model and Flight Workflow*

- [x] "static field devices 𝒟" becomes "data sources 𝒟". "UAV data mules" becomes "drones acting as data mules", and "mule visits" becomes "drone visits". \[carry-over A3, A4\]
- [x] Pass 1 and Pass 2 become the **collection pass** and **delivery pass**, or keep the small caps and gloss them. \[carry-over A1, A13\]
- [x] **Define T\_miss** as the flight time limit and say what it stands for (D3: battery endurance; energy is a cost, not a limit). \[asked A10\]
- [x] **Define "band"** here (D2), before III.B uses it. \[carry-over A10\]
- [x] Fix "differing by at most one device. and plan independently" (L902) and "completes a two-pass mission In Pass 1" (L905). \[cleanup\]

**III.B RF-Aware Mission Planning (L918–1075)**, to become *RF-Aware Route Planning*

- [x] RF class becomes band, keeping the symbols b, B\_b and R\_b. \[carry-over D2\]
- [x] "expected communication time" (L943–945) becomes **expected transfer time**. \[asked A10\]
- [x] **Deadline (L956–972):** before the formula, add one plain sentence on what a data source's deadline means: how long it can wait before a drone must visit it. Say why it changes after each visit. Move the priority sentence (L971–972) ahead of the formulas. \[asked A10\]
- [x] **Energy E in Eq. 4 (L1015–1022):** define it where it first appears, as a propulsion-energy estimate used as a small cost, consistent with D3. \[asked A10\]
- [x] "mule" becomes "drone" in the feasibility text (L974–1001). \[carry-over A4\]
- [x] Optional, for space: shorten the 2-OPT description (L1070–1075).

**III.C In-Mission Adaptation (L1077–1099)**, to become *In-Flight Adaptation*

- [x] **Open with the advisor's own definition of RF awareness:** when the measured channel differs from what was planned, switch the band or revise the remaining stops. Then say what triggers it (each stop's measured SNR) and how it decides: \[asked A9\]
  - the fastest band that still reaches the assigned data sources
  - the same feasibility check
  - moving the nearest stop forward
  - dropping infeasible stops
- [x] The learned alternative gets one sentence: it only ranks choices the rule already found feasible. \[carry-over D6\]
- [x] Fix `\sysname checks`, which is missing `{}` (L1091), and "and and" (L1099). \[cleanup\]

**III.D Model Aggregation and Delivery (L1101–1135)**

- [x] Mule becomes drone, device becomes data source, and edge server becomes server. \[carry-over A3, A4\]
- [x] Grammar: "and reduce the contribution" (L1106–1107); "the version i for training" (L1120). \[cleanup\]

### IV. Evaluation Methodology (L1137–1376)

- [x] **Opening (L1139–1140):** start with "We validate Ferry with intrusion detection as the FL application…", then describe the prototype and FerrySim. Fix the spelling `FeRRYSim`. \[asked A12, A2\]

**IV.A Prototype and FL Workload (L1142–1176)**

- [x] Reorder into five parts: \[asked A12\]
  1. The FL application is intrusion detection. Optionally add one sentence on why: it is a security application whose data sit on many edge sensors, which ties back to the cyber-attack disruption in the motivation (inferred).
  2. The dataset: CICIoT2023, binary labels, 20,000 training and 6,000 test flows.
  3. The model and the 1 MB payload.
  4. The prototype's separate processes.
  5. What is simulated: drone movement and the channel, with energy estimated. This should match the abstract.
- [x] "each UAV mule, and each field device" (L1148) becomes "each drone and each data source". \[carry-over A3, A4\]
- [x] **Remove the duplication in the FerrySim paragraph (L1163–1170).** "FerrySim differs from the prototype in four ways" is followed by a repeat of the two sentences before it. List the four differences once. \[cleanup\]

**IV.B Network and Mission Environment (L1179–1244)**, to become *Network and Flight Environment*

- [x] Device becomes data source, and UAV becomes drone. Word the band ranges (60, 120 and 232 m) the same way as III.A. \[carry-over\]
- [x] **Energy and the time limit (L1235–1241):** fix "impose no a battery limit", and state D3 here. \[asked A10\]
- [x] **Knee and stress budgets:** give each a plain name and one plain definition, and use the same names in Table 3 and the results. \[asked A10: the budget is never defined\]
  - The default limit is the shortest limit whose mean update yield reaches 95% of the best pilot yield.
  - The tight limit is half of it.
- [x] Backhaul (L1241–1244): add a clause saying what it is, the drone-to-server upload link at the dock (inferred). \[carry-over A13\]

**IV.C Compared Approaches (L1246–1350): fairness** \[asked A11\]

- [x] **Open with the fairness argument:**
  - None of the baselines was designed for exactly this problem. Each keeps its own selection or ordering rule and is adapted to the same setting: drone and speed, layouts, channel, time limit, seeds and aggregation (FedEx-Merge excepted).
  - The baselines fly the wide band because their original designs have no band choice. The wide band is the fair default: it has the fastest transfer rate, and these designs assume fixed communication.
  - The pinned-band runs (V.B) then give them Ferry's band too, which is the direct like-for-like test.
- [x] **Group the approaches by origin (D4)** in the text and in Table 2 (an "Origin" column, or grouped rows). State that this makes **seven** baselines.
  - FL participant selection: Oort, FedCS
  - freshness scheduling: MAX-AoI, Value-Aware FL
  - drone-based collection: FedEx, plus its variant FedEx-Merge
  - learned drone routing: Model-Aided RL
  - a simple reference: Deadline-Heuristic (say where it comes from, since it has no citation)
  - the no-drone reference: Live-FL
- [x] Table 2 descriptions: device becomes data source, and "mule scheduler" becomes "drone". \[carry-over\]
- [x] L1346, "the baseline schedulers use the wide RF class": give the reason (see the first item). \[asked A11\]
- [x] RL training details (L1316–1333): move them to the appendix if space is short (D6). Fix "six discount factors between and 0 to 0.99" (L1323). \[cleanup\]

**IV.D Metrics and Statistical Analysis (L1352–1375)**

- [x] **Primary metric:** the time from the first takeoff until the global model first reaches **71% intrusion-detection accuracy on the held-out test set**. Keep the reason for 71%: 80% of Deadline-Heuristic trials reach it, and calling every flow benign scores 66.7%. \[asked A12\]
- [x] Give final accuracy the same weight the abstract gives it (69.3% against 83.7%). \[carry-over A12\]
- [x] Gloss the flight metrics in plain words: updates collected per round, rounds that produce a new model, freshness (rounds since a data source last contributed), missed deadlines, time-limit overruns and energy. \[carry-over A10\]

### V. Results (L1531–1769)

- [x] **Opening (L1533–1539):** remove the stray "effects." and the duplicated "detailed supporting experiments are reported in Appendix…" line. Turn the paragraph into a map in which each subsection answers one plain question (see the table below). \[asked A12: what the other experiments test is unclear\] \[cleanup\]
- [x] Open each subsection with its one-sentence answer. \[carry-over A13\]

| Subsection | Question it answers |
| --- | --- |
| V.A | Does Ferry make FL faster and more accurate than the baselines? |
| V.B | Where does the gain come from? |
| V.C | What changes with more data sources and more drones? |
| V.D | Which parts of Ferry matter? |
| V.E | Does learning help the in-flight decisions? |
| V.F | How does Ferry respond when the channel differs from the plan, and where does its lead disappear? |

**V.A Comparison with Existing Schedulers (L1541–1631)**, to become *Comparison with Baselines*

- [x] **Lead with the no-drone result**, now at the end (L1628–1630): Live-FL ends at 69.3% and Ferry-Plan at 83.7%. Time to target follows, in the abstract's order. \[carry-over A12\]
- [x] **Table 3:** \[carry-over A4, A10\]
  - Caption: "Scheduler comparison" becomes "Comparison with baselines at six data sources".
  - Headers: "K=1 mule" becomes "1 drone". Knee, stress and 300 s become the default limit, the tight limit and 300 s.
  - Define overrun and yield in the caption.
- [x] The tight-limit paragraph (L1621–1625) can stay here, worded plainly, even though the abstract dropped it. \[carry-over A10\]
- [x] Ferry-Adapt is *not* significantly faster here (168 against 179 s), yet the abstract cites +19/26 s from in-flight band choice. Add a forward pointer to V.F so the two don't read as a contradiction. \[carry-over A12\]

**V.B Source of the Performance Gain (L1633–1657)**

- [x] This section is the abstract's core claim, so it needs terminology changes only: RF class becomes band, and "contact locations" become stops. Fix "Ferry-Plan, restricted to the wide class reaches" (L1641). \[carry-over\]
- [x] Spell out the fairness reading: with the band fixed, the baselines' routes are as good as Ferry's, so the gain is the band choice. \[asked A11\]
- [x] Fig. `fig:mission-breakdown` caption (L1527): "Mean mission time" becomes flight time, "(N=6)" needs math mode, and "RF classes" become bands. \[carry-over, cleanup\]
- [x] The mechanism figure's caption (now Figure 3) put all three panels at N = 6, but only (a) and (b) share that setting; (c) shows the band choice across 6, 12 and 24 data sources, both budgets and three drones. Give each panel's setting in the caption, and cite (a), (b) and (c) where V.B uses them. \[found 29 Nov\]

**V.C Scalability (L1659–1699)**

- [x] The figure caption already says drones and data sources, but the text still says mules and devices. Make the text match. \[carry-over A3, A4\]
- [x] Check that "At N=12, the evaluated approaches are also close" still reads correctly beside the new 486 s one-drone time (L1680–1681). \[cleanup\]

**V.D Component Analysis (L1701–1715)**

- [x] Gloss the jargon (coverage, round-close rate, per-stop rule, age cap, dwell term). Or cut the subsection to two sentences and the appendix pointer to save space. \[carry-over A10, A13\]

**V.E Learning and Decisions During Flight (L1717–1732)**

- [x] Shrink it to the point that answers A9. The learned rule is no better than the deterministic one, and its gap over Model-Aided RL comes from the band (17 s against 142 s of travel), not the learning. \[asked A9; D6\]

**V.F Robustness and Limitations (L1734–1768): the advisor found the channel experiments confusing** \[asked A12\]

- [x] Split this into four labeled parts:
  1. **When the channel differs from the plan:** say what in-flight adaptation buys. This is where the abstract's 19 s and 26 s come from (against the baselines pinned to the narrow band, under the stricter contact model). Give the caveat (exploratory), and define the stricter contact model in one plain clause.
  2. **Where the band advantage disappears:** n = 2.7, 10 MB, larger fields, more drones.
  3. **Non-IID data.**
  4. **Limitations:** when training finishes, the 29% overrun under the tight limit and what pricing risk did about it, and no physical testbed.
- [x] Define "17 dB", "γ\_min" and "pinned" where they appear in the main text, or move them to the appendix. \[carry-over A10\]
- [x] Table V's last column, "Additional Reference", becomes "Other Baselines", since it lists the other baselines' times to target. \[asked 29 Nov\]

### VI. Conclusion and Future Work (L1770–1800)

- [x] **Rewrite it to mirror the new abstract.** It is still almost word for word the *old* abstract: "UAVs as data mules", "device deadlines, communication time, and the mission budget", "compared schedulers", "Under a tight mission budget… 71% of missions… 33 s". Cover parts 4–9 of the arc, with the same claim and numbers. \[carry-over A1–A12\]
- [x] Future work (L1796–1800): keep update readiness, channel uncertainty and the physical testbed. "measured UAV wireless links" becomes drone. \[carry-over A4\]

### Acknowledgment (L1803–1810)

- [x] The comment above it cites **IPDPS 2027**'s AI-disclosure rule, but this is a NOMS submission. Check NOMS's policy, then keep or adapt the wording. \[cleanup\]

### Appendix (L1815–2263), after the main text if time allows

- [x] Terminology pass using the sheet above. Live counts: device 13, UAV 4, mule 2, mission 23, budget 15, RF class 3. \[carry-over\]
- [x] "Age of updates is measured in mule missions" (the Table `tab:component-analysis` note) becomes rounds or flights. \[carry-over D1\]
- [ ] **"A stricter contact model" paragraph (L2098):** the abstract now cites its result, so make its first sentence a plain definition that can be quoted. \[carry-over A10\]
- [ ] Rename the column header "Additional Reference" in Table `tab:robustness`, and gloss its condition names. \[carry-over A13\]

## Found while editing

Steps 1 and 2 turned up five items that are not in the section lists above.

- [x] **Deadline-Heuristic's origin:** the repo doesn't say where this baseline comes from. Table 2 now calls it a "deadline-ordered reference"; add a clause or a citation.
- [x] **Figure labels:** Figures 3 and 5 (the mechanism and learning figures) print "knee budget", "stress budget" and "mission time". The text keeps knee and stress as defined names, and the Figure 3 caption explains "mission time". Done 29 Nov: the figures now print "flight time" and "3 drones", regenerated with `scripts/exp5/paper_figures.py`.
- [ ] **Abstract change to report:** on 28 Nov the abstract's baseline groups gained "freshness-aware scheduling (e.g., MAX-AoI)". Tell the advisor, who hasn't seen it.
- [ ] **Bibliography:** the test compiles used the repo's `biblio.bib`. Compile on Overleaf before submitting, in case its bibliography differs.
- [ ] **Old text kept as comments:** each rewritten section keeps its earlier text, commented out. Delete those blocks once the advisor approves, so the source stays readable.

## Page budget

The main text now fits in 8 pages and the paper in 12, by the NOMS limits as reported. These are compiles of the draft with the change notes hidden:

| Version | Where the main text ends |
| --- | --- |
| Before the revision (e5732d4) | page 9, right column, 169 pt down |
| After step 1 (ceab830) | page 9, right column, 326 pt down |
| After step 2 (fd56fcc) | page 9, left column, 683 pt down (near its foot) |
| After step 3 (1a56bc7) | page 8, right column, with the AI disclosure; 12 pages in total, about 13 lines spare |
| With the two new figures (16ab42f) | page 8, right column, with the AI disclosure; 12 pages in total, no lines spare |
| Figure 2 shorter, key text restored (21e9122) | foot of page 8, right column, with the AI disclosure; 12 pages in total, about 2 lines spare |
| 8-page set, figures revised (0596f23) | page 8, right column, about 8 lines spare; 12 pages in total, half a column free on page 12 |
| Narrow-band rows in Figures 3 and 5 (fbc9f6b) | page 8, right column, about 5 lines spare; 12 pages in total, a quarter of a column free on page 12 |
| Final review fixes (320749f) | page 8, right column, about 3 lines spare; 12 pages in total, about 5 lines spare on page 12 |
| 249-word abstract (fa7970f) | page 8, right column, about 16 lines spare; 12 pages in total, about 17 lines spare on page 12 |
| Final-accuracy columns (e919803) | page 8, right column, about 10 lines spare; 12 pages in total |
| Energy in V.B, speed in the limitations (e9b3015) | page 8, right column, about 7 lines spare; 12 pages in total |
| Full-width Table III with energy (eeff2fd) | page 8, right column, 4 lines spare (checked by adding filler lines); 12 pages in total, page 12 full to within about a line |
| Appendix trimmed (682d00d) | page 8, right column, 4 lines spare; 12 pages in total, about 11 lines spare on page 12 (both checked by adding filler lines) |
| 82% sentence in IV.D (0a890bc) | page 8, right column, 3 lines spare; 12 pages in total, about 11 lines spare on page 12 (both checked by adding filler lines) |
| Full-paper set (29420ec) | page 8, right column, 3 lines spare; 12 pages in total, about 11 lines spare on page 12 (both checked by adding filler lines) |
| AI disclosure names the figures (4ca56f2) | page 8, right column, 3 lines spare; 12 pages in total, about 11 lines spare on page 12 (unchanged) |
| Room for the nine-author block (acb6031) | with the author block: page 8, right column, 3 lines spare; 12 pages in total (filler-line checks) |

The cuts made so far, and those still available:

- [x] The duplicated FerrySim sentences (IV.A)
- [x] The RL training details, moved to Appendix B (IV.C)
- [x] The 2-OPT details (III.B)
- [x] V.E cut to one paragraph
- [x] V.D cut further, to two sentences (the appendix has the table)
- [x] V.F's numbers moved to the appendix, keeping its four questions and their answers
- [x] The orange change notes, hidden before submitting (they don't count, but they hide the real length while editing)

Step 3 made the rest of the cuts (commit 8a775c4). It moved reproducibility details to a new Appendix D, tightened the Results, Related Works and the Conclusion, set Table 2 in a smaller font, and cut appendix text that repeated the main text. The author block still to come may need a few more lines.

On 29 Nov the two new figures pushed the main text about a column past page 8; a flatter Figure 1 and shorter text in 20 paragraphs brought it back within 8 + 12 pages. Figure 2 was then made shorter and the most important cut text restored, so the main text again fills page 8 exactly. Later that day Figure 4 was rebuilt with the band panel and the learning figure was removed, which freed room again. The author block is no longer a risk: eight authors fit in IEEE's compact form at no cost.

## Numbers that must agree everywhere

Each figure the abstract states must read the same in the intro, the results and the conclusion.

| Fact | Also stated in | Check |
| --- | --- | --- |
| No drone: 69.3% final, the 71% target never reached | V.A (L1628–1630, "0.693") | Add it to intro P6 and the conclusion. Use one format (69.3% or 0.693). |
| Ferry's final accuracy is 83.7% | V.A ("0.837 for Ferry-Plan") | Say that it is Ferry-Plan. |
| 23–32% sooner | V.A (179 s against 232–263 s), intro, conclusion | It leaves out FedEx-Merge (296 s), which is fine if D4 calls FedEx-Merge a variant. |
| Travel about 140 s → 18 s | V.B ("about 18 s"), intro ("under 20 s") | Make the intro say 18 s. |
| Baselines on the same band match the plan | V.B: 184 s for all three on narrow; 179 s automatic, not significant |  |
| +19 s and +26 s from per-stop band choice | V.F; Table `tab:session` (148 against 167 s, and 125 against 151 s) | V.A needs the forward pointer. |
| Lead not significant at 10 MB | V.F |  |
| 2–3 drones: approaches similar | V.A (53–64 s with three), V.C (lead 16–18 s and 7–10 s, not significant beyond one drone) |  |
| Seven baselines | intro (twice), IV.C, Table 2 | Settle with D4. |

**Checked 28 Nov:** the abstract, introduction, Section V and the conclusion agree on every row. The intro now says 18 s, and IV.C and Table 2 count the seven baselines. Related Works has no numbers, and the appendix agrees (19 and 26 s, 10 MB). On 29 Nov, Appendix A's stress-budget update ages were corrected to N = 6, and the freshness result in V.A uses the same study.
