# Ferry paper: revision checklist (1 Dec 2026)

This checklist covers the next revision of the Ferry paper, for a 10-page, double-blind venue. Line numbers refer to `main_submission_fullpaper.tex` in this folder, at commit 4b63dacc. It lists what to fix and where; it does not supply replacement text.

## 1. Decide the story before rewriting

- [ ] **Write five one-sentence answers before editing,** as a planning aid:
  1. What is the problem?
  2. Why is it hard?
  3. What is the key idea?
  4. What is the main finding?
  5. Who is the paper for?
- [ ] **Have the advisors approve the abstract before rewriting the introduction.**
- [ ] **Decide whether the band finding is the central claim.** At six data sources, the gain comes from making the radio band part of the plan: baselines given Ferry's band match it (V.B, lines 2678–2686). This is the paper's most defensible finding.
- [ ] **Consider adding a formal problem statement in Section III.**
  - Section III gives no objective or constraints, so the method reads as a procedure.
  - The planner optimality analysis supplies one:
    - a problem statement (`docs/experiments/planner_optimality/problem_statement.md`);
    - an NP-hardness proof (T1);
    - an exact solver that matched the planner's exact search on all 528 small layouts (`docs/experiments/planner_optimality/phase3_results.md`).
  - A short statement plus one hardness sentence would justify a heuristic planner.
  - The optimality gap at larger N (Phase 4) is not done yet, so don't promise it.

## 2. Abstract (lines 224–258)

- [ ] **Put the problem and why it is hard before "We present".** Today 42 words of setting lead straight into "We present Ferry". The three challenges appear only in the introduction, after "We present":
  - the band and the route depend on each other;
  - the flight time limit;
  - the channel can differ from the plan.
- [ ] **State the idea, not the sequence of steps.** Lines 229–232 walk through the before-flight and during-flight steps.
- [ ] **Cut the results.** 142 of the 249 words (57%) come from "We evaluate" onward, and they carry 11 numbers: 1 MB, 69.3%, 71%, 83.7%, 23–32%, 87%, 140 s, 18 s, 15–20%, 19–26 s and 2 MB. Keep one or two.

## 3. Introduction (lines 364–494)

- [ ] **State the challenges before "We present Ferry".** The paragraph at line 408 opens with "We present" and only then lists them.
- [ ] **Shorten the results paragraph** (lines 449–463) to the finding. It repeats the abstract's numbers.
- [ ] **Recast the contributions** (lines 465–494) as contributions rather than features:
  - bullets 1–2 describe what the system does;
  - bullet 3 is an artifact (the prototype and FerrySim);
  - bullet 4 is evaluation method (paired seeds, Holm).

## 4. Related work (lines 716–797)

- [ ] **Rework line 763:** "Client selection and freshness-aware scheduling address another part of the problem." The paper never sets up a problem with parts. Open each paragraph by saying what that body of work does about the problem the paper defines.
- [ ] **Consider moving the "X is our baseline" sentences** (lines 742, 760, 774–776) to IV-C, Compared Approaches. That keeps related work about differentiation.
- [ ] **Be ready to defend every cell of Table I** (lines 512–614). A row where "ours" checks all six columns invites the question of whether the columns were chosen to fit Ferry. Partial marks are honest where they apply.

## 5. Results (Section V)

- [ ] **Expand or cut V.D and V.E.** Both are thin:
  - V.D, Component Analysis (lines 2803–2808), is one short paragraph;
  - V.E, Learning (lines 2835–2839), is three sentences.

  The venue allows no appendix, so moving them there is not an option.
- [ ] **Decide how much room the RL result gets.** V.E says Ferry-RL does not beat Ferry-Adapt. The RL arm is a core track of the project, so either explain why learning doesn't help at N = 6 and where in-flight decisions do help (Adapt at N = 12 with three drones, line 2782), or keep it short.
- [ ] **Promote the strongest appendix evaluations into the main text**, within the one-page budget in section 6. Candidates are appendix C (the stricter contact model, pricing channel risk) and the component table (Table IV).
- [ ] **Have a co-author check the headline numbers** against the results, using `scripts/exp5/accuracy_energy_stats.py` and the scorers.

## 6. Fit to 10 pages

**Measured layout.** Built with Tectonic and Times-metric fonts, with no author block; confirm on Overleaf.

- 12 pages in total.
- The main text ends on page 8.
- The 36 references run from page 8 to page 9.
- The appendix fills about pages 9–12: A components, B learning, C robustness, D implementation.

**The limit.** At most 10 pages, including references, figures and tables, and no appendix.

- [ ] **Budget about one page beyond today's main text and references.** About two pages of appendix must go. Split that page between the problem statement and any promoted results.
- [ ] **Move the reproducibility details (appendix D) to an artifact description** with a persistent ID, such as Zenodo, after acceptance.

## 7. Double-blind

- [ ] **Remove the author block** from the Overleaf copy. The repository copy has none.
- [ ] **Write citations that could identify the authors in the third person.**
- [ ] **Consider the public repository.** The paper's `.tex` files are public here under the same title, so a title search leads to them. Consider a different title for the submission, or keeping these files private during review.
- [ ] **Remove other identifying details:** funding acknowledgments, repository links, and wording such as "our testbed at …".

## 8. AI disclosure (lines 3022–3036)

- [ ] **Move it to an Acknowledgments section**, as IEEE's policy requires. It must name the AI system, the sections with AI-generated content, and the level of use.
- [ ] **Update it after the rewrite** so it matches what is true. It now says an AI assistant drafted and revised text in every section.

## 9. Writing checks

- [ ] **Follow a model paper's flow.** Take one closely matched, well-written paper from the reference list and follow its paragraph flow, not just its template.
- [ ] **Check every sentence.** It should have a subject, connect to the one before, and use only terms already introduced.

## Order of work

1. The five answers and the contribution list.
2. The abstract, approved by the advisors.
3. The introduction, contributions and related work, plus the Section III problem statement.
4. The results restructured (V.D and V.E, promotions), and the paper cut to 10 pages.
5. A co-author checks the numbers, and the whole paper is read by the co-authors.
6. The advisors' pass.
7. Anonymity, AI disclosure and page checks before submitting.
