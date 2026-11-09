# Brief: adversarial review of the project plan

## What you are reviewing

`/Users/nathangendler/vscode/ml4fg-project/docs/PLAN.md`. This is the plan for a two-person course final project (Columbia ML4FG, a Machine Learning for Functional Genomics course). The plan covers the midcourse report (2 to 5 pages, 13% of grade), the final report (5 to 7 pages, 59%) and a 5-minute video (15%). Budget: $100 of GCP credit. Section 2 lists design decisions the owner has already made. Do not relitigate them unless one is wrong on the facts or makes the plan fail. If so, say why with evidence, and flag it as an owner decision.

## Context to read

| File | Why |
|---|---|
| `/Users/nathangendler/Downloads/ML4FG-handoff/HANDOFF.md` | Project history, data links, course rules summary, risks |
| `/Users/nathangendler/Downloads/ML4FG-handoff/submitted/Proposal.txt` | What was promised, including the interim-report commitments |
| `/Users/nathangendler/vscode/ml4fg-project/docs/instructor-feedback.md` | Instructor feedback the plan must answer |
| `/Users/nathangendler/Downloads/ML4FG-handoff/xchrom-reference/model_utils.py` and `train.py` | The XChrom reference (`XChrom_model`, `Generator`, `train_XChrom`) |
| `/private/tmp/claude-501/-Users-nathangendler-vscode/749626b5-2116-45f6-a422-c8ef7fb9353c/scratchpad/scripts/` | The Mac benchmark: `data_facts.py`, `bench.py`, `facts.json`, `bench*.json` |
| `/Users/nathangendler/Downloads/ML4FG-handoff/research/project-A-brief.md` | Prior work notes |

You may search the web and read public code (for example TranscriptFormer, scBasset, scvi-tools SCBASSET, CellTypist, pychromVAR, MOODS) to verify a claim. Do not download large datasets, create cloud resources or install into the base Python environment.

## Your lens

You are given one lens in your prompt. Stay mainly in it, but report any blocker you see outside it.

## What counts as a finding

A finding is a concrete defect in the plan: something that would produce a wrong or unfair result, waste a large share of budget or time, miss a course requirement or proposal commitment, or ignore instructor feedback. Each finding must name the plan section or step, say what goes wrong in a concrete scenario, and give evidence labelled MEASURED (you read or ran it; cite the file and the function or class, never a line number) or INFERRED (your reasoning). Propose a fix. Say whether the fix is a plan edit or needs an owner decision.

Severity:
- **blocker**: the plan as written produces an invalid result or cannot be executed.
- **major**: a real defect that materially weakens the result, wastes budget or time, or misses a requirement.
- **minor**: a real but small defect.
- **nit**: wording, polish, or a preference.

## Report format (under 700 words)

1. A table: id, severity, plan step, finding (one sentence), evidence (label and source), proposed fix, plan edit or owner decision.
2. Below it, one short paragraph per blocker or major finding, with the concrete failure scenario.
3. A final line, exactly one of:
   - `VERDICT: GOOD TO GO` if you have only nits or nothing.
   - `VERDICT: NOT YET` otherwise.

## Constraints

- Read-only. Write nothing outside your own scratchpad. Message no one.
- Put no person's name in anything you write, except names of tools, papers' tool names, and TF gene names.
- Be adversarial but honest. Do not pad with weak findings. A finding you are unsure of is labelled INFERRED and kept to minor unless you can show it matters.

## Round 2 and later

This is a later review round. The plan was revised after earlier rounds. Earlier reports and the confirmer's verdicts are in `docs/reviews/round<N>/`. Read them. Do not repeat a finding that the plan now fixes. Do raise it if the fix is wrong, incomplete or introduced a new defect. Decisions the owner made after round 1 (scoring rule, no depth term in the grid, coarse held-out classes, untrained-embedding reporting, parity by weight loading, and after round 2: scBasset on a training-metacell column, per-dataset TF lists, untrained TFs kept as keys, one bone marrow fold, and after round 3: metacells fixed as the training unit, main vs adaLN as a second pre-registered endpoint, win = CI above 0 in at least 2 of 3 PBMC folds) are now in section 2 and are owner decisions. Challenge one only with evidence that it makes the plan fail.

The benchmark and probe scripts now live in `/Users/nathangendler/vscode/ml4fg-project/bench/`. The downloaded PBMC file is still at `/private/tmp/claude-501/-Users-nathangendler-vscode/749626b5-2116-45f6-a422-c8ef7fb9353c/scratchpad/dl/pbmc.h5` (read-only use). Write any scratch files under `/private/tmp/claude-501/-Users-nathangendler-vscode/74e9180a-ee7f-4204-862e-08560fec66f4/scratchpad/`.
