# Agent guidelines

Read **RESEARCH_POLICY.md** first. It is the current research-status authority;
older track documents and role prompts are not evidence of validated performance.
Preserve risk controls and source history. Research only; no live trading approval.

## Before every commit

```sh
noslop check --tier=fast
# or: black --check . && ruff check .
```

## Before opening a PR

```sh
noslop check --tier=slow
# or: pytest
```

Also run the affected research checks:

```sh
PYTHONPATH=src python -m pytest -q tests/test_decision_lab*.py
PYTHONPATH=src python -m llm_quant.decision_lab.catalog --check
python scripts/check_research_standards.py
python scripts/check_research_docs.py
```

Never use `git commit --no-verify`, force-push, weaken protections or hide a failed
check. Fix lint errors; justify any targeted suppression. If a required tool or
source is unavailable, say exactly which check was not performed; do not turn
that into a claimed pass. Any owner-authorized research publication with disclosed
limitations must retain those limitations in the PR and evidence receipt.

Use the resolved research environment for reproducible numerical work. No network,
brokerage calls or credentials in offline tests. Source/schema corruption, future
information, incorrect fees, missing outcomes and status drift need negative tests.

`noslop doctor` checks the optional local gate setup. Maintainers use Beads when
available; public contributions must not require private tracker access.

## Repo-local quantitative skills

Read [the skills index](docs/skills/README.md) and select the matching procedure in
`.claude/skills/quant-*/SKILL.md` for integration, data, backtesting, uncertainty,
experiment or QA work. The current RESEARCH_POLICY.md still takes precedence.
Optional libraries must not be imported or installed merely to discover a skill.

## Keep scientific and commercial conclusions separate

1. **Fundamental research.** State the mechanism, a rival explanation and an observation that would distinguish them. Record assumptions, uncertainty and contrary evidence. A study can finish here. Preserve negative results and open questions without inventing a buyer or a return.
2. **Applied research.** When exploring a use, identify the scarce resource, who has the problem and what they do today. Compare competing futures, including zero paid demand for software, substitutes outside the current industry and doing nothing. Specify what would overturn the business thesis.
3. **Experimental development.** Before recommending adoption, test an authorised, reversible intervention against the strongest feasible alternative. Separate stated interest from paid demand. Estimate incremental value after acquisition, delivery, supervision, failure and capital costs. Check whether imitation erodes the advantage. Report measured outcomes separately from projections.

Report the scientific finding and its limits first. Give a separate application decision with reasons. Options include further study, a controlled test, a different market or stopping. Mark commercial relevance as untested when appropriate. Existing project goals, evidence requirements and approval limits still apply.

## Discover, validate and apply emergent properties

For research that changes a model, experiment, prediction or decision rule, follow the [discovery protocol](emergence/README.md). Identify the interacting factors and an outcome neither alone explains. Link a register ID in the change or explain why no emergence claim applies. Routine maintenance needs no invented hypothesis.

Before inspecting confirmation data, freeze a comparator, rejection rule, held-out unit and, for application tests, the costs to include. Record failed searches and contrary cases. Require independent review for each promotion. Reject unsupported claims in review, including claims made outside the register. Preserve native qualification, safety, confidentiality and approval rules. A grade never authorises action.

Run `python3 -B emergence/check.py && python3 -B emergence/test_check.py` and report the exact revision, results, limits and any missing checks. Start with [DISC-001 · #6](https://github.com/45ck/llm-quant/issues/6).
