# Testing emergent properties

## Can regime mixing hide local forecast failures?

[DISC-001 · #6](https://github.com/45ck/llm-quant/issues/6) starts at grade 0. The register holds the current assessment. The issue tracks work and review.

| Decision element | Proposed test |
| --- | --- |
| Decision | Estimate scenario coverage |
| Interaction | Compare pooled and stratified coverage under matched interval widths. Reserve entire time blocks. |
| Independent unit | nonoverlapping time block |
| Baseline | historical empirical quantile |
| Outcome | coverage error and interval width |
| Stop or narrow the claim | New blocks show undercoverage or a wider range hides the error. |
| Possible use | Flag unstable scenarios in offline risk reports. Preserve research-only use and all existing limits. |

## How to test a mechanism

1. Compare the joint behaviour with each factor alone and neither factor. For an additive null, estimate the joint outcome minus each single-factor outcome plus the baseline. Choose a defensible scale. For feedback, remove the link and replay the same inputs. Record the smallest counterexample and any direct assumptions that could explain it.
2. Search prior work before claiming novelty. Record all attempted variants, data origins, seeds, software revision and costs. Freeze a minimum useful effect, uncertainty rule, search correction and stopping conditions in the native study plan. Commit the plan before opening independent outcomes. A reused holdout becomes exploratory.
3. Test an alternative mechanism and a negative control. Report uncertainty by independent unit, adverse outcomes and the regime where the effect disappears. Preserve null results. If evidence fails, narrow, reject or withdraw the claim and revert dependent recommendations.
4. Compare a reversible intervention with the strongest feasible alternative under equal resources. Predefine a downside limit and rollback. Measure incremental benefit less implementation, supervision, failure and opportunity costs. For nonfinancial outcomes report physical or user units alongside costs. Repeat independently before recommending adoption.

## Evidence required at each grade

Grades describe a claim only. Existing research, quality and operational decisions retain their own meanings and authority.

| Grade | Evidence key | Minimum review |
| --- | --- | --- |
| 0 | proposal | Question, comparator, independent unit, outcome and rejection rule |
| 1 | observed_interaction | Reproducible joint effect with controls and uncertainty in the stated system |
| 2 | independent_reproduction | Separate calculation or implementation with independent assumptions checked |
| 3 | mechanism_and_falsification | Ablation, rival explanation, sensitivity and failure boundary |
| 4 | held_out_observations | Frozen test on independent observations outside the simulator |
| 5 | controlled_intervention | Authorised controlled comparison, side effects and decision threshold |
| 6 | repeated_net_benefit | Independent repeats with realised net value, costs and downside |

## Record and review

Copy a proposal in [register.json](register.json) with a fresh ID and issue. Use proposed at grade 0, investigating during testing and supported only at grade 6. For rejected, inconclusive or withdrawn claims keep the last defensible grade and add a disposition object. Preserve earlier versions in Git and link superseding decisions. Never rewrite sealed evidence.

For every grade from 1 through the current grade, add a distinct object under its evidence key. A disposition uses the same fields. Store reviewable, non-sensitive reports under evidence/ beside this guide. Include source revision, protocol, raw result references, independent reviewer and decision in each report. Use a redacted receipt for restricted data. Never commit credentials, personal data or unpublished material to a public repository.

| Field | Required value |
| --- | --- |
| file | Relative report path such as evidence/interaction.md |
| sha256 | Lowercase SHA-256 digest of that report |
| result | Estimate, units and uncertainty |
| limits | Scope and known failure conditions |
| reviewer | Independent review reference |
| reproduce | Exact reproduction command or controlled review procedure |

Run from the repository root with Python 3.9 or later.

```sh
python3 -B emergence/check.py && python3 -B emergence/test_check.py
```

The checker tests structure, distinct report hashes and file integrity. Reviewers must check scientific merit, independence, eligibility, unregistered claims and authority. A passing check alone cannot establish any of these.
