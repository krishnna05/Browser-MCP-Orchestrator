# OFFLINE SIMULATION · Controlled evaluation v1.0

**68 of 100 distinct tasks passed independent grading.** Each of three profiles recorded 86 workflow successes, including 21 false successes. The same 68 tasks passed across profiles. The 300 trials therefore contain 204 correct attempts, not 300 independent samples. The simulated models used the same literal extraction algorithm. These measurements cannot establish real-model accuracy, provider performance or savings.

## Experiment

Windows Python 3.13.5, seed 42, one repetition, 60-second workflow deadline, default 24-call ceiling. The application used the production graph, 147 fictional fixture pages, simulated MCP clients and a disposable history database. Source revision `54667683bbeae5e1dc80ef87577f173d1959e909` had local Phase 07 edits. The campaign's Python code digest was `d48de5ad32a331e7b17476a36c2c90d88373bd2276d30c515dd10785adab97a8`. See the [protocol and dataset checksum](README.md).

| Profile | Attempts | Correct | Workflow SUCCESS | False successes | Median ms | P95 ms | Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed sequential | 100 | 68 | 86 | 21 | 144.46 | 346.77 | 163.03 |
| Adaptive sequential | 100 | 68 | 86 | 21 | 139.60 | 233.85 | 149.15 |
| Adaptive parallel requested | 100 | 68 | 86 | 21 | 136.55 | 287.64 | 152.76 |

Each profile also returned 12 PARTIAL, one FAILED and one HUMAN_REVIEW_REQUIRED. All 100 attempts were assessable, with no campaign timeouts or harness errors. Wilson 95% intervals per profile were 58.34–76.33% for independent task success, 77.86–91.47% for workflow completion and 16.56–34.46% for the observed **24.42% false-success rate** (21/86).

## Quality and failure analysis

| Category | Correct / attempts | Workflow SUCCESS | False successes |
| --- | ---: | ---: | ---: |
| Simple extraction | 8/15 | 15 | 7 |
| Structured extraction | 15/15 | 15 | 0 |
| Multi-source research | 10/15 | 10 | 0 |
| Comparison | 15/15 | 15 | 0 |
| Numeric and date verification | 3/10 | 10 | 7 |
| Conflict detection | 6/10 | 6 | 0 |
| Missing information | 3/10 | 7 | 7 |
| Failure recovery | 8/10 | 8 | 0 |

Per profile, 157 of 181 published facts matched requested fields (86.74% precision), covering 157 of 166 expected facts (94.58% recall). Pooled factual F1 was **90.49%**. Structured field F1 was 100%. Requirement coverage was 166/186 (89.25%). Conflict precision was 6/6, recall 6/10 and F1 75%. Abstention accuracy was 3/10.

The independent checks supported 181/181 published claim-source associations, with all published factual claims cited and zero unsupported published claims. This does not guarantee relevance. A cited start date could be extraneous in a request for an end date. The simulator often selected extra fields or a neighboring property in missing-information cases. Three explicit abstentions earned credit despite their PARTIAL status.

Other overlapping failure labels included missing sources (11), missing facts (7), missed conflicts (4), failed verification (8) and incorrect abstention (7). A transfer-related fixture reached human review. A permanent navigation failure and an empty secondary source left requirements unmet. The evaluator simulator also emitted a malformed response in the incomplete collection case. These outcomes remain in the sample.

## Timing, cost and verification

- Of 100 adaptive parallel requests, 33 actually used parallel collection. On 32 matched successful collection pairs, total collection time was 1,708.162 ms sequential versus 888.696 ms parallel, a **1.92×** ratio with simulated delays.
- Across 86 matched workflow successes, adaptive parallel minus adaptive sequential mean end-to-end time was **+0.40 ms** (task-bootstrap 95% interval −11.62 to +11.66 ms). Adaptive sequential minus fixed was −11.08 ms (−28.96 to +4.65 ms). Fourteen pairs were excluded from each latency comparison. The adaptive parallel P95 was worse than adaptive sequential. There is no demonstrated general speed advantage.
- Each profile recorded 103 simulated model calls, 197 tool calls, 14 retries, one worker failure and 14,246 whitespace-based token proxies. The adaptive profiles each recorded one fallback and escalation. The fixed profile recorded neither. Across the campaign all 309 invocation IDs were unique and all used simulated model identifiers.
- Fictional estimates totaled **$0.018609 per profile**, including failed attempts. The illustrative cost per independently correct attempt was about $0.000274. Each profile had 98 completely priced runs and two no-call runs. Paired call and estimated cost reductions were both zero. No commercial prices or paid requests were used.
- Same-execution verification analysis covered 94 retained drafts per profile. All 193 candidate statements had source support, including opposing statements. The findings sections contained 181 supported statements. Disputed values are evaluated separately. No reduction in unsupported claims was measurable. Median verification overhead among drafts was 2.38 ms fixed, 2.70 ms adaptive sequential and 2.71 ms adaptive parallel.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m benchmarks.cli validate
.\.venv\Scripts\python.exe -m benchmarks.cli compare --mode offline --seed 42 --repetitions 1 --timeout 60
```

The default output directory is private. The full comparison excludes smoke runs and regression tests. Timing varies by machine and load. Neither a real-browser nor a live-model population is represented here.

## Phase 07.5 · OFFLINE SIMULATION · development only

Keep the preceding 100-task figures separate. The original experiment was `953a1466606e4acc985eca9004f4ecd9`. The [matched development protocol](README.md#phase-075-paired-protocol) used `25f1d9a3c67447949314e4880cec8f29` → `1d14e102334b43f3979efccad27f4220` with identical controls, seed 42, one repetition and 60-second deadlines.

| Metric per profile | Fixed sequential | Adaptive sequential | Adaptive parallel |
| --- | ---: | ---: | ---: |
| Independently correct | 61 → 83 | 61 → 83 | 61 → 83 |
| Workflow SUCCESS | 74 → 75 | 74 → 75 | 74 → 75 |
| False successes | 16/74 → 0/75 | 16/74 → 0/75 | 16/74 → 0/75 |
| False success rate | 21.62% → 0% | 21.62% → 0% | 21.62% → 0% |
| Fact precision | 88.46% → 100% | 88.46% → 100% | 88.46% → 100% |
| Fact recall | 96.50% → 100% | 96.50% → 100% | 96.50% → 100% |
| Fact F1 | 92.31% → 100% | 92.31% → 100% | 92.31% → 100% |
| Structured F1 | 100% → 100% | 100% → 100% | 100% → 100% |
| Citation correctness | 156/156 → 143/143 | 156/156 → 143/143 | 156/156 → 143/143 |
| Unsupported published | 0/156 → 0/143 | 0/156 → 0/143 | 0/156 → 0/143 |
| Conflict precision | 5/5 → 7/7 | 5/5 → 7/7 | 5/5 → 7/7 |
| Conflict recall | 62.50% → 87.50% | 62.50% → 87.50% | 62.50% → 87.50% |
| Conflict F1 | 76.92% → 93.33% | 76.92% → 93.33% | 76.92% → 93.33% |
| Correct abstentions | 3/8 → 8/8 | 3/8 → 8/8 | 3/8 → 8/8 |
| Incorrect abstentions | 0/76 → 0/76 | 0/76 → 0/76 | 0/76 → 0/76 |
| Requirement coverage | 91.82% → 99.37% | 91.82% → 99.37% | 91.82% → 99.37% |
| Simulated model calls | 86 → 86 | 86 → 86 | 86 → 86 |
| Tool calls | 167 → 175 | 167 → 175 | 167 → 175 |
| Fictional USD subtotal | 0.015743 → 0.016249 | 0.015743 → 0.016249 | 0.015743 → 0.016249 |
| Median workflow ms | 133.54 → 133.42 | 130.03 → 127.68 | 123.40 → 121.54 |
| P95 workflow ms | 226.24 → 239.08 | 217.74 → 183.86 | 223.45 → 260.39 |

Each profile had 84 paired tasks. **22 gained, 61 retained, 0 regressed, 1 still incorrect**. Correctness rose from 72.62% to 98.81%. Answerable cases retained one review and zero incorrect abstentions. The eight correct PARTIAL abstentions count toward independent correctness. Facts matched 138/143 then 143/143, with 156 then 143 published. Requirements matched 146/159 then 158/159. Conflict recall rose from 5/8 to 7/8. The two simulated identities share the same extractor. The three profiles are repeated conditions on the same tasks.

Extra source collection increased tool calls and the simulated subtotal by $0.000506 per profile. Fixed and parallel P95 worsened. The optimized simulator measured a 1.83× ratio of summed sequential to parallel collection durations across 34 eligible matched successes. The mean paired end-to-end difference was +4.50 ms parallel minus sequential on 75 successes. These are descriptive measurements with simulated delays, one repetition and uncontrolled host load.

The remaining failure was a transfer-related objective that required human review. The literal extractor still proposes distractors. Deterministic verification filters off-topic facts from published findings. Scoring and labels are unchanged.

## REAL LOCAL BROWSER + SIMULATED MODEL

All seven distinct development cases passed independent grading after the adapter fix. The separate title check passed against a synthetic page. Six development cases returned SUCCESS and one correctly returned PARTIAL. A disagreement request succeeded by identifying both conflicting values. No external websites or live models were used.

| Two-source timing in ms | Sequential | Parallel |
| --- | ---: | ---: |
| MCP initialization | 779.10 | 878.79 |
| Browser startup proxy | 1487.31 | 1988.32 |
| Navigation | 177.22 | 352.54 |
| Snapshot extraction | 19.50 | 26.61 |
| Session teardown | 738.89 | 879.59 |
| Collection | 6484.96 | 4278.63 |
| Overall workflow | 6619.39 | 4398.35 |
| Peak workers per trial | 1, 1 | 2, 2 |
| Peak ready sessions per trial | 1, 1 | 2, 1 |

The final S/P then P/S comparison used the same two sources, two workflows per condition, four sessions per condition and identical source-attributed evidence. Stage times are session medians. Startup includes the first tabs-list RPC. Collection and overall times are workflow medians. Both sources completed in every trial. Parallel collection overlapped startup and teardown, even when the ready intervals did not overlap. Individual stages were slower under contention. The sample is too small to predict general performance.

The initial comparison missed one accessibility role and returned PARTIAL. The adapter now captures that text explicitly. A later assertion incorrectly assumed every pair of parallel sessions would be ready at the same instant. The table separates worker concurrency from readiness. Independent tab and storage probes passed, including timeout and cancellation cleanup.

## Future live-model evaluation

Only a credential-free three-task preview ran. Commercial pricing, provider quality, external browser behavior and invoice costs remain unverified.
