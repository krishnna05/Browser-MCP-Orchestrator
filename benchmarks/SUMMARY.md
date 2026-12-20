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
