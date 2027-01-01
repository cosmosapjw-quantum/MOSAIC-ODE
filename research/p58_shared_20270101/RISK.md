# P58 shared-host cost forecast audit

Historical diagnosis only. The three P57 raw JSON receipts are byte-pinned in
`benchmarks/p58_risk.py`. Design followed inspection of these data. This
retrospective replay cannot certify future performance or a release.

## R1–R10 · causal model

| Step | Derivation and decision |
|---|---|
| R1 | For a single IVP let A denote the CPU process, B forced transfer, V automatic transfer. Score wall time from child start through exit. Use separate histories per workload, device, binaries and transfer configuration. |
| R2 | At V's decision only the prefix cost P is available from that run. Let L be the smallest prior A process time. For r in {1, 4/5} the remaining economic budget is M = floor(rL) − P. |
| R3 | The observed residual R = V.outer − P includes all uncharged time, including earlier startup. Admission requires forecast U ≤ M. Score R > U, R > M and V.outer > r A.outer separately. Only the last comparison uses the realized paired CPU time. |
| R4 | For exchangeable residuals, the next draw is a strict new maximum with probability at most 1/(m+1) by rank symmetry. Equality holds without ties. A three-sample maximum has only 75% continuous marginal coverage. A maximum needs m ≥ 19 for nominal 95% marginal coverage. |
| R5 | An analogous bound holds for CPU minima. Joint marginal error ≤ 2/(m+1) by union bound would need m ≥ 39 for 95%. Shared scheduling, different B and V code paths and admission conditioning preclude assuming these guarantees. |
| R6 | For B write p = prefix, J = joined, T = internal ns. Disjoint components z are J − p, outer − T, setup, H2D, kernel, D2H, release, close, and T − J − sum(postjoin phases). Their sum is outer − p. Adding concurrent bootstrap again biases costs upward. |
| R7 | Let d be the vector of componentwise historical maxima. The sum of d dominates the maximum of the observed sums. Peaks need not coincide. This is conservative on training data only. |
| R8 | A slow current prefix can signal contention. Substitute max(d₁, ceil(P maxᵢ[(Jᵢ−pᵢ)/pᵢ])) for d₁. This scales the exposed bridge including waiting. The approximation can overreact to prefix I/O and miss sudden GPU contention. No fitted coefficient or post-run host snapshot enters the rule. |
| R9 | Score before updating. Expand L, d and slope with completed A/B blocks only. Never learn from selectively routed V. Historical extrema can drive persistent abstention. Any new calibration epoch needs separate prospective validation. |
| R10 | Two schedules may share the whole prefix, then one deschedules V past M. No finite forecast controls arbitrary shared-host delay. Preserve CPU abstentions, log load before admission when available, and evaluate fresh paired processes under concurrent use. |

## C1–C10 · implementation and checks

Run at repository root with `python -m benchmarks.p58_risk` and
`python -m pytest -q tests/test_p58_risk.py`.

| Step | Experiment | Finding |
|---|---|---|
| C1 | Verify SHA-256 of RESULTS, REFINEMENT and STRICT in the P57 directory. | A changed digest is rejected. |
| C2 | Reconstruct all original frozen decisions across eight sizes. | All 68 original gates reproduced, including abstentions. |
| C3 | Require closed, nonoverlapping A/B arms, matching key and successful forced GPU completion. | Substitution of V, key drift and duplicate calibration rejected. |
| C4 | Reconstruct disjoint integer timings. | Residual identities hold. Impossible join, excess component time, shadow and clock corruption rejected. |
| C5 | Test exact floor and ceiling at the boundary and beyond signed 64-bit intermediate products. | Integer fractions preserve ties and upward rounding. |
| C6 | Challenge ordering with a modified forced B outcome for 8192 v0. | The v0 forecast stays fixed, v1 changes. History sizes 3, 4, 5, 6 then 7 across repeats and strict trials. |
| C7 | Replace the frozen scalar maximum by the sum of component maxima. | Known residual misses fall from 23 to 6 across both policies. |
| C8 | Scale the bridge by prefix slowdown. | A remaining 10240 s0 miss exceeds both forecast and budget, yet passes against its paired CPU. |
| C9 | Expand from strictly earlier complete blocks. | No observed misses among 48 known transfers. Only 34 would remain admitted. |
| C10 | Inject an arbitrary post-admission delay after an identical prefix. | Budget failure is possible even for an admitted prefix. Keep the forecast experimental. |

## Results

Each cell shows retained transfers / original known transfers, followed by
forecast misses among retained, budget misses among retained, and paired losses.
There were 36 break-even and 32 strict opportunities. P57 routed 20 to CPU.
Their hypothetical GPU times stay missing. Every candidate is a subset of
the original transfers.

| Rule | Break-even | 20% saving |
|---|---|---|
| Frozen maximum | 32/32 · 13 · 0 · 0 | 16/16 · 10 · 1 · 0 |
| Component maxima | 32/32 · 4 · 0 · 0 | 12/16 · 2 · 1 · 0 |
| Prefix-scaled bridge | 28/32 · 0 · 0 · 0 | 12/16 · 1 · 1 · 0 |
| Expanding prefix-scaled bridge | 26/32 · 0 · 0 · 0 | 8/16 · 0 · 0 · 0 |

The expanding strict rule retained only 12288 and 16384. At 4096 all
automatic trials used CPU. This replay provides no evidence of a GPU win
there. It assumes the same prefix and unchanged route costs for retained
decisions. The extra cost of running the predictor and effects on later host
load require actual prospective trials. No clean-room condition is imposed.
