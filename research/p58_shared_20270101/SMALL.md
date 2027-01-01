# P58 | Small-grid FP64 suffix

Scope is one dimensionless Dirichlet Brusselator trajectory, 16–4096 **sites**, two unknowns per site, 101 scheduled outputs. This is a benchmark DSO. Keep automatic policy selection and production admission separate. See [P57 baseline](../p57_cold_crossover_20270101/RESULTS.json) and the P58 campaign for hardware evidence.

## Theory R1–R10

1. **R1, target.** In the four P57 validation blocks at 4096 sites, median CPU process time was 259.4981 ms, forced process time 265.9765 ms, suffix launch through synchronization 122.5049 ms. With CPU times $A_i$, GPU process times $B_i$ and suffix times $K_i$, a hypothetical uniform multiplier on $K_i$ alone would need $\rho\le\min_i[(0.8\min A-B_i+K_i)/K_i]=0.45314$ for every GPU observation to beat even the fastest CPU by 20%. This is a conservative sensitivity calculation with all other costs frozen. A barrier count alone cannot certify this target.
2. **R2, frozen operator.** For $q=0.02(N+1)^2$, $\delta=1/(\gamma h)$ the diagonal blocks of $W=\delta I-J$ are $(\delta+4+2q-2uv,-u^2\,;\,2uv-3,\delta+u^2+2q)$ in row order. Off-diagonal blocks are $-qI$. The fixed boundary values $(1,3)$ enter the RHS. The derivative there vanishes with respect to the interior unknowns.
3. **R3, pivoting.** Retain P56's intra-block partial row pivot, original-row growth and small-pivot veto. Solve both columns for $T_L=D^{-1}L,T_R=D^{-1}R$. A scalar tridiagonal shortcut does not extend to the generally noncommuting condensed blocks. Failure of a partition need not imply singularity of $W$.
4. **R4, additive interface.** Each 128-site tile contributes a left reduced RHS and a correction at its right separator. Assemble $g_i=g_i^0+g_{i-1}^1$ for $i>0$ and $g_0=g_0^0$. Preserve addition order and use disjoint stores.
5. **R5, elimination.** At stride $s=1,2,4,8,16$, active odd multiples form $p_i=D_i^{-1}g_i$ and send $R_{i-s}p_i$ left and $L_{i+s}p_i$ right. Even multiples subtract their left then right contributions. This is substitution into the two adjacent equations, so the retained rows agree with the P56 Schur system by induction.
6. **R6, reconstruction.** Solve the root once per replica. Descending through the strides computes $x_i=p_i-T_Lx_{i-s}-T_Rx_{i+s}$, omitting the right term if absent. Missing lanes participate with initialized values in every full-mask shuffle. No wrap-around edge is used.
7. **R7, replication cost.** There are $m=\lceil N/128\rceil\le32$ separators. Every CTA uses one warp for this same short solve and keeps only its endpoints. Useful separator work grows from $O(m)$ to $O(m^2)$ across the grid. In exchange, the centralized return barrier disappears. This trade is explicitly bounded by the single-warp limit.
8. **R8, stage locality.** Each stage needs $z_i=y_i+\sum_{j<s}a_{sj}k_{ji}$ and its left/right neighbors. The preceding solve already published all $k_j$. Recomputing only two halos per full tile in the original order removes the global write/read of intermediate $z$. Each CTA still synchronizes before consuming neighbors.
9. **R9, barrier budget.** Per ordinary attempt P57 uses two factor barriers, eight solves with three apiece, seven stage exchanges and three decision/commit barriers. P58 uses $2+8(2)+0+3=21$ versus 36. Both counts exclude two entry barriers and early exits. Local barriers remain.
10. **R10, admission.** Keep the original-row normalized residual for all eight stages, WRMS, rejection history, previous accepted PI error and clipping. Reject invalid pivots or nonfinite data. A CPU recovery, numerical discrepancy, process slowdown or cost-bound violation must remain visible. Require fresh-process comparisons against the improved CPU with the same checkpoint and tolerances on a shared host.

## Implementation and verification C1–C10

1. **C1.** [DSO](../../benchmarks/p58_small.cu) keeps the P57 preparation and P56 suffix ABI. It dispatches 1–32 CTAs to P58, 33–64 to P57 and larger legal grids to P56. Cooperative capacity is checked for the selected function.
2. **C2.** [Schur cache](../../benchmarks/p58_small_schur.cuh) gathers 128 local and 32 upper entries. Only the LU is initialized and consumed at upper root zero. The original factorization runs once per attempted step.
3. **C3.** Reserve 128 additional doubles after the previous scratch range for four 32-lane mailbox channels. The first solve barrier publishes all contributions and the second protects next-use overwrites.
4. **C4.** Warp zero executes the replicated upper solve. Retain the original cached local forward/backward routines and their block synchronization. Each owned separator has a finiteness check.
5. **C5.** [Stage code](../../benchmarks/p58_small_device.cuh) computes the 28 lower-triangular $c_{sj}/h$ values once per CTA per trial. Two lanes load halos, including on a partial final tile. The stencil reads shared storage after a block barrier.
6. **C6.** Keep the original status, checkpoint echo, ledger, history and output validation. No speculative change is made to CPU-owned state by the preparation entry.
7. **C7, host algebra check.** A transient C++20 harness compiled the actual separator body and P56 helpers with GCC 14.2 and contraction disabled. Thirty-two host threads simulated shuffles with two barriers per exchange. For $m=1,\ldots,32$ use $D_i=(3,.1;.05,3.5)$ except $i\bmod3=0$ where $D_i=(.02,4;3,-.1)$, $L=(-.35,.12;.02,-.3)$, $R=(-.4,-.01;.05,-.35)$ and $x_i=(\sin(i+.15m),\cos(2i-.13m))$. Form $Wx$ with the left term sent separately. Across 528 block rows with 187 flips, zero mismatches against serial CR using the same factors. Maximum component error against manufactured truth was $4.45\times10^{-16}$ or less. This checks lane arithmetic only.
8. **C8, host index check.** A Python model compared the 130-slot stage tile and two halos with full-array neighbor triples for all 23 regular CUDA test lengths above 15, stages 0–7, including one-site tails. All 266,152 triples agreed. This checks indexing, independent of device synchronization.
9. **C9, device test.** [Regression](../../tests/cuda/test_p58_small.cu) compares every result byte with P56, checks long-double original-row residuals and manufactured truth, and exercises forced local and interface swaps. Expect 216 successful RHS and eight vetoes including perturbed singular blocks and nonfinite inputs. This linear test covers 1–4096 sites. Full integration begins at 16 sites. Report device outcomes separately from the host checks.
10. **C10, build and performance boundary.** The SM86 integration build reported 138 registers, 46,176 shared bytes per block and no spills. Compare fixed-stop P57 and P58 suffixes before attributing a process change to this kernel. Also measure actual automatic handoff, preparation, exits and recovery in the external wall clock. Keep all concurrent-load samples. The DSO alone supplies no scheduling guarantee.

From repository root with CUDA on a cooperative SM86 GPU, run the following before the fresh-process experiment.

~~~sh
nvcc -std=c++17 -O3 --fmad=false -gencode arch=compute_86,code=sm_86 -Xptxas=-v -Xcompiler=-fPIC --shared benchmarks/p58_small.cu -o p58.so
nvcc -std=c++17 -O3 --fmad=false -gencode arch=compute_86,code=sm_86 tests/cuda/test_p58_small.cu -o check58
./check58
~~~
