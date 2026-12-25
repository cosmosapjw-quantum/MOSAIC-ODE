# MOSAIC-ODE project instructions

## Research identity

MOSAIC-ODE is an integrated solver product, not a collection of unrelated papers. Mature methods should be reused where possible. Experimental topology/ML/GPU ideas are added because they may improve the integrated solve, not because each must be independently novel.

## Current next-development targets

1. vector repeated implicit steps;
2. Robertson and large-mu Van der Pol;
3. topology-active reduced candidate spaces;
4. current-IVP low-rank preconditioning;
5. executable CUDA CandidateBundle and fused scoring;
6. topology-guided shared-linearization/block-Krylov experiments;
7. runtime RHS specialization;
8. CUDA Graph speculative epoch after kernel contracts stabilize.

## Approval-sensitive changes

Do not silently change:

- mainline ODE scope;
- DAE research-only status;
- original residual/error acceptance semantics;
- FP64 validation requirement for accepted GPU proposals;
- topology/homotopy role separation;
- implementation-language constraint.

## Solver result and backup procedure

Run from the Git root. `make preproduct-benchmark` covers linear vector and stiff Robertson. `make benchmark STEPS=2 SEED=17 RTOL=1e-8` covers the scalar variants. Set `ATOL` to override the scalar or component-wise absolute tolerances. Set `RESULTS` to select a local storage scope. The default is `artifacts/generated`.

Each successful problem and method has a single `runs/<key>/table.json` or `table.npy` and a `success.json`. The key covers solver provenance and inputs. Index paths are relative to the index. To refresh the plot and report without solving, run `PYTHONPATH=src:. .venv/bin/python -m harness.tools.solver_views artifacts/generated/preproduct_benchmark.json`. Cached wall times are historical measurements. `INDEPENDENT=1` always creates an independent run. The in-memory benchmark functions still compute fresh results unless passed a Store.

N11 timing commands remain uncached by default. Only use `--store DIRECTORY` on the diagnostic campaign or ablation command for exploratory reuse (which tags reused timings explicitly). `benchmarks/reaction_reference.py` caches into `--store` (default `artifacts/generated`) unless `--independent` is passed; use a separate fresh reference alias directory for independent references. Reference aliases are relative symbolic links to verified tables. Existing regular NPY files are preserved. No cached sample enters cold or warm qualification. Do not modify the frozen N11 records.

`scripts/package_bootstrap.sh [SCOPE [extra-input ...]]` builds a local latest.zip with project files, tracked evidence and default-store raw tables and failures. It checks the previous manifest, rejects omissions and archive chains, and verifies a staged restore before replacement. Restore into an empty directory. Rebuild native code from source and check the hashes in SHA256SUMS.json before analysis. The separate release script produces versioned distribution artifacts. Keep those and unique references, failed runs and active locks out of cleanup. Storage admission and cleanup rules are in AGENTS.md.
