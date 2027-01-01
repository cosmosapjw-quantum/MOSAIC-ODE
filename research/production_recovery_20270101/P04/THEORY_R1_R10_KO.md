# P04 · 외부 솔버 동일 오차 대조 — R1–R10 및 C1–C10 기록

**계획 ID**: `MOSAIC-RECOVERY-20270101` · **노드**: `P04` · **상태**: `achieved` (완전 조사·원장 결속 기준 충족, 포괄 우월성 주장 금지)
**선행 영수증**: `P03` = `6c6b68e1be0a2918f62d30abaef0a3e692139d45680264e9fd005d2084437c74`
**고정 후보 A (post-P06)**: `build-verify/mosaic_cohort_cowork_v10p` = `2548abf526beaa00a97b79bb93e8028a8040209216be32c480e56f149bc57310`
(P03 시점 바이너리 `f67d788c3a18d54eb2aa59678f5c2c8b293dca734dcbe24f7016aa534f42527e` 대비 12/12 셀 `traj_sha256`, `stdout_bin_sha256`, `step_fingerprint` 완전 일치 확인)
**정책 학습 피드백**: `false` (P04 결과를 P06/P08/P09/P10 정책 학습에 절대 공급하지 않음)

---

## R1–R10 (설계·이론·사전 계약)

- **R1 (질문)**: 고정된 CPU 후보 `A` (`--arm A --phase cold --emit-step-fp 1`)는 동일 오차 허용 기준 E 하에서 6개 외부 비교군(SciPy `Radau`, SciPy `DOP853`, SUNDIALS `CVODE 6.4.1`, Hairer `RADAU5`, `Diffsol`, `VigilODE`) × 4개 확인 PDE × 3개 목표 오차(`1e-4, 1e-6, 1e-8`) = 72키 전수 조사에서 어떤 일치·불일치·미가용·타임아웃·실패 분포와 쌍대 속도비를 보이는가?
- **R2 (근거)**: 선행 S08 결과는 `matched=3, unmatched=31, unavailable=36, failed(timeout)=2`였다. S08의 2개 타임아웃은 `scipy_dop853:brusselator:2048:{1e-4, 1e-6}`이며 당시 호스트 `load1 ≈ 28.5`였다. 또한 S08은 `vigilode` 라이선스를 `internal_research`로 오표기했고 어댑터 미구현과 패키지 미설치를 구조적으로 분리하지 못했다.
- **R3 (정의)**:
  - **기준 E**: 전역 상대 L2와 성분별 `max(1, max_t |R_j|)` 정규화 시각별 RMS 최댓값 각각에서 두 오차 `a, c`와 참조 차 `d = err(BDF, Radau)`에 대해 `d ≤ τ/100`, `max(a,c)+d ≤ τ`, `min(a,c)-d > 0`, `(max(a,c)+d)/(min(a,c)-d) ≤ 1.25`를 모두 요구한다.
  - **101시점 출력**: 4개 PDE (`brusselator` 512/2048 on `[0,10]`, `gray_scott` 2048 on `[0,100]`, `allen_cahn` 4096 on `[0,10]`), 모두 `101 × dim` FP64 유한 배열 검증.
  - **속도비 정의**: `matched`이고 완전한 `15/15` 엄격 일치 `AB/BA` 쌍을 갖춘 키에서만 `exp(mean(log(T_comp / T_mosaic_A_with_fp)))` 및 PCG64(`20261214`) 10,000회 부트스트랩 95% 신뢰구간을 보고한다. 그 외 69키의 속도비와 쌍대 타이밍은 `null`이다.
- **R4 (경쟁가설)**:
  - H0: S08의 `scipy_dop853:brusselator:2048` 타임아웃은 수치 발산/무한 루프다.
  - H1: 해당 타임아웃은 공유 호스트 과부하(`load1 ≈ 28.5`)에 따른 벽시계 초과이며, 정상 부하에서는 유한 시간 내 종료 후 `unmatched`로 귀결된다.
  - H2: post-P06 `A`에 `--emit-step-fp 1` 계측 비용을 포함하면 S08 대비 `scipy_radau` 속도비는 감소하지만 1보다 큰 상태를 유지할 수 있다.
- **R5 (유도 — RHS 동등성 척도)**: 1D Brusselator의 확산 계수는 `coeff = 0.02·(m+1)²`이며 `dim=2048`(`m=1024`)에서 `coeff ≈ 2.10×10⁴`, `||y||_∞ ≈ 3`, 연산자 척도 `coeff·||y||_∞ ≈ 6.39×10⁴`이다. `scipy.sparse` CSR matvec와 C 스텐실 `coeff*(u_l - 2u + u_r)`의 덧셈 결합 순서 차이만으로 `~1 ULP × coeff × ||y||_∞ ≈ 1.42×10⁻¹¹`의 절대 차가 발생한다. 따라서 `max|f_c - f_py| / max(1, |f_py|)` 대신 연산자 정규화 후방오차 `max|f_c - f_py| / max(1, coeff·||y||_∞) ≤ 10⁻¹³`을 판정 기준으로 삼되 비정규화 값도 투명하게 병기한다.
- **R6 (독립 반례)**: `tests/test_recovery_external.py`에 해석해 `y' = -y, y(0)=1, t∈[0,1]` 검증(`scipy_radau`, `scipy_dop853`, 및 `libsundials-dev` C 스모크), CVODE 잘못된 인자(`--case 99/-1`, `rtol=nan/-1`, 알 수 없는 플래그), 비정상 종료 코드(`exit 7`, `SIGKILL`), 절단/잘못된 길이/NaN/Inf 출력, 깨진 JSON 및 `success=false`, SIGTERM 체크포인트 보존 타임아웃, `unmatched`/미달 `<15`쌍 속도비 거부, 동결 디렉터리(`v1.0q`, `S08`) 쓰기 거부를 포함했다.
- **R7 (판별 계산)**: `6×4×3 = 72` 전수 조사에서 `matched` 3키 × 15쌍, `scipy_dop853:brusselator:2048:{1e-4,1e-6,1e-8}`의 120초 제한 내 종료 여부 및 오차, `cvode_shared_driver` 4개 PDE RHS 후방오차, 6개 비교군의 어댑터 vs 설치 vs 소스 존재 vs 라이선스 매트릭스를 판별한다.
- **R8 (판정 규칙)**: 72키 상태와 원시 로그 해시가 전수 일치하고, CVODE RHS 후방오차 ≤ 10⁻¹³, P03 12/12 비트 동일성, `matched` 전 키 15/15 쌍 및 `step_fingerprint` 포함이 확인되면 기록 요건 `achieved`로 판정한다. 단, 미가용·불일치가 1건 이상이면 `broad_superiority_claim_prohibited=true`를 유지한다.
- **R9 (교란 요인)**:
  - 도함수 권한 비대칭: `brusselator` 1D에서 MOSAIC A는 `provided_band_jac`, SciPy `Radau`는 `finite_diff_with_sparsity` (`sparse SuperLU`), CVODE는 `provided_band_jac` (`ml=mu=2`). `gray_scott`/`allen_cahn` 2D에서 MOSAIC A는 `function_only`, CVODE는 `function_only_spgmr` (무전처리).
  - 공유 호스트 부하 차이: S08(`load1 ≈ 28.2–28.8`) vs P04(`load1 ≈ 1.32–1.74`).
  - 계측 비용 포함: P04는 모든 `A` 실행에 `--emit-step-fp 1`을 켜서 `MOSAIC-STEP-FP-V1` 해시 비용(`fp_overhead_ns`)을 `A`의 경과시간에 포함시켜 보수적으로 비교한다.
- **R10 (구현 계약)**: 단일 스레드 환경(`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`), 팔당 120초 제한, `SIGTERM` 체크포인트 복구(`last_valid_t`, `max_rhs_t`, `last_rhs_evals`, `elapsed_s`, `returncode`), `benchmarks/run_recovery_external.py`와 `tests/test_recovery_external.py` 신규 생성, 원자료 HDD(`/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P04/`) 보관, 기존 `S08`/`v1.0q`/제품 코드 무수정.

---

## C1–C10 (실행·검증·판정 기록)

- **C1 (재현 명령 및 해시)**:
  - `.venv/bin/python -B -m benchmarks.run_recovery_external --out-dir /media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P04 --summary research/production_recovery_20270101/P04/EXTERNAL.json`
  - `.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_recovery_external.py tests/test_shared_external.py` → **17 passed in 2.58s**
  - `benchmarks/run_recovery_external.py`: `4b8807f37e1dd16410775710202181091ca9c480d0a0fd06a6811b6bb8440924`
  - `tests/test_recovery_external.py`: `0f3b400fe96926532a29095b5ec8a955e2e27a2a820ce6ef6aae7635ab9aaf22`
  - `cvode_shared_driver` (신규 컴파일, S08과 바이트 동일): `dc166dbead591f264cf0c8773004d91611cf1832a84db3ccf158573cd75478f9`
  - `external_raw_72.json`: `9c154cd5d342324e10acb051436bdca5b706777a86f2e282f8cbc25fe49df370`
  - `EXTERNAL.json`: `2d94b3e7f52ef0c75aca7e456c0b7f61dd37e63c99a1d32161534b6e10fb6d30`
- **C2 (최소 실패 보존)**:
  - 1차 실행(아카이브: `.../P04/attempts/run1_unscaled_parity/external_raw_72.json`, `9107d06da77f84073099b8de0ecf3ca7839f4a979f62961291a819beb1e3cce7`)에서 비정규화 `max_rel_diff` 기준이 `brusselator:2048`에서 `1.023e-11`로 실패해 `qualified_limited`를 반환했다. 진단 결과 연산자 척도 `6.39×10⁴` 대비 후방오차 `2.243e-16`(~1 ULP)임을 확인하고 2차 실행에서 두 지표를 병기하도록 수정했다.
  - 2차 실행 완료 후 `unavailable` 36키 분기의 `continue`가 `raw_log_sha256` 기입을 건너뛴 버그를 pytest가 검출했다. `benchmarks/run_recovery_external.py`의 `if/else` 분기를 수정하고, 활성 36키·타이밍은 단 한 바이트도 변경하지 않은 채 이미 닫힌 36개 `unavailable` JSONL 원본의 해시만 보충 기입(`raw_log_sha256_backfill_note`에 명시)했다.
- **C3 (6개 비교군 어댑터 vs 설치 진단 매트릭스)**:
  - `scipy_radau` (1.18.1, BSD-3-Clause): `adapter=true`, `installed=true`, `source_local=true`, `available=true` (`ready`).
  - `scipy_dop853` (1.18.1, BSD-3-Clause): `adapter=true`, `installed=true`, `source_local=true`, `available=true` (`ready`).
  - `sundials_cvode` (6.4.1 / `libsundials-dev 6.4.1+dfsg1-3build4`, BSD-3-Clause): `adapter=true`, `installed=true`, `source_local=true`, `available=true` (`ready`).
  - `hairer_radau5` (`radau5` 1996-07-09 / 2002-01-18, **BSD-3-Clause** `LICENSE_HAIRER`): `adapter=false`, `installed=false` (Python `radau5`/`assimulo` 없음), `source_local=true` (`/home/cosmosapjw/vigilode/crates/vigilode-bench/native/hairer/radau_decsol.f`, SHA-256 `dfb5925c...`), `toolchain=true` (`gfortran 13.3.0`, `liblapack-dev 3.12.0`). 벤더링·라이선스 검토 및 4-PDE Fortran/C 브리지 미구현으로 `unavailable`.
  - `diffsol` (`0.16.1`, **MIT**): `adapter=false`, `installed=false`, `source_local=true` (`~/.cargo/registry/src/.../diffsol-0.16.1` 캐시 존재), `toolchain=true` (`cargo`). NVMe 200 GB 경계(여유 `~215.9 GB`, `watch`) 하에서 수 GB Cargo 빌드 유예로 `unavailable`.
  - `vigilode` (`0.3.0-exp.2`, **MIT** — S08의 `internal_research` 오표기 정정): `adapter=false`, `installed=false`, `source_local=true` (`/home/cosmosapjw/vigilode` HEAD `47200402...`, `target/` 없음; 백업 `vigilode-preserved/physics-s25-agy-af567c63`는 git 번들·아카이브만 보관). NVMe 경계 하에서 Cargo 빌드 유예로 `unavailable`.
- **C4 (구현 결과 — 72키 상태 분포)**:
  - `matched=3, unmatched=33, unavailable=36, timeout=0, failed=0` (총 72키, 고유 72키, 원시 JSONL 72건 전수 해시 일치).
  - S08 대비 변화: `scipy_dop853:brusselator:2048:{1e-4, 1e-6}` 2건이 `failed(timeout)` → `unmatched`로 해소되었다 (`load1=1.35–1.74`에서 각 시도 `43.66–45.21s`, `returncode=0`). H0 기각, **H1 지지**.
- **C5 (회귀 및 단위 시험)**: `tests/test_recovery_external.py` + `tests/test_shared_external.py` **17/17 통과**. 해석해 3경로(`scipy_radau`, `scipy_dop853`, CVODE C 스모크) 및 음성 대조군 전수 통과.
- **C6 (과학 대조 — 참조·비트 동일성·CVODE RHS 후방오차)**:
  - `build-verify/references/{0..3}-{Radau,BDF}.npy` 8종 SHA-256이 P03 `confirmation_s04_readonly`와 전수 일치.
  - post-P06 `A`가 P03 12/12 셀에서 `traj_sha256`, `stdout_bin_sha256`, `step_fingerprint` 모두 비트 동일.
  - CVODE RHS 동등성(4개 PDE, `y0` 및 교란 상태):
    - `c0 brusselator 512`: `max_abs=7.887e-13`, `max_rel_unscaled=5.365e-13`, `scale=3995.37`, `bwd=1.974e-16` (통과)
    - `c1 brusselator 2048`: `max_abs=1.432e-11`, `max_rel_unscaled=1.023e-11`, `scale=63871.83`, `bwd=2.243e-16` (통과)
    - `c2 gray_scott 2048`: `max_abs=2.667e-17`, `bwd=2.667e-17` (통과)
    - `c3 allen_cahn 4096`: `max_abs=3.220e-15`, `bwd=1.215e-15` (통과)
- **C7 (비용 — `matched` 3키 15쌍 결과, `--emit-step-fp 1` 포함)**:

| 키 | 권한 (MOSAIC vs 비교군) | 선형계 (비교군) | MOSAIC A 중앙값 (fp 포함) | fp 오버헤드 중앙값 | 비교군 중앙값 | 속도비 (비교군/A) | PCG64 95% CI | AB / BA | S08 참고 |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `scipy_radau:brusselator:512:1e-04` | `provided_band_jac` vs `finite_diff_with_sparsity` | `sparse_SuperLU` | 11.825 ms | 1.242 ms | 64.725 ms | **5.619×** | [5.496, 5.759] | 5.570 / 5.674 | 7.814× (`load1≈28.6`) |
| `scipy_radau:brusselator:2048:1e-04` | `provided_band_jac` vs `finite_diff_with_sparsity` | `sparse_SuperLU` | 43.540 ms | 4.878 ms | 178.778 ms | **4.161×** | [4.090, 4.264] | 4.197 / 4.120 | 6.205× (`load1≈28.5`) |
| `sundials_cvode:gray_scott:2048:1e-04` | `function_only` vs `function_only_spgmr` | `CV_BDF+SPGMR` | 3.876 ms | 0.637 ms | 14.487 ms | **3.770×** | [3.666, 3.891] | 3.702 / 3.849 | 3.806× (`load1≈24.5`) |

- **C8 (복구 및 저장소 상태)**: NVMe 여유 `215.9 GB` (`watch`, 200 GB 워크스테이션 경계 이상 유지), HDD 여유 `487.6 GB`. 기존 S08/P03/v1.0q 파일 및 제품 소스 무수정. 1차 실행 원본 아카이브 보존.
- **C9 (독립 심사 대기)**: 본 노드는 `NODE_CLOSEOUT.json` 발급 전 상태이며, 독립 검토자가 `EXTERNAL.json`, `external_raw_72.json`, 72개 JSONL 로그 해시, 보충 기입(`raw_log_sha256_backfill_note`), 및 `THEORY_R1_R10_KO.md`를 검토해야 한다.
- **C10 (판정 및 한계)**:
  - **기록 요건 판정**: `achieved` (`status: "achieved"`).
  - **해석 제한**: `broad_superiority_claim_prohibited=true`. 전체 72키 중 단 3키만 동일 오차 기준 E에서 일치했고 33키는 불일치, 36키는 미가용이다. 특히 `brusselator` 1D에서 `scipy_radau`는 유한차분/SuperLU, `gray_scott`에서 `cvode`는 무전처리 SPGMR 설정이므로 포괄 우월성 주장이나 GPU 가속 주장으로 일반화할 수 없다.
