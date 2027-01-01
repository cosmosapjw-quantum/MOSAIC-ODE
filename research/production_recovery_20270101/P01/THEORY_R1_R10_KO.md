# P01 · 후보의 출처와 지원 범위 (R1–R10 / C1–C10)

**상태:** `achieved` (독립 심사 및 `NODE_CLOSEOUT.json` 봉인 대기 · `HOLD` 유지 · 자동 승격/병합/태그 없음)  
**기준 브랜치/커밋:** `research/production-recovery-20270101` @ `877a16d7b2c4413a9e2263780d4467ab40c1ae61` (tree `df44627152d479e79826a863c1d51aa311dd9b7e`)  
**계획 DAG SHA-256:** `14dc8f8bfacca6c094bb556c08f2ab24f40b752226ed4654fae51d0d2a3096bc` (`docs/ssot/production-recovery-20270101/DAG.json`)

---

## R1–R10 · 사전 동결 및 출처 분석

- **R1 (검증 질문):** 세 트리(`db020119` S10 기준, `877a16d7` 회복 분기 인계, `fcb714a3` PCR/orbit 실험)의 차이를 정확히 분리해, 수락/감사/권한 계약을 보존하는 후보 A를 고정하고 지원 프로필과 복귀점을 SHA-256으로 결속할 수 있는가?
- **R2 (기존 근거와 조상 관계):** `git merge-base db020119 fcb714a3` 및 `git merge-base 877a16d7 fcb714a3`는 모두 `56c7211db6dcdbc6ab5108feb6dbf6e4ad83eceb`이다. 따라서 `db020119..fcb714a3`(118개)에 보이는 `S01`–`S10` 원장 삭제와 `audit_writer.has_io_error()`, `PolyAutoSession::audit_relay`, `bdf_nordsieck.cpp` 비유한 RHS 차단 삭제는 기능 개선이 아니라 `fcb714a3`가 S01–S10 커밋 이전에 분기한 데 따른 역행(regression)이다.
- **R3 (구현과 공개 경로 정합성):**
  - 공개 Python API: `src/mosaic_ode/api.py` (`Path 1`, lines 936–1021, `case_id` 내장 모드; 1025줄은 직후 `module_flags` 가드) → `weaveode._native.solve_ivp_mosaic` (`cpp/python_module.cpp:1031–1347`, GIL 해제 1293–1295) → `mosaic_ode::solve_ivp_mosaic` (`cpp/cowork/integrated_driver.cpp:1565–3248`).
  - **핵심 불일치 2건 (P06 이관 대상):**
    1. `cpp/cowork/integrated_driver.cpp:1688–1689`: `mosaic_query_capabilities_v2` 반환 직후 `caps.gpu_cowork_eligible = 1u; caps.shadow_probe_eligible = 1u;`로 무조건 덮어씀.
    2. `cpp/cowork/integrated_driver.cpp:1694–1698`: `WorkModelColdGate::decide_cold_tier`에 고정값 `TimeRange{5.0e6, 2.0e7}`(CPU 5–20 ms), `TimeRange{2.0e6, 8.0e6}`(GPU 2–8 ms)를 주입함.
  - **실행 커널 경로 차이:** `integrated_driver.cpp`는 `pde_api()->window_bdf1_solve_host`, `pde_api()->rodas5p_brusselator_pcr_step_host`, `vector_api()`, `api()->probe_create`, `traj_api()->jfnk_bdf_solve_host`만 사용하며 전체 궤적 `rodas5p_brusselator_trajectory_host`/`erk2d_trajectory_host`를 호출하지 않는다. 반면 `benchmarks/cohort_cowork_v10p.cpp`는 `caps.gpu_cowork_eligible`를 덮어쓰지 않고(lines 1695–1699), `--probe-prefix-budget`에서 `5*(paid+u+init) <= 4*a`를 검사하며, 전체 궤적 `traj_api()->rodas5p_brusselator_trajectory_host`/`erk2d_trajectory_host`를 호출한다.
- **R4 (후보 분리):** `877a16d7`을 수정 없이 **후보 A**로 고정한다. `fcb714a3`의 S01–S10 역행 hunk는 전부 `rejected_unsafe`로 기각한다. `cuda/s06_block_cr.cuh`, `cuda/s06init_trace.cuh`, `CMakeLists.txt` `MOSAIC_S06_*`, `device_trajectory_kernels.cu` hybrid/lean-init hunk는 `deferred_to_P05`로 분리한다. `advance_one_orbit_step`(D4 궤도 가중치) 및 `benchmarks/s06_orbits.hpp`는 경계·IC 불변성 증명이 전제되어야 하므로 P01에서 병합하지 않고 `deferred_optional_patch`/`reference_only`로 분류한다.
- **R5 (지원 계약 및 ABI):**
  - **필수 CPU 프로필:** Linux `x86_64` (`7.0.0-56-generic #56~24.04.1-Ubuntu`), `g++ 13.3.0`, `CMake 3.28.3`, C++20 `-O3 -Wall -Wextra -Wpedantic`, `MOSAIC_ODE_ABI_VERSION=2`. Python `>=3.11` (`3.12.3` + `numpy 2.5.4`, `scipy 1.18.1`, `torch 2.15.0+cu132`, `pytest 9.2.0`; 오프라인 `3.11.18`·`3.13.7`은 `torch` 미설치로 S01과 동일하게 네이티브 C-ABI 범위만 기록).
  - **별도 선택 CUDA companion 프로필:** `NVIDIA GeForce RTX 3070 Ti` (`sm_86`), 드라이버 `620.73.04`, CUDA `13.5` (`V13.5.79`), VRAM `8192 MiB`(관측 시점 여유 `7768 MiB`). 서브 ABI 버전은 모두 `1u`(`MOSAIC_FAST_CUDA_{ABI,PDE_ABI,VECTOR_ABI,TRAJ_ABI,NVRTC_ABI}_VERSION`), `RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE` 로드. **`inherits_prior_companion_qualification: false`**.
  - **오류/권한 계약:** 상태코드 `MOSAIC_OK=0`..`MOSAIC_GUARD_OVERLAP=8`, 도함수 정책 `FORBIDDEN=0`, `PROVIDED_ONLY=1`, `ALLOW_FD=2`, 거절코드 `0..16`.
- **R6 (사전 빌드 동반 라이브러리 주의점):** `build-cuda-verify/CMakeCache.txt`에는 `CMAKE_CUDA_ARCHITECTURES:STRING=75`로 기록되어 있으나 `cuobjdump`로 기존 `libmosaic_cuda_fast.so`(`de6e9349...`)를 검사하면 `sm_86` cubin 8개, `sm_75` cubin 8개, `sm_75` PTX 8개가 함께 포함되어 있다(`libmosaic_nvrtc_fast.so`는 임베디드 cubin/PTX 0개). 어느 쪽이든 P01에서 재빌드·재검증하지 않았으므로 자격 승계는 **0**이다.
- **R7 (불변성 기준 계산):**
  - `Q SSOT SHA256SUMS`: **11/11 OK** (`ca71c6bf...`)
  - `Q N01..N10/SHA256SUMS`: **105/105 OK** (10개 매니페스트)
  - `SHARED SHA256SUMS`: **28/28 OK** (`a2e48786...`)
  - S01 복귀 wheel(HDD `/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s01/wheels/`): cp311 `e8980c69...`, cp312 `66d35064...`, cp313 `231656c7...` **3/3 일치** (모두 `weaveode/_native.*.so` 단독, CUDA 동반물 0개).
  - 기존 실행 원장(`mosaic_v10`, `v10p`, `v10r`, `v10q`, `shared`의 `EXECUTION_STATE.json`): `db020119` 대비 **전부 불변**.
- **R8 (채택/기각):** `877a16d7`을 후보 A로 채택(무변경). `fcb714a3` 통째 병합 기각, 안전장치 역행 hunk 기각, Block-CR/Warp-PCR는 P05 비교군, D4 orbit는 증명이 있을 때만 선택적 검토로 보류. `benchmarks/step_oracle.py`의 `fcb714a3` hunk(`bool`/음수 `bwd_rep`)는 `db020119` lines 674–679의 `_strict_float` 및 `< 0.0` 검사로 이미 대체됨(`superseded_by_base`).
- **R9 (구현/저장소 계약):** `git research status` 및 `git research admit 500000000` 통과(exit 0, 가용 약 216.2 GB > 200 GB 워크스테이션 예비량). 빌드 병렬도 `--parallel 2`, 중복 venv 생성·`compileall` 금지, 로그 HDD 저장(`/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P01/`).
- **R10 (동결 범위):** `cpp/`/`include/`/`src/` 무변경. P02 담당 파일(`tools/replay_recovery_evidence.py`, `tests/test_recovery_attest.py`, `P02/`) 및 `AGENTS.md`, `EXECUTION_STATE.json`, `DAG.json` 무수정.

---

## C1–C10 · 실행 및 검증 기록

- **C1 (재현 기준 확인):** `HEAD=877a16d7b2c4413a9e2263780d4467ab40c1ae61`, `tree=df44627152d479e79826a863c1d51aa311dd9b7e`. dirty 파일은 `AGENTS.md`(워크스테이션 200 GB 예비량 정책 블록)와 `EXECUTION_STATE.json`(부모가 `P01`/`P02`를 `running`으로 설정)뿐이며 소스 파일 dirty 0.
- **C2 (사전 바이너리 괴리 확인):** 기존 `build-verify/mosaic_cohort_cowork_v10p`(`5deee715...`)는 `877a16d7` 이전 바이너리였다. 재빌드 후 `f67d788c3a18d54eb2aa59678f5c2c8b293dca734dcbe24f7016aa534f42527e`(350,864 B)로 갱신됨.
- **C3 (계약 대조):** `c_api.h`, `companion_loader.hpp`, `companion_loader.cpp`, `api.py`, `python_module.cpp`, `integrated_driver.cpp`, `cohort_cowork_v10p.cpp`의 권한·ABI·라우팅 차이를 모두 줄 번호로 매핑.
- **C4 (후보 빌드):** `setup.py build_ext --inplace` 및 `cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release` + `cmake --build build-verify --parallel 2` + `--target mosaic_cohort_cowork_v10p --parallel 2` 모두 `RC=0` (`build.log` SHA-256 `43e30d8d...`).
- **C5 (회귀 Suite A + B):**
  - `ctest --test-dir build-verify --output-on-failure`: **10/10 passed** (0.07s, `RC=0`).
  - `pytest -p no:cacheprovider -q --ignore=tests/test_recovery_attest.py`: **353 passed, 112 subtests passed** (81.00s, `RC=0`, `pytest_full.log` SHA-256 `99d07d2b...`).
  - `pytest -q -p no:cacheprovider tests/test_recovery_*.py --ignore=tests/test_recovery_attest.py tests/test_shared_cost_runner.py tests/test_shared_release.py`: **41 passed, 112 subtests passed** (1.85s, `RC=0`, `pytest_suite_b.log` SHA-256 `f544fc9a...`).
  - `tests/test_recovery_prefix.py` 단독 확인: **2 passed in 0.07s** (skip 0).
  - *병행 소유권 명시:* `tests/test_recovery_attest.py`는 Subagent B(P02) 병행 작성 중이므로 race 방지를 위해 명시 제외함.
- **C6 (정적/계획/이론 검증):** `validate_harness.py` (41개 필수 파일 + v1.0/v1.0r/v1.0p DAG), `validate_mosaic_v10q.py` (10 nodes), `validate_mosaic_shared.py --self-test` (locked=28, negative_tests=7), `validate_production_recovery.py` (HOLD, launch/release authority false), `benchmarks.recovery_experiment` (Schur 진단), `verify_theory.py`, `git diff --check` 모두 `RC=0` (`suite_static_ctest.log` SHA-256 `fa67d708...`).
- **C7 (저장소 비용):** 빌드 전 NVMe 가용 `216,306,585,600 B`, HDD `490,976,419,840 B` → 빌드 후 NVMe 가용 `216,238,649,344 B`(차이 약 68 MB), HDD `490,914,934,784 B`.
- **C8 (복귀점 확인):** S01 CPU wheel 3종 SHA-256/크기 모두 `BUILD.json`과 100% 일치 확인. `libweaveode_core.a`(`a280687e...`), `mosaic_native_factorial_driver`(`7aff2cde...`), `_native.cpython-312-x86_64-linux-gnu.so`(`f14a8a4d...`)는 소스가 `db020119`와 동일하여 증분 캐시에서 최신 상태로 재사용되었다(`rebuilt_in_p01: false`). `mosaic_cohort_cowork_v10p`(`f67d788c...`)만 P01에서 실제 재컴파일·재링크되었다.
- **C9 (미검증/제외 항목):** CUDA 동반 라이브러리 재빌드·`compute-sanitizer`·장치 수치성(P05), `integrated_driver.cpp` 덮어쓰기/고정 시간범위 제거(P06), `test_recovery_attest.py`(P02), 오프라인 Python 3.11/3.13 `torch` 런타임(P11).
- **C10 (판정):** P01 수락 기준 전 항목 충족(`CANDIDATE.json` `"status": "achieved"`). 독립 검토 후 부모 에이전트가 `NODE_CLOSEOUT.json`을 작성·봉인한다.
