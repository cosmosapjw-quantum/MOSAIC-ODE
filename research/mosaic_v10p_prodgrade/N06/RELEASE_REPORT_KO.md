# MOSAIC-V10P-PRODGRADE-20261226 최종 출시 보고서 (`DAG_CLOSED` / `SCOPED_RC`)

- **계획 / 노드:** `MOSAIC-V10P-PRODGRADE-20261226` / `M10P-N01`–`M10P-N06` (`DAG_CLOSED`, `next_node: null`, `automatic_next_versions: 0`)
- **최종 판정:** **`SCOPED_RC`** (`PRODUCTION_RELEASE` **미승인** — `cold_official["passed"] == False`)
- **LLM 실행 정책:** 100% Gemini (`Model="inherit"`, 로컬 LLM/Bonsai 27B 0건)
- **상위 불변 원장:** `MOSAIC-V10-PROD-20261214` (`HOLD`, `371bd47`), `MOSAIC-V10R-PROMOTE-20261225` (`SCOPED_RC`, `1fd33a4`) 원형 보존

## 1. 6개 노드 달성 요약

| 노드 | 커밋 | 결과 | 핵심 산출물 |
|---|---|---|---|
| `M10P-N01` | `a9214ef` | `achieved` (`PASS_WITH_MINOR_NOTES`) | 무할당 `DOPRI5`/`TSIT5`/`BDF1–5` 밀집 출력, `RODAS5P` 후진 오차, Brent–Dekker 이벤트, `PolyAutoSession`, **`12/12` 엄격 교정** (`policy_sha256: 84a2764e…`) |
| `M10P-N02` | `e7efe58` | `achieved` (`APPROVED`) | `--fmad=false` 1-H2D/1-D2H/1-launch `RODAS5P` PCR(`n<=16384`) + 2D 헤일로 `DOPRI5`/`TSIT5`(`dim<=65536`), 4심볼 ABI(`reserved[8]`), 휠 자동 탐색, `smem` WAR 레이스 수정 |
| `M10P-N03` | `14d12d2` | `achieved` (`APPROVED`) | 문자열 없는 허용목록 AST(`86/86` 인젝션 차단) + `Dual64` 해석적 JVP, zero-`libtorch` 1심볼 `libmosaic_nvrtc_fast.so`, `O_NOFOLLOW` 원자적 SHA-256 디스크 PTX 캐시 |
| `M10P-N04` | `709a1eb` | `achieved` (`PASS_WITH_MINOR_NOTES`) | 폐루프 `ClosedLoopSolverCoupled` (`cuda/closed_loop_jfnk.cu`, 4심볼 ABI 유지), 80회 L3(`unavailable: {}`, `fa=0`), 동결 정책(`policy_sha256: 842dbd11…`), `HIGH-1` 투명 공시 |
| `M10P-N05` | `bef67eb` | `achieved` (`APPROVED`) | `mosaic_ode.solve_ivp`/`OdeResult`/`MosaicDenseOutput`, `os.environ` 변이 제거, GIL 해제(`53/10/164` 틱), `12/12` 표준 배터리(`257981b4…`), C9 `HIGH-1..3`/`MEDIUM-4..8` 해소 |
| `M10P-N06` | `cbee565` + 마감 | `scoped_rc` (`PASS_WITH_MINOR_NOTES`) | cold 180쌍 + warm 180쌍 엄격 매칭(**`180/180` + `180/180`**), 고차원 크로스오버, SciPy 분리표, 3-라이브러리 GPU 휠 `WHEEL_SMOKE=PASS`, `compute-sanitizer` 21/21 `0` 오류/해저드 |

## 2. 정식 자격 · Warm · 크로스오버 · SciPy 요약

- **Cold 180쌍 (`cold_pairs.jsonl`, `360` 고유 OS 프로세스, `policy_sha256: 842dbd11…`):**
  - 오류 매칭 진단: **`180/180` 엄격 `matching() <= 1.25`** (`gray_scott` 미매칭 **0건**, 최대 오차비 `1.077788`, 거짓 수락 **0건**, `gpu_pairs=0` — 동결 `WorkModelColdGate` CPU 기권).
  - 공식 `assess(cold_rows)`: **`passed = False`** (`host="shared_host"`, `/proc/loadavg` `18.95..40.24`; 가설적 `dedicated_host` 적용 시에도 `gpu_pairs=0`, `0.9764x [0.9359, 1.0176]`로 미달 -> 정직하게 **`SCOPED_RC`**).
- **Warm 디바이스 상주 180쌍 (`warm_pairs.jsonl`, 3개 PDE 패밀리 전부 GPU 실실행):**
  - **`180/180` 엄격 `matching() <= 1.25`**, **`180/180` `gpu=True`**, **`180/180` `h2d=1/d2h=1/launch=1`**, 폴백 `0`, 거짓 수락 `0`, Brusselator 최대 `bwd=2.066e-14`.
  - 전체 기하평균 **`1.0902x`** (`95% CI [1.0804, 1.1013]`): `allen_cahn` **`3.8411x`**, `gray_scott` **`1.3183x`**, `brusselator` 클리핑 `0.5282x`.
- **고차원 크로스오버 (분리 진단표, `shared_host`):**
  - `Brusselator 1D` 고정 스텝 PCR: `n=4096` 교차, `n=16384` **`4.300x / 4.014x`** · 비클리핑 궤적: `n=2048` 교차, `n=16384` **`5.827x`**.
  - `Gray-Scott 2D` 헤일로: `n=2048` 교차, `n=8192` **`5.025x / 4.921x`**.
  - `Allen-Cahn 2D` 헤일로: `n=1024` 교차, `n=16384` **`9.802x / 9.894x`**.
- **외부 SciPy (분리 진단표):** `30/30` 목표 `tau` 충족, Arm A 엄격 매칭 `3/30`(`bruss512 1e-4 Radau` **`5.91x`**, `bruss2048 1e-4 Radau` **`12.81x`**, `ac4096 1e-4 BDF` **`11.17x`**); 미매칭 정직 공시: `DOP853` `gray_scott:2048 1e-8` `0.7087x`.

## 3. 3-라이브러리 GPU 휠 & 새니타이저 및 투명 공시

- **클린 커밋 `cbee565` 3-라이브러리 GPU 휠 (`wheel_sha256: 65baf609…`):**
  - `libmosaic_cuda_fast.so`: 정확히 **4심볼**, `0 libtorch`, `0 libnvrtc`, `$ORIGIN/` RPATH.
  - `libmosaic_nvrtc_fast.so`: 정확히 **1심볼**, `0 libtorch`, `$ORIGIN/` RPATH.
  - `libmosaic_gpu.so`: `154`심볼, `libtorch`, `$ORIGIN/` RPATH.
  - 격리 `python -I` 스모크(`wheel_smoke.log`): `ENV_MUTATION_CHECK=ZERO`, `AUTO_DENSE_EVENTS_OK: RODAS5P`, **`NVRTC_GPU_OK: diff=0.000e+00`**, **`BAGETHMW_CLOSED_LOOP_OK: gpu=True fa=0`**, **`WHEEL_SMOKE=PASS`**.
- **새니타이저:** `ASan/UBSan` `10/10` + 하니스 스모크(`CTEST_RC=0`), `compute-sanitizer` **`21/21` `memcheck`/`racecheck`/`synccheck` 오류·해저드 `0건`**, v1.0p 4종 바이너리 `initcheck` `0` 오류.
- **투명 공시 사항:**
  - 기존 v1.0r `cuda/block_banded_pcr.cu`의 `PdeStepStats` `0x20` 오프셋 4바이트 패딩 `initcheck` 진단(`174`건, `status` 자체는 라인 775에서 대입됨; `memcheck`/`racecheck`/`synccheck`·수치 무해).
  - CUDA 13.5 `synccheck`의 조건부 그래프(`vector_graph_epoch`) 미계측 한계.
  - `M10P-N04` `HIGH-1`(기존 정상상태 `homotopy_continue` 0% 수락률).
  - `QUALIFICATION.json["git_commit_base"]`·`asan_ubsan.log`·`device_suite.log`는 `bef67eb`(커밋 전 트리) 기준이며 `SOURCE_COMMIT`·`wheel_smoke.log`는 클린 커밋 `cbee565` 기준.
