# P06 · 공개 경로의 선택·이력·초기화 비용 — R1–R10 및 C1–C10

**계획:** `MOSAIC-RECOVERY-20270101` · **노드:** `P06` (`runtime`) · **판정 범위:** `HOLD` (경로·비용 산정·이력 인계·롤백 정확성만 판정하며, 속도 우월성은 P08/P10에서 판정, 출시/캠페인 승인 권한 없음).

## R1 · 질문과 검증 대상

P03(CPU·API 수치 인증)과 P05(GPU `sm_86` 수치성 검증, `baseline_pcr` 채택) 영수증을 전제로, 공개 제품 진입점(`cpp/cowork/integrated_driver.cpp`, `src/mosaic_ode/api.py`)과 측정기(`benchmarks/cohort_cowork_v10p.cpp`)에서:
1. `mosaic_query_capabilities_v2` 권한 덮어쓰기와 하드코딩된 비용 구간(`TimeRange{5e6,2e7}`, `TimeRange{2e6,8e6}`)을 제거하고,
2. R9 인과 비용 게이트($5(P_B + U) \le 4(P_A + R)$ 및 중첩 임계경로 상한) 미충족·미지·비유한·무권한 입력을 **`dlopen` 이전**에 기권시키며,
3. `mosaic_fast_cuda_traj_api_v1`의 ABI 크기를 고정(`sizeof == 2*4 + 15*8 == 128B`)한 채 `reserved[4]` 중 2슬롯으로 PI 제어기 이력 인계(`set_handoff_state_host`)와 경량 스텝 지문(`get_step_fingerprint_host`, `MOSAIC-STEP-FP-V1`)을 연결하고,
4. suffix 오류 시 중복 수락 0으로 CPU 체크포인트로 정확히 복귀하며,
5. 순수 `sm_86`, 차원 맞춤 단일 슬랩 지연 할당, 불필요한 초기 `cudaStreamSynchronize` 제거, `V` 기권 vs 직접 `A`, 지문 비용을 단독 절제한다.

## R2 · 기존 근거와 선행 영수증

- `P03`: `6c6b68e1be0a2918f62d30abaef0a3e692139d45680264e9fd005d2084437c74` (`achieved`)
- `P05`: `bc31ab2c068e47ac53db0a1aaa8b14c4a476622e7ae978b34187c14446e8a8af` (`achieved`, 순수 `sm_86` `baseline_pcr` 유지, `pivoted_schur` 및 `s06_block_cr` 미병합)
- 기준 `cal0` 지문(`tools/replay_recovery_evidence.py`):
  - `cpu-abstain-shadow.jsonl` (136 steps): `ba7dce1704cf13f169986947145da47d7fd85db0d2d69a96ff580ffd2dcf915f`
  - `serial-gpu-shadow.jsonl` (136 steps): `361262057556b86f76ad24de5a6a47f23222be9bf3b5aa11dd8a75f0b30a5fa7`
- 기존 P01 혼합/PTX `.so` SHA-256 `de6e9349431dd55e59c51ecbb8db54bfe6e272faad8ed95e0960b63698bade71`은 P05 제자리 재빌드로 덮어쓰여 디스크에 남아 있지 않으므로 허위 비교 시간을 생성하지 않고 기록만 보존한다.

## R3 · 구현과 규약의 불일치 진단

1. `cpp/cowork/integrated_driver.cpp:1688-1689`에서 `mosaic_query_capabilities_v2` 반환값을 무시하고 `caps.gpu_cowork_eligible = 1u; caps.shadow_probe_eligible = 1u;`를 무조건 덮어쓰고 있었다.
2. 같은 파일 `:1694-1698`에서 `TimeRange{5.0e6, 2.0e7}`, `TimeRange{2.0e6, 8.0e6}`을 하드코딩하여 미지 비용 상태에서도 GPU 로딩이 가능했다.
3. `cuda/device_trajectory_kernels.cu:3524-3545`에서 기존 `cudaMemcpy`(스트림 0, pageable) 호출을 `cudaMemcpyAsync(..., st_->stream)` + `cudaStreamSynchronize(st_->stream)`로 교체하여 스택 지역 `htab` 수명 안전성과 `cudaStreamNonBlocking` 스트림 순서 보장을 모두 확립했다 (사후 독립 심사 지적 `[MAJOR — pre-existing]` 수정).
4. 시간 측정 실행에서 CPU/GPU 모두 `MOSAIC-STEP-FP-V1` 스텝 지문을 방출하지 않아 P02 `require_timed_fingerprint=True` 결속이 불가능했고, `overlap-cowork` 및 `causal-gate` 인계에서 `h_acc`, `err_acc`, `has_acc_history`, `prev_rejected`/`rejected_streak`, `rolling_fp_state`가 전달되지 않았다.

## R4 · 경쟁 가설 및 설계 분리

- **가설 H1 (이력 단절 vs 연속 제어):** `t_handoff`에서 `h_acc`/`err_acc`/`prev_rejected`를 초기화하면 `PredictiveCapped` PI 스텝 제어가 달라져 수용 스텝 수와 궤적이 미세하게 변한다 (`cal-0:1e-06`에서 연속 132 suffix 스텝 = 총 136 vs 콜드 리셋 134 suffix 스텝, max diff `1.457e-8`).
- **가설 H2 (디바이스 vs 호스트 SHA-256):** 디바이스 thread-0 단일 스레드 SHA-256은 비병합 전역 읽기와 높은 커널 레지스터 압력을 유발한다. `MOSAIC_TRAJ_FLAG_FINGERPRINT_STEPS` 설정 시 `d_audit_y0`를 생략하고 `(meta, y1)`만 D2H로 복사한 뒤(전송 바이트와 `d2h_count`를 정직하게 계상) 공유 헤더 `include/mosaic_ode/step_fingerprint.hpp`로 호스트에서 체인을 계산하면 `P05` 핫 커널 수치·레지스터를 보존하고 `cal-0` 지문과 비트 일치한다.
- **가설 H3 (D4 대칭 및 신형 분할):** P05 결론에 따라 `pivoted_schur`/`s06_block_cr`/D4는 본 경로에 병합하지 않는다.

## R5 · R9 정수-나노초 판정식 유도

IEEE-754 `double`은 $2^{53}$까지 모든 정수를 정확히 표현하므로 상한을 $2^{52}\text{ ns}$(~52일)로 제한하고, 하한 $(P_A, R)$에는 `floor`, 상한 $(P_B, U, T_{\text{crit}}^{\text{hi}})$에는 `ceil`을 취해 `unsigned __int128`로 비교한다:
- 직렬 전환: $R>0,\; U>0$ 및 $5(\lceil P_B\rceil + \lceil U\rceil) \le 4(\lfloor P_A\rfloor + \lfloor R\rfloor)$.
- 중첩 전환: $R>0,\; T_{\text{crit}}^{\text{hi}}>0$ 및 $5\lceil T_{\text{crit}}^{\text{hi}}\rceil \le 4(\lfloor P_A\rfloor + \lfloor R\rfloor)$.
- `P_A, R, P_B, U` 중 하나라도 누락·비유한·음수·비양수($R, U$)이거나 권한 거부(`gpu_cowork_eligible==0`, `allow_gpu_cowork==false`, `MOSAIC_DERIV_FORBIDDEN`)이면 `dlopen` 이전에 기권한다.

## R6 · 독립 반례

- `THEORY_KO.md` R9 반례: $P_A=P_B=20\text{ ms}$, $R=100\text{ ms}$, $U=80\text{ ms}$. 잔여비만 보면 $80 \le 0.8 \times 100$이지만 전체는 $5(20+80)=500 > 4(20+100)=480$이므로 기권(`CpuAbstainCausalGate`, `companion_mapped=false`)을 확인했다.
- 예산 `±1 ns`: `R=100e9, U=80e9`는 통과(`R9SerialFastCuda`), `U=80e9+1`은 기권(`CpuAbstainCausalGate`). 중첩도 `96e6` 통과 vs `96e6+1` 기권.
- `stale t_start`: `set_handoff_state_host`에 `t_ho + 0.12345` 주입 시 `MOSAIC_INVALID_ARGUMENT (1)`로 즉시 거절.

## R7 · 판별 계산 및 절제 실측 (HDD raw 보존)

- `cal-0:1e-06` (`n=256`, 136스텝) 및 `cal-1:1e-06` (`n=1024`, 136스텝), 각 팔 3회 새 프로세스 + 빈 `CUDA_CACHE_PATH` (독립 심사 패치 재빌드 후 재측정):
  - `tight` 단일 슬랩 vs `oversized (16384,16384)`: `post_review` `create_ns` 중앙값 `94.81 ms` vs `100.92 ms`(`n=256`), `94.67 ms` vs `106.34 ms`(`n=1024`); `teardown_ns` `0.48 ms` vs `2.61 ms`(`n=256`), `0.56 ms` vs `2.79 ms`(`n=1024`).
  - 스트림-0 `cudaMemcpy` → `cudaMemcpyAsync(..., st_->stream)` + `cudaStreamSynchronize(st_->stream)` 패치 전후 `create_ns`: `tight_256` `94.10→94.81 ms` (`+0.71 ms`, 초기 `pre_edit` `163.20 ms` 대비), `oversized_256` `101.53→100.92 ms` (`-0.61 ms`), `tight_1024` `95.65→94.67 ms` (`-0.98 ms`), `oversized_1024` `101.79→106.34 ms` (`+4.55 ms`). `solve_ns`는 불변(`21.16 ms`/`82.21 ms`). 단, **공유 호스트 순차 전후 측정(비교차)**이므로 GPU 클럭/드라이버 상태 변동 혼재 가능성을 명시하며 속도 승격 근거로 사용하지 않는다.
  - `V` 기권 vs 직접 `A` (`cal-0:1e-06`, 3회 중앙값): `fp=0` `6.06 ms` vs `5.95 ms`; `fp=1` `6.89 ms` vs `7.17 ms` (CPU 지문 오버헤드 약 `0.82–0.83 ms`, `cal-1:1e-06` 약 `3.01–3.09 ms`).
  - GPU `serial-gpu` 지문(`d2h_count: 1→3`): `cal-0:1e-06` `gpu_suffix_ns` `21.17→22.21 ms` (+`1.04 ms`, D2H `209 KB→494 KB`); `cal-1:1e-06` `82.25→85.85 ms` (+`3.60 ms`, D2H `836 KB→1.96 MB`).

## R8 · 채택 및 기각

- **채택:** 권한 덮어쓰기·하드코딩 제거, R9 `u128` 게이트, 부분 `cost_bounds` fail-closed(`src/mosaic_ode/api.py`에서 `gpu_paid_prefix_ns` 등 필수 키 명시 요구), `MOSAIC-STEP-FP-V1` 공유 헤더 및 2슬롯 ABI 확장(`set_handoff_state_host`, `get_step_fingerprint_host`), `HAS_ACC_HISTORY` 설정 시 `h_acc > 0` 강제, `run_erk2d` H2D 이전 `t_start` 검증 이동, handoff/지문 훅 누락 시 fail-closed, `d_rodas_tab` 비차단 스트림 순서 보장(`cudaMemcpyAsync` + `cudaStreamSynchronize`), `cohort_cowork_v10p` 자연 선택 제외 플래그(`natural_selection_eligible`) 및 미사용 `fp_t0` 제거.
- **유지(문서화):** `ERK2D` (`cal-2`, `cal-3`) `write_minimal_step`의 dense stage 계수 생략(`missing_dense_coefficients`)은 P05 `sm_86` 커널 메모리/비트 동일성 보존을 위해 그대로 두고 미해결 스키마 항목으로 공개한다.
- **기각/비주장:** 순수 `sm_86` vs 미보존 P01 혼합/PTX의 가상 비교, 속도 우월성 주장(P08/P10 소관).

## R9 · 구현 계약 확인

- `sizeof(mosaic_fast_cuda_traj_api_v1) == 128`, `reserved[2]` 영포인터 유지.
- `sizeof(mosaic_traj_handoff_state) == 96` (88바이트 기본 헤더 하위호환).
- `handoff_active == 0` 시 P03 CPU 8개 셀 및 P05 `serial-gpu` 2개 셀 **100% 비트 동일**.
- 모든 시간 측정 실행에서 `--emit-step-fp 1` 기본 활성화(P07/P08에서 A·B가 동일하게 비용 지불).

## R10 · 검증 동결

재빌드 대상(`build-verify`, `build-cuda-verify` `86-real`, `src/weaveode/_native*.so`), `ctest`, `compute-sanitizer`, `benchmarks/run_recovery_routing.py`, `tests/test_recovery_routing.py`, 전체 `pytest`로 계약을 동결한다.

---

## C1–C10 · 구현 및 검증 결과

- **C1 (재현 기준):** 브랜치 `research/production-recovery-20270101`, 기준 `23ed14301169c000388fc25cca1767c5553b8c7c` / tree `955c3812b49008177502a09ea2e4d581a1bdaa01`.
- **C2 (최소 실패 확인):** (1) `cohort_cowork_v10p` fallback 분기 지문 누락 검출 → 수정 완료. (2) `test_shared_probe.py`가 `tel, audit_ptr, is_cal_case)` 호출 시그니처를 검사 → `ArmTelemetry::emit_step_fp`로 이동해 원형 보존. (3) P03 패리티 `cal-1:1e-08`에서 `repr(1e-11)`의 1 ULP 차이 검출 → `f"{val:.0e}"` 전달로 비트 동일 확인.
- **C3 (계약 확인):** `static_assert` ABI 크기 고정, R9 `±1 ns`·반례·미지/NaN/무권한 모두 `companion_mapped=false`.
- **C4 (구현 파일):** `include/mosaic_ode/{step_fingerprint.hpp,trajectory_cuda_kernels.hpp,companion_loader.hpp,poly_backbone.hpp,integrated_driver.hpp}`, `cpp/{cowork/companion_loader.cpp,cowork/integrated_driver.cpp,integrators/rodas5p_causal.cpp,integrators/dopri5_session.cpp,python_module.cpp}`, `cuda/{device_trajectory_kernels.cu,fast_companion_api.cu}`, `src/mosaic_ode/api.py`, `benchmarks/{cohort_cowork_v10p.cpp,run_recovery_routing.py}`, `tests/{cuda/test_device_trajectory_kernels.cpp,cuda/test_closed_loop_jfnk.cpp,test_recovery_routing.py}`.
- **C5 (회귀):** 독립 심사 5건 패치 재빌드 후 `ctest build-verify` 10/10 (`0.06s`), `ctest build-cuda-verify` 25/25 (`21.47s`), `compute-sanitizer` `memcheck`/`initcheck`/`synccheck` 0 errors (`racecheck` 사전 실행 120s timeout 기록), `tests/test_recovery_routing.py` + `test_shared_probe.py` + `test_recovery_prefix.py` 13 passed / 13 subtests passed (`26.12s`), 전체 `pytest`는 심사 패치 전 396 passed / 121 subtests passed(패치 후 전체 `pytest`는 `ROUTING.json`에 구분 기록).
- **C6 (과학·수치 대조):** P02 `verify_ledger_and_outputs(..., require_timed_fingerprint=True, require_binary_bytes=True)` 6개 경로 전수 PASS; `cal-0` CPU/GPU 지문 기준 SHA-256 완전 일치; P03 CPU 8/8 및 P05 `serial-gpu` 2/2 비트 동일.
- **C7 (비용 분해):** 상기 R7 참조 (순수 `sm_86`, arena, sync, `V` vs `A`, 지문 오버헤드 모두 HDD raw 보존).
- **C8 (복구 확인):** 누락·손상 `.so`, suffix 오류 주입(`gpu_error_fallbacks=1`, 중복 수락 0, `cal-0` CPU 지문 일치), CPU 선완료, stale cache/stale `t_start` 모두 안전 복구.
- **C9 (독립 심사 준비):** `NODE_CLOSEOUT.json` 미작성, 부모/독립 검토자의 diff 및 원자료 재생 대기.
- **C10 (판정):** P06 요구사항 달성 (`achieved`, 단 **HOLD** — 속도 판정은 P08/P10, 출시 승인 없음).
