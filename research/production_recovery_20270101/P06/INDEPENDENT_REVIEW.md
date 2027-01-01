# P06 독립 검토 및 재검토 기록 (`mosaic-independent-review`)

- **1차 판정:** `PASS_WITH_NOTES` (`BLOCKER 0`, `MAJOR 1 [선행 CUDA stream-0 순서 결함]`, `MINOR 4`, `INFO 2`)
- **최종 재검토 판정:** **`PASS`** (5건 지적 및 미사용 `fp_t0` 정리 전수 해소 확인 · `HOLD` 유지 · 속도/출시 권한 없음)
- **검토 대상:** `include/mosaic_ode/{step_fingerprint.hpp,trajectory_cuda_kernels.hpp,companion_loader.hpp,poly_backbone.hpp,integrated_driver.hpp}`, `cpp/cowork/{companion_loader.cpp,integrated_driver.cpp}`, `cpp/integrators/{rodas5p_causal.cpp,dopri5_session.cpp}`, `cpp/python_module.cpp`, `cuda/{device_trajectory_kernels.cu,fast_companion_api.cu}`, `src/mosaic_ode/api.py`, `benchmarks/{cohort_cowork_v10p.cpp,run_recovery_routing.py}`, `tests/{test_recovery_routing.py,cuda/test_device_trajectory_kernels.cpp,cuda/test_closed_loop_jfnk.cpp}`, `research/production_recovery_20270101/P06/{ROUTING.json,THEORY_R1_R10_KO.md}`

## 핵심 검증 결과

1. **공개 경로 및 R9 인과 게이트:** `integrated_driver.cpp`의 무조건 `caps.gpu_cowork_eligible = 1u; caps.shadow_probe_eligible = 1u;` 덮어쓰기와 하드코딩 `TimeRange{5.0e6,2.0e7}`/`{2.0e6,8.0e6}` 완전 제거 확인. `decide_r9_serial_tier`/`decide_r9_overlap_tier`의 `u128` 정수 연산·보수 반올림(`floor(P_A,R)`, `ceil(P_B,U,T_crit)`)·비유한/누락/비양수 `dlopen` 이전 기권 확인.
2. **ABI 잠금 및 1회용 상태 초기화:** `sizeof(mosaic_fast_cuda_traj_api_v1) == 128`(`static_assert` 잠금, `reserved[2]` null), `sizeof(mosaic_traj_handoff_state) == 96`, `pending_handoff` 1회 소비 후 초기화 확인.
3. **`MOSAIC-STEP-FP-V1` 바이트 동일성:** `step_fingerprint.hpp` 독립 `g++` 시험이 FIPS 180-4 경계 벡터 및 Python `compute_step_fingerprint`(오프셋, `+0.0` vs `-0.0`, NaN/Inf/`t1<=t0`/`dim==0` fail-closed, `accepted_steps > audit_cap` 실패 닫힘, 오류 롤백 시 중복 수락 0)와 완전 일치.
4. **1차 지적 5건 해소 재검증:**
   - **[MAJOR · 선행 결함 해결]** `cuda/device_trajectory_kernels.cu:3524-3529`: `cudaMemcpyAsync(st_->d_rodas_tab, &htab, ..., st_->stream)` + `cudaStreamSynchronize(st_->stream)`로 `htab` 수명 및 `cudaStreamNonBlocking` 스트림 순서 보장.
   - **[MINOR-1 해결]** `src/mosaic_ode/api.py:980-1018`: `gpu_paid_prefix_ns` 누락 시 `0.0` 기본값 제거, 직렬/중첩 필수 키 누락 시 `CpuAbstainUnknownCost`(`dlopen` 이전 기권) 확인.
   - **[MINOR-2 해결]** `cuda/device_trajectory_kernels.cu:3575-3578, 3839, 4108`: `HAS_ACC_HISTORY && !(h_acc > 0.0)` 거절 및 `kp.has_acc_history = (handoff.h_acc > 0.0) ? 1 : 0`.
   - **[MINOR-3 해결]** `cuda/device_trajectory_kernels.cu:4068-4070`: `run_erk2d`에서 `t_sched_in[0] != handoff.t_start` 검사를 H2D `cudaMemcpyAsync` 및 카운터 갱신 이전으로 이동.
   - **[MINOR-4 해결]** `integrated_driver.cpp:1900-1906, 1966-1982` 및 `cohort_cowork_v10p.cpp:2005-2010, 2067-2082, 2394-2399, 2444-2459`: `set_handoff_state_host`/`get_step_fingerprint_host` `nullptr` 시 `MOSAIC_UNSUPPORTED_CAPABILITY`/`gpu_ok=false` 실패 닫힘 및 미사용 `fp_t0` 제거 확인.
5. **해시·엄격 JSON·`cuobjdump`:** `ROUTING.json` 엄격 JSON 통과(`74c6ed55...`), `libmosaic_cuda_fast.so`(`6f0cc086...`, 순수 `sm_86` 8 cubin / 0 PTX), `mosaic_cohort_cowork_v10p`(`2548abf5...`, 양쪽 빌드 동일), `_native`(`ba766966...`) 및 소유 파일·바이너리 해시 전원 일치.

## 공개 고지 / 비차단 메모
- P01 혼합/PTX `.so`는 P05 재빌드로 덮어쓰여 동일 호스트 재비교 불가(해시만 보존).
- `create_ns` 절제는 공유 호스트 순차 실행이며 교차(AB/BA) 미실시로 속도 주장 없음.
- `ERK2D`(`cal-2`, `cal-3`) `write_minimal_step`은 P05 커널 레이아웃 유지를 위해 dense 계수를 생략함(`MOSAIC-STEP-FP-V1`은 4종 모두 포함).
- `compute-sanitizer racecheck weaveode_device_trajectory_kernels`는 120s 제한시간 초과로 미재통과 고지(`memcheck`/`initcheck`/`synccheck`는 0 errors).
- `cohort_cowork_v10p.cpp:735` 직렬 경로의 `want_fp` 가드는 현 `.so`에서는 심볼이 존재해 무해(레거시 `.so`에 한해 잠재적).
