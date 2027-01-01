# P05 독립 검토 기록 (`mosaic-independent-review`)

- **판정**: **`PASS_WITH_NOTES`** (**BLOCKER 0 / MAJOR 0 / MINOR 4 [MINOR-1 반영 완료] / INFO**)
- **검토 대상**: `MOSAIC-RECOVERY-20270101` P05 (`DEVICE.json`, `THEORY_R1_R10_KO.md`, `cuda/recovery_pivoted_schur.cuh`, `cuda/s06_block_cr.cuh`, `tests/cuda/test_recovery_pivoted_schur.cu`, `benchmarks/run_recovery_device.py`, `CMakeLists.txt`)
- **기준 커밋/트리**: `d92a2ff1d04851471288b004114223f6016b6a49` / `185582e3dc3d7d48d4882ad45f6a5379d9ed7f6b` (읽기 전용 검토)

## 핵심 검증 결과

- **형상·바이너리·해시 결속**: `CMakeLists.txt` 변경은 `if(WEAVEODE_ENABLE_CUDA)` 하단 13줄 추가뿐이며, `cuda/device_trajectory_kernels.cu`는 `db020119`와 바이트 동일(`db715908...`), `cuda/s06_block_cr.cuh`는 `fcb714a3`과 바이트 동일(`f7a354c6...`). `cuobjdump`로 `libmosaic_cuda_fast.so` 순수 `sm_86` cubin 8개(PTX 0, `sm_75` 0), `weaveode_recovery_pivoted_schur` `sm_86` cubin 1개(PTX 0) 확인. 선행 영수증(`P01`, `P02`), 소유 파일 6건, 빌드 산출물 5건(`mosaic_cohort_cowork_v10p` `build-verify` 동일), HDD 로그·요약·sanitizer 11건·원장 12건·참조 8건 SHA-256 전수 일치.
- **수치·CUDA 안전성**: `DEVICE.json`/`schur_3cand.json`/`p05_runner_summary.json` 엄격 JSON 검증(중복 키·NaN/Inf 0) 통과. `cuda/recovery_pivoted_schur.cuh`는 `R5`–`R7` 분할 피벗 대역 LU + 4열 계면 Schur 보수 + `frexp`/`ldexp` 기반 `η∞ ≤ 10⁻¹¹` fail-closed 게이트와 동기화·공유메모리 정렬(17,408 B)을 정확히 구현하며 D4 대칭 축약 비활성화 확인. 독립 재실행 `./build-cuda-verify/weaveode_recovery_pivoted_schur --sanitizer` 통과(`rows=35 undetected_errors=0 r6_caught=1 corrupt=111 hj=1111`).
- **교정 12셀·범위 분리**: 12/12 장치 Criterion E 재계산 일치(`1,457` 스텝, 오수락 `0`, 강성 6셀 `P02` 606/606 출력 재구성). `ERK2D`(`cal-2`, `cal-3`) 6셀의 `missing_dense_coefficients`, `racecheck weaveode_device_trajectory_kernels` 300s 시간 초과(미재통과), `nb=2048/4096` 진단 분리(`is_diagnostic=true`), cold IVP 가속 미주장 모두 정직하게 공개됨. `baseline_pcr` 유지 결론 타당.

## 경미 지적 사항 및 조치 내역 (MINOR 4건)

1. **MINOR-1 — 문서·요약 수치 미세 불일치 (반영 완료):** `THEORY_R1_R10_KO.md` `R1` 기준 커밋(`3fa528d1...` → `d92a2ff1...`)과 `R8`/`DEVICE.json` `rationale`의 일부 수치(`1330.98 vs 193.70` [`6.87×`], `2642.98 vs 499.23` [`5.29×`], `6292.97 vs 526.08` [`11.96×`], `5.09×–11.96×`, `1.47×–4.88×`, `-6.84%/-4.40%`)를 `schur_3cand.json` 실측값과 정확히 일치시켰다.
2. **MINOR-2 — `post_rebuild_sha256.txt` 스냅샷 시점 (기록 보존):** HDD의 `post_rebuild_sha256.txt`(`18:35:50`)에는 재빌드 전 테스트 실행기 해시(`5c656cde...`)가 기록됨. `ctest`, `schur_3cand.json`, `p05_runner_summary.json`, sanitizer 4건은 모두 최종 바이너리(`b00da243...`, `18:42:44`) 빌드 이후 실행됨. `p05_runner_summary.json` 내 `compute_sanitizer` 배열은 비어 있으며 별도 `sanitizer/` 로그 11건이 HDD에 보존됨.
3. **MINOR-3 — `band_lu_rcond_inf` 전치 순열 순서 (비차단):** `cuda/recovery_pivoted_schur.cuh:316-347`에서 `Lᵀ`와 `Pᵀ`가 분리 적용되어 피벗 발생 시 `A⁻ᵀ`와 차이가 발생(`4×4` 반례 `2.84` vs 교차 적용 `4.44e-16`). Step 4가 단위 노름 `r`에 정확한 `band_lu_solve`를 적용하고 원식 `η∞ ≤ 10⁻¹¹`을 항상 검사하므로 안전성 결함은 아니며, `pivoted_schur`는 기본 경로가 아닌 참조/폴백 설계로 유지함(향후 재활성화 시 교차 적용 권고).
4. **MINOR-4 — 시험·메트릭 세부 사항 (비차단):** `test_recovery_pivoted_schur.cu`의 `x`/`b` 변조 시험은 융합 커널 대신 `verify_eta_only_kernel`을 호출하며, `baseline_pcr`/`s06_block_cr` 행의 `max_eta_device`는 8번째 RHS 값을 기록함(`status_io`는 8 RHS 누적 sticky, `max_eta_host`는 `long double`로 8 RHS 최댓값 검산). `alloc_workspace` 중도 실패 시 호출자 `free_workspace` 필요.
