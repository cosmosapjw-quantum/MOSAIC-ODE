# P05 · 장치 수치성과 분할 피벗 검증 (R1–R10 / C1–C10)

## R1 · 검증 대상과 범위

`MOSAIC-RECOVERY-20270101`의 P05 노드(`research/production-recovery-20270101`, 기준 `d92a2ff1d04851471288b004114223f6016b6a49`, tree `185582e3dc3d7d48d4882ad45f6a5379d9ed7f6b`)에서 (1) `build-cuda-verify`를 순수 `sm_86` AOT cubin(`-DCMAKE_CUDA_ARCHITECTURES=86-real`, PTX fallback 0건)으로 재빌드하고, (2) 동일 `W`에서 3개 GPU 선형계 후보(`baseline_pcr`, `fcb714a3` `s06_block_cr`, 신형 다중 CTA 피벗 Schur `cuda/recovery_pivoted_schur.cuh`)를 교차 검증·계측하며, (3) 12/12 교정 장치 셀(`cal-0..cal-3` × `{1e-4, 1e-6, 1e-8}`)을 원식 오차 기준 E, `step_oracle`, `P02` 독립 재생기로 감사한다. D4 대칭 축약은 경계·초기값 불변성이 일반 Brusselator 경로에서 증명되지 않았으므로 비활성 유지했다. 확인 격자(`build-verify/references`)와 cold IVP 순가속 주장은 범위 밖이다.

## R2 · 선행 근거

- 선행 영수증: `P01` (`958bba45bc33b6c7e0e6c00aecb656fe60d1b20bc22e1057d60b4d8c8721ad7f`), `P02` (`58eaaa6c8751acecb4f989349ddbe2292824dc752fed3aa7eb76883d48bcbc81`).
- 기존 `build-cuda-verify/CMakeCache.txt`는 `CMAKE_CUDA_ARCHITECTURES=75`로 설정되어 `libmosaic_cuda_fast.so`(`de6e9349...`)에 `sm_86`/`sm_75` cubin과 `sm_75` PTX가 혼재했다. 재빌드 후 `cuobjdump`로 `sm_86` cubin 8개(및 테스트 실행기 1개), PTX 0건을 확인했다.
- `cuda/device_trajectory_kernels.cu`는 `db020119`와 바이트 동일(`db71590868cc20db12ef4c48af14c1df623ab7e12cabec1ceb0c0428dd9a037f`)하다.
- `cuda/s06_block_cr.cuh`는 `fcb714a3`에서 선택 추출(SHA-256 `f7a354c6673762099e02b6c567df999bcdb32d38da55c21cab68ea5de4821e44`)하여 동일 `W` 비교에만 사용했으며 `fcb714a3`를 통째로 병합하지 않았다.

## R3 · 구현·계약 정합성

- `cuda/recovery_pivoted_schur.cuh`는 `R5`–`R7` 및 `benchmarks/recovery_schur.py`와 동치인 `kl=2, ku=2` `(5, 2*nb)` 대역 행렬을 다중 CTA 협력 커널(`cudaLaunchCooperativeKernel`, `32 threads/CTA`)로 분할한다.
- 각 CTA가 내부 대역 `H_p`(`ldab=7`)의 부분 피벗 LU와 Higham/Cline–Moler–Stewart 조건수 프록시를 계산하고, 최대 4개 계면 열 `T_p = H_p^{-1} E_p`를 4개 레인으로 병렬 풀이한다. 인접 분리점의 직접 결합은 `K`에 보존하며, 단일 셀 간격(`m_p=2`)에서 경계 행 중복을 제거한다.
- `S = K - Σ F_p T_p`는 `kl=3, ku=3`(`ldab=10`) 부분 피벗 LU로 분해한다. 인자는 시도 내 8개 순차 RHS에서만 재사용하고 `h`·`J` 변경 시 재분해한다.
- 원식 무한대 노름 후진오차 `η_∞ = ||b - Wx||_∞ / (||W||_∞||x||_∞ + ||b||_∞) <= 1e-11`(극값 오버/언더플로우 시 `frexp`/`ldexp` 재스케일링, 정확한 영 문제만 `0/0 → 0`)을 장치에서 검사하며 이상 시 sticky 오류 코드로 fail-closed 반환해 CPU 전역 피벗 대역 LU 복귀를 강제한다(장치 성공 집계에서 제외).

## R4 · 경쟁 후보 분리

1. `baseline_pcr`: `device_trajectory_kernels.cu`와 동일한 `Mat2` PCR(단일 CTA 공유 메모리 `nb<=512`, 다중 CTA 협력 전역 메모리 `nb>512`). 비정렬 `nb` 지원, 부분 피벗 없음, `eta_inf`는 Stage-0 외 본 비교에서는 8 RHS 모두 병렬 검사(`verify_eta_parallel_kernel`).
2. `s06_block_cr`: `fcb714a3` 하이브리드 Block-CR / 32레인 Warp-PCR. `nb ∈ {128, 512}`에서만 `selected=true`; 비정렬(`31/32/33/127/129`)과 `nb >= 2048`에서는 선택 거부(`-1`).
3. `pivoted_schur`: 신형 다중 CTA 부분 피벗 LU + 4열 계면 Schur 보수. 임의 `nb` 및 부분 피벗·특이 내부 탐지 지원, 작업공간 2.1×–4.9× 절감.

## R5–R7 · 수학적 등가·반례·판별 결과

- `benchmarks/recovery_schur.py` 대비 SciPy `dgbtrf`/`dgbtrs` 교차 검증: `nb = 31, 32, 33, 127, 128, 129` 전수 `fallback=False`, `eta_inf <= 1e-11`, `Delta_inf <= 1e-11`.
- R6 특이 내부 반례(`nb=4`, `cuts=[0,3]`, `det W = -74`):
  - `t = 0`: `pivoted_schur` → `gpu_success=false`, `status=1 (kFallbackSingularPivot)`.
  - `t = +2^-40`: `pivoted_schur` → `gpu_success=false`, `status=2 (kFallbackIllConditioned)`.
  - `t = -2^-40`: `pivoted_schur` → `gpu_success=false`, `status=2 (kFallbackIllConditioned)`.
  - CPU 전역 피벗 대역 LU는 세 경우 모두 `eta_inf <= 3.75e-17`로 복구 성공.
- 고의 손상·오래된 인자 주입(`undetected_errors=0`): 해 변조(`x[17]+=1e-6`), 우변 변조(`b[41]+=1e-6`), NaN 우변 주입, `h` 변경 및 `J` 변경 후 미재분해 재사용 모두 탐지·거부, 재분해 후 `eta_inf <= 1e-11` 회복.

## R8 · 채택과 기각

RTX 3070 Ti(`sm_86`, FP64:FP32 = 1:64, SM당 FP64 ALU 2개)에서 3개 후보에 동일한 병렬 `eta_inf` 검사를 부과한 결과, 신형 `pivoted_schur`는 정확도·부분 피벗·작업공간 절감(`1.47×–4.88×`, `nb>=127`에서 `2.09×–4.88×`, `nb=4096`에서 `914 KB` vs `4.46 MB`)은 달성했으나 커널 지연시간에서 `baseline_pcr` 대비 `5.09×–11.96×` 느렸다(`nb=128`: `1330.98` vs `193.70 μs` [`6.87×`], `nb=512`: `2642.98` vs `499.23 μs` [`5.29×`], `nb=4096`: `6292.97` vs `526.08 μs` [`11.96×`]). 원인은 소비자 Ampere에서 스레드당 순차 대역 LU·`rcond`·`S` 분해·전후진 대입이 FP64 지연시간 병목에 걸리기 때문이다. `s06_block_cr`는 `nb=128, 512`에서만 `-6.84%`, `-4.40%` 소폭 개선을 보이며 비정렬/`nb>=2048`을 지원하지 않는다. 따라서 DAG P05 규정("신형 분할 미달 시 검증한 기존 경로만 유지한다")에 따라 **P06/P08의 주 GPU 선형계 경로로 검증된 `baseline_pcr`를 유지**한다.

## R9 · 구현 계약 및 수치 기준

- 원식 `η_∞ <= 1e-11`, CPU 전역 피벗 LU 대비 `Δ_∞ <= 1e-11`, 미검출 오류 `0`.
- 실패 복구는 `gpu_success=false`로 분리하며 GPU 성공 수에 포함하지 않는다.
- 12개 교정 셀과 2048/4096 진단 선형계 타이밍을 엄격히 분리한다.

## R10 · 동결 산출물

`cuda/recovery_pivoted_schur.cuh`, `cuda/s06_block_cr.cuh`, `tests/cuda/test_recovery_pivoted_schur.cu`, `benchmarks/run_recovery_device.py`, `CMakeLists.txt`(선택적 `weaveode_recovery_pivoted_schur` 타깃만 추가). CPU 빌드(`build-verify`) 및 `integrated_driver.cpp`·`cohort_cowork_v10p.cpp`는 변경하지 않았다.

## C1–C10 · 검증 요약

- **C1 (재현 환경)**: Linux x86_64, RTX 3070 Ti (`sm_86`, 620.73.04, CUDA 13.5, 7768 MiB free), `build-cuda-verify` 순수 `sm_86` AOT 재빌드(`libmosaic_cuda_fast.so`: `fdb82571...`, `mosaic_cohort_cowork_v10p`: `f67d788c...`, P01 빌드와 비트 동일).
- **C2 (최소 실패 사례)**: 초판 3후보 벤치마크에서 `baseline_pcr`/`s06_block_cr`에 단일 스레드 `verify_eta_only_kernel<<<1,1>>>`가 붙어 불공정 비교가 발생한 것을 발견하여 병렬 `verify_eta_parallel_kernel`로 즉시 교정했다. 또한 `cal-2`/`cal-3`(ERK2D)의 `write_minimal_step`이 dense 계수(`k0..k6`)를 생략해 P02가 `missing_dense_coefficients`를 정직하게 보고함을 확인했다(P06 확인 사항). `racecheck weaveode_device_trajectory_kernels --sanitizer`는 300s 제한시간을 초과했다.
- **C3 (계약 확인)**: `baseline_pcr`·`pivoted_schur`·`s06_block_cr` 모두 지원 형상에서 `eta_inf <= 4.00e-16`, `Delta_inf <= 3.05e-16`.
- **C4 (구현)**: 위 소유 파일 5건만 추가·최소 수정. `git diff --check` 통과.
- **C5 (회귀)**: `ctest --test-dir build-cuda-verify --output-on-failure` **25/25 통과 (23.24s)**.
- **C6 (과학·장치 대조)**: `cal-0..cal-3 × {1e-4, 1e-6, 1e-8}` **12/12 장치 Criterion E 통과**, 총 **1,457** GPU 스텝 `step_oracle`+`P02` 재생 **오수락 0**, 강성 6셀(`cal-0`, `cal-1`) `P02` 101/101 출력 전수 재구성(`606` 출력). `max_bwd_device <= 8.34e-15`, `max_bwd_oracle <= 2.57e-16`.
- **C7 (비용·작업공간)**: 3후보 전체 CTA·스레드·공유 메모리·동기화·작업공간·H2D/D2H 바이트·커널 지연시간을 `DEVICE.json` 및 HDD `schur_3cand.json`에 분리 기록.
- **C8 (sanitizer & 복구)**: `compute-sanitizer` **11/11 통과 (0 errors, 0 hazards)** — `weaveode_recovery_pivoted_schur` 4/4(8s), `weaveode_full_dim_pde_kernels` 4/4(113s), `weaveode_device_trajectory_kernels --sanitizer` `memcheck`/`initcheck`/`synccheck` 3/3(17s). `racecheck_device_trajectory_kernels`는 300s 초과로 본 순수 `sm_86` 재빌드에서 미재실행(원본 `.cu`는 S05 통과본과 바이트 동일).
- **C9 (독립 심사)**: `NODE_CLOSEOUT.json` 미작성 — 상위 오케스트레이터의 독립 코드·증거 심사 대기.
- **C10 (판정)**: `status = "achieved"`(장치 수치성·기준 경로 검증 완료; 신형 `pivoted_schur`는 성능 미달로 P06/P08 기본 경로에 채택하지 않고 `baseline_pcr` 유지, `release_authority = false`).
