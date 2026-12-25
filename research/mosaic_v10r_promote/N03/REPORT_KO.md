# M10R-N03 실행 보고서 — 전차원(`512–16384`) Custom CUDA 강성 PDE 커널 및 윈도우 전처리기

**계획:** `MOSAIC-V10R-PROMOTE-20261225` · **노드:** `M10R-N03` · **판정:** `completed / qualified_limited`
**정책:** Gemini 단독 수행(Bonsai 27B 및 로컬 LLM 미사용). 동결 `MOSAIC-V10-PROD-20261214` (`371bd47`, `HOLD`) 및 `N01`/`N02` 기록은 일체 수정하지 않았다.

## 핵심 구현 및 실측 결과

1. **`2x2` 블록-삼중대각 PCR + 8-스테이지 인과 `RODAS5P` 커널 (`cuda/block_banded_pcr.cu`, `--fmad=false`):**
   - `frozen_rodas5p_tableau()`를 `weaveode_core`에서 직접 참조해 계수 드리프트를 원천 차단하고, 1회 PCR 분해로 8개 인과 `RODAS5P` 스테이지를 전량 장치 내 풀이한다.
   - `n <= 512`는 공유 메모리 단일 커널, `n > 512` (`514, 2048, 4096, 16384`)는 글로벌 핑퐁 PCR로 처리하며 특이/불량 조건수 감지 시 원자적 `fallback_flag`로 CPU `Rodas5pWorkspace` 대역 LU에 안전 폴백한다.
   - 2-패스 `dnrm2` 방식 max-스케일 double-double WRMS 리덕션으로 극단적 스케일(`1e160`, `1e-160`)에서도 **`hi_ulp=0`, `lo_ulp=0`, `zero_scale_inf=1`**.
   - **패리티 실측 (`parity.log`):**
     - Brusselator RHS 및 동일 입력 WRMS 커널: **`0–1 ULP`** (`<= 4 ULP`).
     - 전구간 `RODAS5P` PCR vs CPU 대역 LU: `n=16384` `gpu_bwd=1.640e-14`, `cpu_bwd=1.336e-16`, `max_diff=3.997e-15`, `wrms_rel=4.827e-10` (단일 단계 `C[7,j]/h ~ 1e5` 반올림 증폭으로 end-to-end는 `bwd <= 1e-13`, `max_diff <= 1e-11`, `wrms_rel <= 1e-6` 기준 적용).
   - **참고용 warm 단일 스텝 진단치(`diagnostic_only`, 자격 주장 아님):** `n=2048` `579.46 us` GPU vs `474.94 us` CPU, `n=4096` `655.62 us` GPU vs `771.37 us` CPU.
2. **1D/2D `W in {1, 2, 4}` 중첩 BDF1 윈도우 전처리기 (`cuda/pde_window_precond.cu`, `--fmad=false`):**
   - Brusselator 1D(`512, 514, 2048`), Gray–Scott 2D(`side=17, 32`, `18x18` 공유 메모리 헤일로 타일, 영 Neumann), Allen–Cahn 2D(`side=17, 18, 33, 64, 128`, `n=16384` 주기 경계 + 홀수 `side` Jacobi) 전 27개 윈도우 케이스 수렴 **`<= 9.519e-12`** (순차 CPU BDF1 대비 `seq_diff <= 1.206e-11`).
3. **ABI 격리 (`cuda/fast_companion_api.cu`, `cuda/mosaic_cuda_fast.map`):**
   - `libmosaic_cuda_fast.so`는 `libtorch` 의존성 **0개**, 공개 심볼은 정확히 2개(`mosaic_get_fast_cuda_api_v1`, `mosaic_get_fast_cuda_pde_api_v1`)만 노출한다.

## 범위 제한 및 검증 증거

- **`qualified_limited` 사유:** 5-대각 PCR, CUDA FFT/Block-Krylov 스윕, 하드웨어 CUPTI 할당 카운터는 본 슬라이스 범위 밖(정적 코드 감사 + `arena_fingerprint`/`is_pointer_stable`로 무할당 검증).
- `build-verify` Release CTest: `7/7` passed
- ASan/UBSan CTest: `7/7` passed (`asan_ubsan.log`)
- `build-cuda-verify` CUDA+LibTorch CTest: `18/18` passed (`full_dim_pde_kernels` 포함)
- `compute-sanitizer` (`memcheck` / `racecheck` / `synccheck`): **3종 모두 0 errors / 0 hazards / 0 warnings** (`compute_sanitizer.log`)
- 적대적 C9 감사 및 수정 라운드 1 통과: `C9_REVIEW.md`
- 다음 실행 노드: `M10R-N04` (Full-Vector Reduced Topology/EESS, Multi-Lane Homotopy, Rank-r SMW Online Adapter & Vector Graph Epoch)
