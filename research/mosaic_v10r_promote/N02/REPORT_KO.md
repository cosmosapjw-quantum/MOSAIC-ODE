# M10R-N02 실행 보고서 — Zero-Tax Cold Dispatch, Lazy Companion Loader & 임의 차원 Custom CUDA Shadow Probe

**계획:** `MOSAIC-V10R-PROMOTE-20261225` · **노드:** `M10R-N02` · **판정:** `completed / qualified_limited`
**정책:** Gemini 단독 수행(Bonsai 27B 및 로컬 LLM 미사용). 동결 `MOSAIC-V10-PROD-20261214` (`371bd47`, `HOLD`) 기록은 일체 수정하지 않았다.

## 핵심 구현 및 실측 결과

1. **Zero-Tax Cold Dispatch & `dlopen` Companion (`include/mosaic_ode/companion_loader.hpp`, `cpp/cowork/companion_loader.cpp`, `cuda/fast_companion_api.cu`):**
   - `weaveode_core`와 CPU 실행 파일(`weaveode_poly_cpu_backbone_test`, `weaveode_companion_loader_test`, `weaveode_nd_shadow_probe`)은 `libtorch`와 `libcudart`에 대한 `DT_NEEDED`가 **0개**다(`readelf_check.log`).
   - 신규 경량 공유 라이브러리 **`libmosaic_cuda_fast.so`** (`92 KB`, `CUDA::cudart` + `weaveode_core`만 링크, `libtorch` 미링크, `nm -D` 단일 공개 심볼 `mosaic_get_fast_cuda_api_v1`)를 분리했다.
   - `companion_loader.hpp`는 C11 클린(`gcc -std=c11 -Wall -Wextra -Wpedantic -x c -fsyntax-only` 통과)하며 `struct_size`/`abi_version` 검증, `MOSAIC_CUDA_FAST_LIB` fail-closed, `probe_create`/`probe_destroy` CUDA 초기화·해제 시간의 `cuda_sync_ns` 과금을 강제한다.
   - 실측 콜드 기동 시간: 순수 CPU `companion_loader` 중앙값 **`1.35–1.59 ms`** (`< 5 ms`, 구 `libtorch_cuda.so` 정적 링크 바이너리 `1.50 s` 대비 ~1,000배 단축). `libmosaic_cuda_fast.so`의 실제 콜드 `probe_create`(CUDA 컨텍스트 최초 생성 포함)는 **`~236 ms`**(새니타이저 하 `205–305 ms`)이며 전액 `work.cuda_sync_ns`에 계상된다.
2. **임의 차원 Custom CUDA Shadow Probe (`include/mosaic_ode/nd_shadow_probe.hpp`, `cuda/nd_shadow_probe.cu`, `--fmad=false`):**
   - `N04`의 2변수 제한을 **`dim in [1, 65536]`** (검증: `1, 512, 513, 2048, 4096, 65536`)로 확장.
   - 2개 직교 단위 벡터와 워프 셔플(`__shfl_down_sync`) + 공유 메모리 `FP64` 9-성분 병렬 리덕션 커널(`nd_rayleigh_reduce_kernel` + `nd_rayleigh_classify_kernel`)로 `<v_i, v_j>`, `<v_i, w_j>`, `||w_j||^2`, 비정규 잔차 `nr`, 직교 강성(`nr * window > 24.0 -> Stiff`) 및 2-슬롯 비동기 이벤트·세대 펜싱을 구현했다.
   - 도함수 권한(`MOSAIC_DERIV_FORBIDDEN` 0-콜백, `PROVIDED_ONLY`, `ALLOW_FD` + `replay_safe_callbacks==1`) 및 부분 enqueue 오류 시 스트림 드레인(`drain_on_error`)을 강제한다.

## 범위 제한 및 검증 증거

- **`qualified_limited` 사유:** `FastCuda` lazy companion과 `ND` 프로브는 검증되었으나, `LibTorchCuda` 티어 lazy loading(`CpuOnly` 폴백)과 LibTorch 비의존 통합 드라이버는 각각 `M10R-N04`/`M10R-N05`에서 완성한다.
- CPU Release CTest: `7/7` passed (`0.03 s`)
- ASan/UBSan CTest: `7/7` passed (`0.26 s`, `asan_ubsan.log`)
- CUDA+LibTorch Release CTest: `17/17` passed (`5.97 s`)
- `compute-sanitizer` (`memcheck` / `racecheck` / `synccheck`, 2-슬롯 동시 포화 포함): **3종 모두 0 errors / 0 hazards** (`compute_sanitizer.log`)
- `readelf -d` / `nm -D`: `readelf_check.log`
- 적대적 C9 감사 및 수정 라운드 1 통과: `C9_REVIEW.md`
- 다음 실행 노드: `M10R-N03` (Full-Dimension `512–16384` Custom CUDA Stiff PDE Kernels & Window Preconditioner)
