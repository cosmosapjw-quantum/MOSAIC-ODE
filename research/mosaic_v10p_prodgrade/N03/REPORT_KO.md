# M10P-N03 완료 보고서 — Zero-LibTorch AST 검증 NVRTC 런타임 ODE/PDE 컴파일러 및 디스크 PTX 캐시

- **계획 / 노드:** `MOSAIC-V10P-PRODGRADE-20261226` / `M10P-N03`
- **기준 커밋:** `e7efe5872365238ce1a0a671adc3ef306736122e`
- **판정:** `achieved` (독립 C9 감사 `7e0ce17c-6b84-4754-a20c-cf8d6aa89df8`: Fix Round 1 이후 **`APPROVED`**)
- **LLM 실행 정책:** 100% Gemini (`Model="inherit"`, 로컬 LLM/Bonsai 27B 0건)

## 1. 주요 구현 내용

1. **엄격 허용목록 AST/DSL 파서·CPU 평가기·`Dual64` 방출기 (`include/mosaic_ode/rhs_ast.hpp`, `cpp/cowork/rhs_ast.cpp`):**
   - `t`, `y[i]`/`u_i`, `p[k]`, 이항 `+ - * / ^`, 단항 `+ -`, 13종 수학 함수(`sin, cos, tan, exp, log, sqrt, tanh, sinh, cosh, abs, pow, min, max`), 1D/2D 스텐실(`u[c], lap1d(c), lap2d_neumann(c), lap2d_periodic(c)`) 지원.
   - `AstNode`에 문자열을 일절 보관하지 않아 호출자 원문이 CUDA 소스로 전달될 수 없으며, **`86/86 (100%)`** 인젝션/비정상 페이로드를 NVRTC 진입 전 `MOSAIC_INVALID_ARGUMENT`로 차단.
   - `--fmad=false` FP64 RHS 및 유한차분 절단오차 0의 전방 모드 **`Dual64` 해석적 JVP** 동시 방출. 비유한 출력·정의역 위반(`sqrt(0), log(<=0), 1/0, pow(-1, y[1])`) 및 `dual_min`/`dual_max` 비활성 분기 `NaN` `.dot` 모두 `MOSAIC_NUMERICAL_FAILURE`로 fail-closed.
2. **Zero-LibTorch 지연 로딩 NVRTC 컴패니언 (`include/mosaic_ode/nvrtc_fast_api.hpp`, `cuda/nvrtc_fast_companion.cpp`, `cuda/mosaic_nvrtc_fast.map`):**
   - 엄격 C11 헤더 통과(`gcc -x c -std=c11 -Wall -Wextra -Wpedantic -Werror -fsyntax-only`).
   - `libmosaic_nvrtc_fast.so`: **`libtorch` `DT_NEEDED` 0건**, 공개 심볼 정확히 **1개**(`mosaic_get_fast_cuda_nvrtc_api_v1`). 기존 `libmosaic_cuda_fast.so`는 `libnvrtc` 미의존 및 정확히 **4개** 심볼 유지.
   - SHA-256 디스크 PTX 캐시(`f64`, `abi`, `capi`, `sm_XY`, `nvrtc`, 컴파일 옵션, 전체 생성 소스 해시 결합; `O_RDONLY | O_NOFOLLOW | O_CLOEXEC` + `fstat` 읽기, `O_EXCL` `0600` + `fsync` + 원자적 `rename` 쓰기). 캐시 히트 시 `nvrtc_compile_ns == 0`, 1바이트 변조/절단/심볼릭 링크 거부 및 자동 재컴파일 복구 검증.
   - `CompanionLoader::nvrtc_api()`로 `<origin_dir>` 및 `<origin_dir>/../mosaic_ode/` 자동 탐색(명시적 `MOSAIC_CUDA_NVRTC_LIB` 지정 시 fail-closed).

## 2. 패리티·캐시·보안 요약

- **RHS / `Dual64` JVP 패리티 (`--fmad=false`):** `Robertson`, `Van der Pol (mu=1000)`, `Oregonator`, `Lorenz-96 (n=256)`, `RD1D-Neumann`, `AllenCahn2D-Periodic (32x32)`, `GrayScott2D-Neumann (16x16)` 전량 **`0 ULP`**; `RD1D-Periodic (tanh)` `2/4 ULP`; `TranscendentalSoup` (13종 함수) `1/2 ULP`.
- **디바이스 상주 적응형 궤적(`DOPRI5`/`TSIT5`, 단일 블록 `<<<1, 256>>>` 논리 1-H2D/1-D2H/1-launch):** `Lorenz-96` `6.40e-14/1.63e-13`, `AllenCahn2D` `5.55e-16/9.99e-16`, `GrayScott2D` `5.55e-17/3.33e-16`, `RD1D-Neumann` 적응형 `7.44e-10/8.40e-10`(고정 스텝 `0.000e+00`), `VdP` PI `6.66e-16`. (`h2d_count=1/d2h_count=1`은 논리 단계 수이며 실제 전송 바이트는 `cuda_h2d_bytes`/`cuda_d2h_bytes`에 정확히 기록.)
- **PTX 캐시:** Cold `309.2 ms` -> 2차 컴파일 히트 `nvrtc_compile_ns == 0`, 심볼릭 링크/손상 파일 원자적 복구, NVRTC 미존재 시 CPU AST `DOPRI5` 폴백(`2.442e-15` 일치).

## 3. 새니타이저 및 검증

- `build-verify`: `10/10` (`0.08s`) · `build-verify/asan`: `10/10` (`RC=0`, `asan_ubsan.log`)
- `build-cuda-verify`: `23/23` (`28.61s`) · `pytest`: `92/92` (Fix Round 1 전 통과; Closeout `verify_preproduct.sh`에서 재실행)
- `compute-sanitizer` 4/4 (`compute_sanitizer.log`, `OVERALL_RC=0`): `memcheck`/`racecheck`/`synccheck`/`initcheck` 전량 오류·해저드 `0건`.
- 바이너리 해시: `libmosaic_nvrtc_fast.so = 62030e0d...`, `libmosaic_cuda_fast.so = 2df14963...`, `weaveode_nvrtc_fast_ode = 018945b2...`.
