# M10R-N01 실행 보고서 — 영구 `RODAS5P` 스케줄 세션 및 반축 분리 교정

**계획:** `MOSAIC-V10R-PROMOTE-20261225` · **노드:** `M10R-N01` · **판정:** `completed / achieved`
**정책:** Gemini 단독 수행(Bonsai 27B 및 로컬 LLM 미사용). 동결 `MOSAIC-V10-PROD-20261214` (`371bd47`, `HOLD`) 기록은 일체 수정하지 않았다.

## 핵심 구현 및 수치 결과

1. **무할당 영구 스케줄 세션 (`include/mosaic_ode/poly_backbone.hpp`, `cpp/integrators/rodas5p_causal.cpp`):**
   - `Rodas5pWorkspace::configure_schedule`, `advance_to`, `evaluate_dense`, `checkpoint`, `is_complete`, `is_stopped` 추가(기존 `configure`/`step_fixed`/`solve_to_end` 호환 유지; `configure()` 재호출 시 기존 `schedule_`/`epochs_`/`next_schedule_idx_` 명시 초기화).
   - 100회 체크포인트 재설정 대신 단일 `configure_schedule` + `advance_to` 사용 및 클립 착지 시 스텝 크기 유지(`h >= 0.5 * proposed_h_`).
   - `Brusselator64` (`t in [0, 10]`, 101점): 선형 분해 `417 -> 139` (`3.0x` 감소), RHS 평가 `3334 -> 1109` (`3.0x` 감소), `AllocGuard` 핫루프 힙 할당 `0`회, 기존 대비 최대 차이 `2.913e-07`.
   - `dense_H` 연속 확장: 전역 4차(국소 `O(h^5)`, 4차 다항식, `H u == D k`), 실측 국소 차수 `5.065` (`err1=4.116e-09`, `err2=1.230e-10`). 시행 시작 시 `has_last_step_ = false`로 무효화하여 거부·실패·Yield 이후 손상된 보간값 반환을 차단했다. 강성 Prothero–Robinson($\lambda=-10^4$)에서는 국소 차수 감소(`4.074`)가 관측된다.
2. **비공유 반축 분리 교정 (`benchmarks/calibrate_v10r_policy.py`) 및 무재조정 12셀 확인 (`benchmarks/run_v10r_cpu_confirmation.py`):**
   - 교정 격자(`cal`: Brusselator `256/1024`, Gray–Scott `16x16`, Allen–Cahn `32x32`)와 확인 격자(`confirm`: `512/2048`, `32x32`, `64x64`)의 독립 `Radau`/`BDF` 참조 SHA-256 집합이 완전히 분리됨을 런타임·테스트에서 검증.
   - 동결 정책 해시: `policy_sha256 = fb8d4da749974605267195b3e3bbd73ed428c479b9a43d4e1fa38547b714d72c` (Arm-A-only pre-N06, `host: "diagnostic_only"`).
   - **12/12 확인 셀 전원 통과** (`outputs == 101`, `E - d > 0`, `d <= tau/100`, `E + d <= tau`):
     - `brusselator` `512`, `1e-4`: `RODAS5P_BANDED`, `rtol=1e-4`, WRMS `1.620e-5`, `0.0110 s` (구 `N11` `0.0576 s`)
     - `brusselator` `512`, `1e-6`: `RODAS5P_BANDED`, `rtol=1e-6`, WRMS `2.723e-7`, `0.0137 s` (구 `N11` `0.0563 s`)
     - `brusselator` `512`, `1e-8`: `RODAS5P_BANDED`, `rtol=1e-9`, WRMS **`2.749e-9`**, `0.0375 s` (구 `N11` **미달** `1.121e-8`, `0.0674 s`)
     - `brusselator` `2048`, `1e-4`: `RODAS5P_BANDED`, `rtol=1e-4`, WRMS `1.620e-5`, `0.0434 s` (구 `N11` `0.1971 s`)
     - `brusselator` `2048`, `1e-6`: `RODAS5P_BANDED`, `rtol=1e-6`, WRMS `2.719e-7`, `0.0540 s` (구 `N11` `0.2107 s`)
     - `brusselator` `2048`, `1e-8`: `RODAS5P_BANDED`, `rtol=1e-9`, WRMS **`2.748e-9`**, `0.1412 s` (구 `N11` **미달** `1.120e-8`, `0.2457 s`)
     - `gray_scott` `2048` (`1e-4 / 1e-6 / 1e-8`): `DOPRI5`, `0.0068–0.0079 s`, 최대 WRMS `1.640e-10`
     - `allen_cahn` `4096` (`1e-4 / 1e-6 / 1e-8`): `DOPRI5` / `TSIT5` / `DOPRI5`, `0.0200–0.0223 s`, 최대 WRMS `1.337e-8`

> **과학적 범위 주의:** 위 벽시계 시간은 공유 호스트(`host: "diagnostic_only"`) 진단치이며, `M10R-N06`의 전용 호스트·빈 JIT 캐시 `cold` 180쌍 AB/BA 자격이나 GPU 순가속 주장이 아니다.

## 검증 증거

- `build-verify` CTest: `6/6` passed
- `build-verify/asan` ASan/UBSan CTest: `6/6` passed (`asan_ubsan.log`)
- 독립 Gemini C9 리뷰 및 수정 반영: `C9_REVIEW.md`
- 다음 실행 노드: `M10R-N02` (Zero-Tax Cold Dispatch, Lazy Companion Loader & Arbitrary-Dimension GPU Shadow Probe)
