# M10-N01 실행 보고서 — SSOT·표현·계측 접합 및 Polyalgorithmic C++20 코어 계약

**노드 ID:** `M10-N01` · **계획:** `MOSAIC-V10-PROD-20261214` · **종료 판정:** **`achieved`**
**기준 커밋:** `4c3c969c9a00a9196c61ca1ef543f9ad62d1431f` (기준선 부모 `a799934c32cdb08d37eb2e335e98ce23f243b73e`)
**출력 포트 확정:** `core_abi_v2`, `capability_contract`, `work_telemetry_contract` (소비자: `M10-N02`, `M10-N03`)

## 1. 목표 및 이론 동결 요약 (`R1–R10`)

`weaveode` V0 부트스트랩(`0.2.0a0`)의 기존 C ABI v1과 Python 테스트를 100% 보존하면서, 프로덕션 `mosaic_ode` C ABI v2 및 무할당 C++20 코어 계약을 정립했다. 상세 수학적 정식화와 반례는 [REPRESENTATION_BRIDGE.md](REPRESENTATION_BRIDGE.md) 및 [CONTRACTS_AND_COUNTEREXAMPLES.json](CONTRACTS_AND_COUNTEREXAMPLES.json)에 동결했다.

- **4중 수락 규약 및 `K/U` 표현 브리지 (`R1`, `R3`):** 스텝 수락 권한을 `FP64` 원 이산 잔차, 독립 국소 오차, 하드 제약, 분기 연속성에 고정하고 `IDENTITY_K` / `SLOPE_SCALE_H` / `LOWER_TRI_GAMMA_INV` 변환 및 무차원 가중치 `K`-리드아웃(`h` 이중 곱셈 방지)을 정식화했다.
- **투영/물리 잔차 분리 및 유일 결함 소유권 (`R4`):** 투영 부분공간 잔차(`MOSAIC_RESIDUAL_PROJECTED_SUBSPACE`)는 스텝 수락 인증을 수행할 수 없도록 명시적으로 차단하고, 고정 용량 `UniqueDefectLedger<64>`로 결함 ID 중복 집계를 금지했다.
- **`VigilODE` 계승 0-콜백 능력 질의 및 `DerivativePolicy` (`R2`):** `FORBIDDEN`, `PROVIDED_ONLY`, `ALLOW_FD` 및 `FUNCTION_ONLY` 모드를 `MosaicRouteId` 0..11과 1:1 매핑하고, 비자율 `df/dt` 누락, 실험적 정칙 질량행렬, 연구 전용 DAE 경계를 콜백 진입 전 사전 판정한다.
- **FRG 이동 WRMS 가드 및 6종 반례 (`R5`, `R6`):** `B_guard = (rho + kappa_s * eps_hat) / (1 - kappa_s)`와 0-스케일(`s_hat == 0, e_hat != 0`), 비유한(`NaN/Inf`), 비양수 `h`, 비자율 `df/dt` 누락, 무허가 도함수 호출, `h` 이중 곱셈 오염의 6종 반례(`CE-01`..`CE-06`)를 확정했다.
- **WorkCounters 보존 법칙 및 C ABI v2 명세 (`R7–R9`):** CPU/GPU/LibTorch/NVRTC/섀도우/온라인/폴백/힙할당 26개 필드를 포함하는 `mosaic_work_counters`와 RAII `AttemptWorkTransaction`을 고정하고, `M10-N02`/`M10-N03` 진입 헤더 시그니처를 확정했다.

## 2. 구현 및 RED-GREEN 검증 (`C1–C8`)

### RED -> GREEN 증거
- **사전 RED (`C1`/`C3`):** 구현 전 [tests/test_n01_contracts_parity.py](../../../tests/test_n01_contracts_parity.py) 실행 시 `3 failed` (`weaveode._native`에 `query_capabilities_v2` / `moving_wrms_guard` 부재) 확인.
- **신규 구현 (`C5`):**
  - [include/mosaic_ode/c_api.h](../../../include/mosaic_ode/c_api.h): ISO C11/C++20 공용 C ABI v2(`MOSAIC_ODE_ABI_VERSION = 2u`), 10개 exported C 심볼.
  - [include/mosaic_ode/telemetry.hpp](../../../include/mosaic_ode/telemetry.hpp): ABI `static_assert`, 0-할당 `UniqueDefectLedger<64>`, 작업 보존 `AttemptWorkTransaction`.
  - [include/mosaic_ode/capabilities.hpp](../../../include/mosaic_ode/capabilities.hpp): `PolySolverSession::query_capabilities`, `GuardedSystemInvoker`, `bridge_from_weaveode_v1`.
  - [cpp/capabilities.cpp](../../../cpp/capabilities.cpp): 0-콜백·0-할당 능력 질의기, `long double` 누산 FRG 이동 WRMS 가드, `K/U` 변환·리드아웃, 잔차 부호 검증, `FUNCTION_ONLY` 텔레메트리 감사.
  - [cpp/python_module.cpp](../../../cpp/python_module.cpp), [setup.py](../../../setup.py), [src/mosaic_ode/__init__.py](../../../src/mosaic_ode/__init__.py): 기존 `weaveode` v1 API를 유지하며 `moving_wrms_guard`·`query_capabilities_v2` 패리티 바인딩을 가산 노출.
- **신규 테스트 (`C6–C8`):**
  - [tests/c/test_c_api_v2.c](../../../tests/c/test_c_api_v2.c): 엄격 ISO C11 (`-std=c11 -Wall -Wextra -Wpedantic`) 스모크.
  - [tests/cpp/test_capabilities_and_units.cpp](../../../tests/cpp/test_capabilities_and_units.cpp): Release/Debug 모두 활성인 `MOSAIC_CHECK` 기반 0-힙할당(`operator new` 감시), 0-무허가 콜백, 유리수 `K/U`·`B_guard`·반례·범위 외 enum·v1 브리지 검증.
  - [tests/test_n01_contracts_parity.py](../../../tests/test_n01_contracts_parity.py): C++ 대 Python `contracts.py` FP64 이동 WRMS 일치성(`< 1e-15`) 및 능력 질의 패리티.

## 3. 독립 Diff 리뷰 (`C9`) 및 수정 내역

단일 독립 diff 리뷰에서 3건의 결함을 식별하여 최소 수정 후 전체 검증을 재실행했다.

1. **`C9-DEFECT-01` (`tests/cpp/test_capabilities_and_units.cpp`):** Release(`-DNDEBUG`) 빌드에서 표준 `assert()`가 제거되어 검증이 무력화되고 미사용 변수 경고가 발생하던 문제를 상시 실행 `MOSAIC_CHECK(cond)` 매크로로 교체해 해결했다.
2. **`C9-DEFECT-02` (`cpp/python_module.cpp`):** `METH_VARARGS | METH_KEYWORDS` 함수 포인터 캐스트의 `-Wcast-function-type` 경고를 제거해 `-Wall -Wextra -Wpedantic` 경고 0건을 달성했다.
3. **`C9-DEFECT-03` (`cpp/capabilities.cpp`):** C ABI 경계로 전달되는 범위 외 정수 enum 값에 대한 상하한 검사를 `mosaic_query_capabilities_v2` 및 `mosaic_convert_residual_sign_v2`에 추가하고 단위 테스트로 고정했다.

## 4. 수용 기준 및 검증 결과

| 기준 | 판정 | 근거 |
|---|---|---|
| `N01-A1` | **PASS** | 모든 지원/미지원/범위 외 조합에서 사용자 콜백 0회·힙 할당 0회 일관 응답 (`test_capabilities_and_units` Release/Debug). |
| `N01-A2` | **PASS** | `FORBIDDEN` / `PROVIDED_ONLY` / `FUNCTION_ONLY`에서 무허가 `J`/`JVP`/`FD`/`df_dt` 진입 0회 및 `MOSAIC_PERMISSION_DENIED` 반환. |
| `N01-A3` | **PASS** | `K/U` 변환·`h` 이중 곱셈 검출·투영 잔차 비인증·유일 결함 장부·`B_guard`/0-스케일/NaN 규칙이 유리수 픽스처 및 Python FP64 참조(`< 1e-15`)와 일치. |
| `N01-A4` | **PASS** | `AttemptWorkTransaction` 작업 보존 검증, `pytest` 40/40 통과, CPU `ctest` 4/4, CUDA 13.5+NVRTC+LibTorch `ctest` 5/5, ASan/UBSan Debug `ctest` 4/4 통과. |

## 5. 미검증 영역 및 다음 핸드오프 (`C10`)

- **명시적 비주장(Non-claims):** 본 노드는 계약·표현·계측 접합 노드이며, 솔버 수준 GPU 속도 향상, 고전 CPU 적분기 본체, 커스텀 CUDA 수치 커널 실행은 주장하지 않는다(각각 `M10-N02`, `M10-N03`, `M10-N11` 담당).
- **동결 계획 무변경:** `docs/ssot/mosaic-v1.0-prod-20261214/` 하위 파일 변경 0건, `PLAN_MANIFEST.json` SHA-256 검증 통과.
- **다음 실행 가능 노드:** `M10-N02`(CPU Polyalgorithmic 백본, `next_node`) 및 `M10-N03`(CUDA 13.5 + LibTorch DeviceArena & NVRTC 융합 커널)가 `ready` 상태로 전이되었다.
