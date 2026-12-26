# M10P-N01 완료 보고서 — 연속 밀집 출력(`DOPRI5`/`TSIT5`/`BDF1–5`), 이벤트 엔진, `PolyAutoSession` 및 `12/12` 엄격 교정

- **계획 / 노드:** `MOSAIC-V10P-PRODGRADE-20261226` / `M10P-N01`
- **기준 커밋:** `5b9bd6736fd46879e0559640df0519e69fd369d9`
- **판정:** `achieved` (독립 C9 감사 `4197d949-0bf9-48e2-809c-69848d9425d3`: Fix Round 1 이후 **`PASS_WITH_MINOR_NOTES`**)
- **LLM 실행 정책:** 100% Gemini (`Model="inherit"`, 로컬 LLM/Bonsai 27B 0건)

## 1. 주요 구현 내용

1. **연속 4차 밀집 출력 (`DOPRI5`/`TSIT5`) 및 비클리핑 스케줄 (`cpp/integrators/dopri5_session.cpp`, `include/mosaic_ode/poly_backbone.hpp`):**
   - `DOPRI5` Hairer–Nørsett–Wanner 4차 계수(`kDopri5DenseD`, 8개 4차 Butcher 트리 `<= 2.22e-16`, 4차 다항식 오차 `8.882e-16`, 전역 차수 `4.906`) 및 `TSIT5` Tsitouras (2011) 최소노름 nullspace 해(`kTsit5DenseD`, `||d||_2 = 5.847`, 4차 다항식 오차 `1.776e-15`, 전역 차수 `4.999`) 구현.
   - `unclipped_dense_schedule = true` 옵션(기본값 `false`로 기존 클리핑 동작 100% 보존)으로 `dt=1.0` 인위적 스텝 클리핑을 제거하여 RHS 호출 수 대폭 절감(`DOPRI5`: `607 -> 133`, `TSIT5`: `607 -> 91`).
   - Hairer–Wanner 단계 강성 추정치 `h * ||k6 - k5||_2 / ||y6 - y5||_2` 추가(추가 RHS 0회, Van der Pol `mu=100` 느린 다양체에서 `2.59` vs 참값 `2.62`).
2. **`BDF1–5` Nordsieck 밀집 출력 및 `RODAS5P` 후진 오차 (`cpp/integrators/bdf_nordsieck.cpp`, `cpp/integrators/rodas5p_causal.cpp`):**
   - Horner 다항식 `sum_{k=0}^q (theta - 1)^k Z_k` 평가 및 고정 차수 전역 오차 차수 검증(`BDF1..5`: `1.022 / 2.000 / 3.012 / 4.022 / 5.030`), 힙 할당 0회(`AllocGuard`).
   - `RODAS5P` stage-0 `last_backward_error_`를 `Dense`·`Banded` 양쪽 백엔드에 기록(`1.486e-16`; 확인 Brusselator `1.020e-16..1.490e-16`)하고 `has_jacobian_inf_norm()`으로 `||J||_inf == 0` 강성 고정 버그 차단.
3. **Brent–Dekker 이벤트 엔진 및 `PolyAutoSession` (`include/mosaic_ode/poly_session.hpp`, `cpp/integrators/poly_session.cpp`):**
   - `subintervals=8` 브래킷 분할, 접선 중근 배제, 극소 구간 끝점 선택, `max_recorded_events` 포화 시에도 전용 `terminal_event_record_` 보존 및 `dropped_event_count()` 보고, `truncate_to_event` 후 `completed_ = false` 해제(3개 서브 솔버 공통).
   - `pending_switch_` 지연 전환으로 스텝 전환 시점에도 직전 스텝 밀집 출력 보존. Van der Pol `mu=100` (`switches=1, events=10`), `mu=1000` (`switches=1, events=11`), 구간별 강성->비강성 복귀 `lambda=200->1` (`switches=2`, 최종 `Tsit5`, `err=1.673e-06`), `MOSAIC_DERIV_FORBIDDEN` 무콜백 거부 확인.

## 2. 분리 반격자 교정 v2 및 `12/12` 엄격 `matching() <= 1.25` 확인

- **`binary_sha256`:** `f108fc60992f90af4d7caf8e3c64f03133baf01403660606b09e5aa986de316c` (`build-verify/mosaic_cohort_cpu_v10p`, `DT_NEEDED`에 `libtorch`/`libcudart` 0건)
- **`policy_sha256`:** `84a2764eda4cad0244ba7bbdb2dd72706d9b28df88261dc27c412822973d630c` (`disjoint_from_confirmation: true`, `confirmation_references_accessed: false`, `host: "diagnostic_only"`)
- **엄격 매칭 결과:** **`12/12` PASS** (최대 오차비 `1.0778`).
  - `Gray-Scott 2048` 3셀 전량 통과: `1e-4` `DOPRI5_DENSE` `(1.000001, 1.000001)`, `1e-6` `TSIT5_DENSE` `(1.000534, 1.000325)`, `1e-8` `DOPRI5_DENSE` `(1.013694, 1.017416)`.
  - `Allen-Cahn 4096`: 진단 호스트 `median_s` 동률 변동으로 `1e-4`가 `TSIT5_DENSE (rtol=1e-5)`로 선택되었으나 엄격 오차비 `(1.000000, 1.000000)` 통과(`F8` 참고).
  - `Brusselator 512/2048`: `RODAS5P_BANDED` 6셀 전량 통과, `last_backward_error` `1.020e-16..1.490e-16`.

## 3. 검증 요약 및 잔여 경미 메모

- `build-verify` CTest: `9/9` (`0.07s`, 경고 0건)
- `build-verify/asan` CTest: `9/9` (`0.70s`, 오류 0건, `asan_ubsan.log`)
- `build-cuda-verify` CTest: `20/20` + `1/1 cowork_switcher`
- 전체 `pytest`: `92 passed in 65.68s`
- 불변 파일 무변경 확인(`SSOT.json`, `SSOT_REMEDIATION.json`, `docs/ssot`, `research/mosaic_v10*`, `qualification.py`, `cohort_cpu.cpp`).
- **비차단 `LOW` 메모(`N1–N3`):** `dropped_events_` 터미널 이벤트 중복 카운트(`N1`), 단일 스텝 내 `step_buf_cap` 초과 시 후반 터미널 이벤트 누락 가능성(`N2`), `switch_to_method` 가드 순서(`N3`) — 향후 해당 파일 수정 시 정리 권고.
