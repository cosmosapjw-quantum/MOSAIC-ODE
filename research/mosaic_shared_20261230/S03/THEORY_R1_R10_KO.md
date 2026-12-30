# S03 이론 분석 (R1–R10) — 수락 스텝과 실제 궤적의 일치

- 계획 ID: `MOSAIC-SHARED-20261230`
- 노드: `S03` (`수락 스텝과 실제 궤적의 일치`)
- 선행 노드: `S01` (신규 CPU 빌드 ID `e28687ab...` 확보)

## R1. 질문과 주장
솔버가 수락해 방출한 모든 스텝 원장과 101시점 궤적 바이트·허용오차(`rtol`, `atol`, `atol_vec`)·경로·도함수 권한·수락 ID 순서가 원식 FP64 독립 재생기(`benchmarks/step_oracle.py`)의 불변식을 우회 불가능(fail-closed)하게 통과하는가? 그리고 과거 `v1.0q` 보고값 `29,904`건은 로컬 원시 원장으로 재인증 가능한가?

## R2. 기존 증거 및 과거 `29,904`건 포렌식 조사
로컬 저장소 및 백업(`/media/cosmosapjw/backup`) 전수 탐색 결과, 과거 `v1.0q` `N03–N06`의 전체 원시 스텝 JSONL 원장은 존재하지 않으며 **`research/mosaic_v10q_qualification/N03/STEP_LEDGER_SAMPLE.jsonl` 4행**(DOPRI5 2행, BDF 1행, JFNK 1행)만 보존되어 있다.

| 과거 노드 | 출처 파일 | 보고값 / 재합산 | 증거 등급 |
|---|---|---:|---|
| M10Q-N03 | `N03/ORACLE_SUMMARY.json` | `2,529` / `2,529` | `historical_summary_only` (`false_acceptances`: 미재검증 `null`) |
| M10Q-N04 | `N04/BATTERY.json` (`04 LAWSON=null`) | `24,636` / `24,636` | `historical_summary_only` (`false_acceptances`: 미재검증 `null`) |
| M10Q-N05 | `N05/DEVICE.json` | `1,402` / `1,402` | `historical_summary_only` (`false_acceptances`: 미재검증 `null`) |
| M10Q-N06 | `N06/OVERLAP_CONTINUITY.json` (`NODE_CLOSEOUT.json:24`) | `1,337` / `1,337` | `historical_summary_only` (`false_acceptances`: 미재검증 `null`) |
| 합계 | `N10/RELEASE_DECISION.json:146-164` | **`29,904`** (`4`행 표본만 실재) | `29,900`건 미확인 유지 (0으로 가정 금지) |

## R3. 정의·단위
- 상미분방정식 $\dot y = f(t,y)$, 성분별 척도 $s_i = a_i + r\max(|y_i^n|, |y_i^{n+1}|)$.
- 원 차원 WRMS: $\sqrt{\frac{1}{n}\sum_{i=1}^{n} z_i^2}$ (`scale_i == 0`이고 `e_i == 0`일 때 `z_i = 0`, `e_i != 0`이면 `inf`).
- `expected_rtol`, `expected_atol`, `expected_atol_vec`, `expected_derivative_policy`, `require_nonnegativity`, `is_autonomous`가 모두 실행 신원과 결합되어야 한다.

## R4. 경쟁 가설
- (H0) 현 `step_oracle.py`와 `step_audit_jsonl.hpp`는 S03의 모든 위조·누락·불일치 경로를 차단한다.
- (H1) `atol_vec` 무검증, 도함수 권한 필드 부재, BDF 다단 감차·무증거 재시동·BDF2 스텝비 미검사, `dim>64` `stages_sha256` 무검증, `wrms_reported` 미대조, `rec.step_index` 덮어쓰기, `bool`/`str` 암묵 형변환 및 미포획 예외(`LinAlgError`/`AttributeError`) 등 실질 거짓 양성·거짓 거절 허점이 남아 있다.

## R5. 유도 및 독립 반증 반례 (`CE1`–`CE28`, 서브에이전트 `e762cfc4` 검증 완료)
1. **`CE1` (`atol_vec` 위조)**: `atol=1e-10, atol_vec=[1e9, 1e9]`에서 1→100 오차가 `passed=True` (`max_wrms=3.5e-8`).
2. **`CE2`/`CE10`/`CE24` (암묵 형변환)**: `wrms_reported=True`, `expected_accept_count=True`, `JFNK order=999`·`f0=[nan]`·문자열 수치·`branch_det_sign=1.9`가 `passed=True`.
3. **`CE3`/`CE13` (`RODAS5P`)**: `backward_error_reported=-1e100` 통과; 비자율 ODE(`y'=t`)에서 `time_deriv=None`이면 거짓 거절.
4. **`CE4` (비음수성 생략)**: `enforce_nonnegativity` 생략 시 `y1=[-1e-9]` 통과.
5. **`CE5a`/`CE5b`/`CE6` (`BDF`)**: `q=5→2` 다단 하강, 거절 이력 없는 `q=1` 재시동, `BDF2` `h1/h0=10.0` (안정 한계 `1+√2 ≈ 2.4142` 초과) 통과.
6. **`CE7`/`CE23`/`CE25` (고정 공차)**: `rtol=1e-14, atol=1e-16`에서 `c=9e-13` 곡률 위조, `y1=1e6`에서 `err_or_delta` `5e-5` 변조 전파, `y0=1e6`에서 `Z_pred[0]=1e6+1e-8` 통과.
7. **`CE8` (`dim>64`)**: `stages_sha256="0"*64` 무검증 통과.
8. **`CE9`/`CE11`/`CE12`/`CE20`/`CE21`**: 큰 `t0=1e6`에서 `h` 200% 오차, `state_atol=1e-10` 고정으로 `1e-11→5e-11` 오차, `kscale`로 작은 성분 stage 오염, `y_jump` 900% 점프, RODAS FD 폴백 `eff_atol` 완화 통과.
9. **`CE14` (메서드 전환)**: `DOPRI5→JFNK` 전환 시 `prev_y0`/`prev_h` 미초기화로 `use_bdf2=True` 통과.
10. **`CE17`/`CE18`/`CE27`/`CE28`**: 특이 `W1`/`W_band`에서 미포획 `LinAlgError`, 비-`dict` 레코드에서 `AttributeError`, `json.loads`가 비표준 `NaN`/`Inf` 허용.
11. **`CE19` (`wrms_reported`)**: 실제 `0.196835`를 `0.0`으로 허위 보고해도 통과.
12. **C++ 기록기(`step_audit_jsonl.hpp` & `bdf_nordsieck.cpp`)**: `write()`/`write_jfnk()`가 `rec.step_index` 대신 `count_++` 사용, `write_minimal_step()` `"order":5` 하드코딩, `ferror`/`fflush` 미검사, `bdf_nordsieck.cpp:830,1012` RHS 실패 시 이전 기울기 잔존.

## R6. 정상 확인 항목 (오탐 방지 기준)
- `brusselator_1d_jac_ab`와 `_solve_linear_rodas` 밴드 인덱스 일치.
- `JFNK` 가변 스텝 `BDF2` Milne LTE 계수 $(1+\omega)/(2+3\omega)$가 $y=t^3$에서 `1.000000` 일치.
- `compact BDF1 → BDF2` 정상 승강 통과(`h` 변조·2차항 변조 적발).

## R7. 판별 결론
**H1 채택.** `step_oracle.py`, `step_audit_jsonl.hpp`, `bdf_nordsieck.cpp`를 최소 수정해 위 허점을 차단한 뒤, 신규 후보 CPU 바이너리(새 빌드 ID 발급)로 정상군 전체 원장(HDD 불변 저장)과 음성 변조군(100% 적발)을 재검증해야 한다. (`LAWSON`, `dim>64 BDF q>=2`, GPU 원장=S05는 명시적으로 미지원/이관 표기.)

## R8. 구현 순서
- `S02` `W1–W3` 측정을 `e28687ab...` 바이너리로 먼저 마친 뒤 C++ 헤더/소스를 수정·재링크해 바이너리 혼합을 방지한다. (Python `step_oracle.py` 수정 및 음성 시험은 병행 설계 가능.)

## R9. 민감도·교란
- 큰 `t0`, 작은 `y`, 혼합 스케일, 엄격 공차(`1e-12`/`1e-14`), 비자율 ODE, 클리핑 슬리버(`h_try < 0.5*h_saved`)에서 과잉 거짓 거절이 나지 않도록 스케일 적응형 공차를 유도·검증한다.

## R10. 구현 계약
- `replay_step_ledger`에 선택적 엄격 기대값 인자(`expected_rtol`, `expected_atol`, `expected_atol_vec`, `require_nonnegativity`, `expected_derivative_policy`, `require_wrms_match`, `strict_bdf_transitions`, `stages_bytes` / `stages_sha256` 검증 등) 추가(기존 호출자 하위호환 유지).
- 엄격 JSON 파싱(`parse_constant`로 `NaN`/`Infinity` 차단), 엄격 타입 검사(`bool`/`str` 거절), 구조화된 예외 포획(`LinAlgError`, non-`dict`), `wrms_reported` 교차 검증, `JFNK` 메서드 전환 시 이력 초기화.
- `step_audit_jsonl.hpp`의 `rec.step_index` 보존, `ferror`/`fflush` 체크, `bdf_nordsieck.cpp` 실패 시 안전 처리 및 재시동 플래그 방출(C++ 수정 후 `S01` 빌드 해시 재갱신 및 영향받은 CTest/pytest 재실행).
