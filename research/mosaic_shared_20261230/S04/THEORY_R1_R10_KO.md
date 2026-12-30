# S04 이론 분석 (R1–R10) — 수치 정확도와 API의 유효범위

- 계획 ID: `MOSAIC-SHARED-20261230`
- 노드: `S04` (`수치 정확도와 API의 유효범위`)
- 선행 노드: `S01` (`BUILD.json`), `S03` (`ORACLE.json`)

## R1. 질문과 주장
동일한 S03/S04 CPU 후보 빌드(`cohort_cpu = 2c31b387...`, `_native = d14a7276...` → `audit_relay` 수정 후 `f14a8a4d...`)가 명시적 RK(`DOPRI5`/`TSIT5`), Rosenbrock(`RODAS5P`), `BDF`(1–5차), `JFNK`(BDF1/BDF2), `LAWSON` 지수적분기 지원표와 21개 공개 API 조합 및 12개 대표 수치 문제, 매끄러운 5차 고정 스텝 수렴, Prothero–Robinson 강성 차수 저하 분리 표, 그리고 12개 확인 격자 PDE 참조 교차검증(`Radau`/`BDF`, `d <= τ/100`)을 모두 오수락 `0`·무허가 도함수 호출 `0`으로 통과하는가? (이 노드는 **CPU 대조에 한정**한다.)

## R2. 기존 증거 및 재사용 범위
- 과거 `v1.0q N04/BATTERY.json`은 `research/mosaic_v10q_qualification/N04/`에 동결되어 있으므로 절대 수정·덮어쓰지 않는다.
- `benchmarks/run_v10q_battery.py`는 `OUT_DIR`이 `N04`로 고정되어 있으므로 순수 계산/문제 정의만 재사용하고 별도 실행기 **`benchmarks/run_shared_numerics.py`**를 구현해 원시 원장을 HDD(`/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s04/`)에 저장하고 결과만 `research/mosaic_shared_20261230/S04/NUMERICS.json`에 기록한다.
- 확인용 PDE 참조 궤적 `build-verify/references/{0..3}-{Radau,BDF}.npy`는 `rtol=1e-12, atol=1e-14` 희소 방법선 참조로 `Store` 체크섬과 `reaction_reference.py`의 공간 이산화 일치 여부를 매 실행에서 재검증한다.

## R3. 정의·단위·유효범위
- 주류(Mainline): 상미분방정식(비강성·강성·고진동), `AUTO`, `DOPRI5`, `TSIT5`, `RODAS5P`, `BDF`, `LAWSON`, `JFNK`.
- 실험(Experimental): 정칙 질량행렬 계통(`M(t,y) y' = f(t,y)`).
- 연구 전용(Research-only): 미분대수방정식(DAE).
- 전역 상대 $L_2$: $\|Y - R\|_2 / \|R\|_2$ (단 $R=0$이면 절대 노름), 시점별 최대 WRMS(외부 척도): $\max_k \sqrt{\frac{1}{n}\sum_j \left(\frac{Y_{kj}-R_{kj}}{\max(1,\max_t|R_{tj}|)}\right)^2}$.
- 참조 불일치 한계: $d_{L_2} \le \tau/100$, $d_{\text{WRMS}} \le \tau/100$, 그리고 CPU 팔 오차 $E + d \le \tau$ (12셀 전부).
- 단위계: 대표 문제별 무차원/물리 시간·길이·농도 척도는 `reaction_reference.py` 및 Robertson(`y0+y1+y2=1`), HIRES(`y0=[1,0,...,0.0057]`), Oregonator(`s=77.27, w=0.161, q=8.375e-6`), Duffing 해밀토니안 `H` 보존을 따른다.

## R4. 경쟁 가설
- (H0) S03 보강 오라클(`require_wrms_match=True`, `expected_rtol/atol`, `strict_bdf_transitions=True`) 아래에서도 모든 CPU 대표 문제, 21개 API 계약, 고정-`h` 5차 수렴(`>=4.8`), 12개 확인 격자 CPU 참조 대조가 오수락 `0`으로 통과한다.
- (H1) `S03`에서 강화된 오라클(특히 `wrms_reported` 일치, `BDF` 전환 규칙, `RODAS5P` `time_deriv` 필수 검증, `atol_vec` 바인딩)이 대표 문제(예: Robertson `BDF`, Van der Pol `AUTO`, Oregonator, Prothero–Robinson, 큰 시각/경계 사건) 중 하나 이상에서 기존 코드의 숨은 불일치를 드러낸다.

## R5. 이론적 위험과 반례 지점
1. **고정-`h` 5차 vs 적응 허용오차 vs 강성 차수 저하:** `y' = -y + sin(t) + cos(t)`는 매끄러운 비자율 문제로 `DOPRI5`/`TSIT5`/`RODAS5P`에서 관측 차수 `>= 4.8`이 나와야 한다. 반면 Prothero–Robinson(`lambda in {-10, -100, -1000, -10000}`)은 `|h*lambda| >> 1`에서 Rosenbrock 무대 차수(stage order) `1` 때문에 차수 저하가 발생하므로 매끄러운 수렴표와 반드시 분리 보고한다.
2. **사건(Event) 경계 소유권:** `(t_prev, t_curr]` 반열린 구간 규약, `t0` 초기근 1회 소유, `nextafter(edge, ±inf)`, `t_eval`이 종료 사건 이후를 포함하는 경우의 빈 출력 및 `dense_output` OOB 거절, 동시 사건의 낮은 인덱스 결정론, `~1e15` 큰 시각에서 시간 해상도 한계 진단 실패.
3. **도함수 권한 격리:** `FUNCTION_ONLY`(`forbidden`) 경로에서 `jacobian_evals + jvp_evals + fd_rhs_evals + time_deriv_evals == 0`을 강제한다.
4. **지원 제외 경계:** `LAWSON` 지수적분기/잔차 래퍼에는 스텝 원장이 아직 연결되지 않았으므로 `false_acceptances: null`로 정직하게 기록한다(`0`으로 간주 금지). `NVRTC` 표현식 CPU-only 패리티도 본 노드에서는 CPU 스코프로 한정하며 GPU 실행과 장치는 `S05`에서 별도 검증한다.

## R6. 독립 반증 경로
- `reaction_reference.py`의 희소 행렬 `solve_ivp(Radau/BDF)`와 `step_oracle.py`의 독립 NumPy 스텐실(`brusselator_1d_rhs`, `gray_scott_2d_rhs`, `allen_cahn_2d_rhs`)을 `y0`와 비대칭 난수 섭동 상태(`seed=20261227`) 양쪽에서 비교해 `<= 1e-13` 일치를 확인한다.
- C++ `cohort_cowork_v10p --arm A --case {0..3}` CPU 12셀(`rtol/atol`은 `Q` 참조 `N06`과 독립적인 CPU 허용오차 그리드 또는 오차 기반)의 101시점 궤적을 `Radau`/`BDF` 두 참조와 대조하고 원장을 독립 FP64 재생한다.

## R7. 판별 기준
- 21개 API 조합 + 음성 계약 테스트(`tests/test_v10q_api_contract.py`) 전수 통과.
- 12개 CPU 문제(단 `12_semidiscrete_pdes`는 CPU 스코프로 `NVRTC` CPU 패리티 + `cohort_cpu` 4모델 + `native_cpu_jfnk`로 분리, GPU는 `S05`) 전부 통과 및 `LAWSON` 외 모든 원장 `false_acceptances == 0`, `audited == accepted > 0`.
- 매끄러운 5차 고정-`h` 관측 차수(Python + C++ `weaveode_poly_cpu_backbone_test`) 모두 `>= 4.8`.
- 12개 확인 격자 셀 전부 참조 불일치 `d_l2 <= τ/100`, `d_wrms <= τ/100` 및 CPU 팔 `E_l2 + d_l2 <= τ`, `E_wrms + d_wrms <= τ` 충족.

## R8. 구현 순서
1. `benchmarks/run_shared_numerics.py` 및 `tests/test_shared_numerics.py` 작성 (기존 `N04/` 미수정, HDD 원장 저장, S03 강화 오라클 인자 전달).
2. `run_shared_numerics.py` 실행 및 `pytest tests/test_shared_numerics.py tests/test_v10q_api_contract.py` 실행.
3. 독립 `C9` 감사 -> 결함 수정 -> `S04/NUMERICS.json`, `S04/NODE_CLOSEOUT.json` 마감 및 push.

## R9. 민감도·교란
- `RODAS5P` 비자율 문제에서 `time_deriv` 누락 시 거짓 오류, `Robertson`에서 `atol_vec` vs 스칼라 `atol`, `BDF`의 `strict_bdf_transitions=True`에서 강성 다단 감차(`-2` 이상) 발생 여부를 별도 관측한다.
- 큰 시각(`1e15`), 접선근, 미지원 조합(`rhs_expr + vector atol`, `LAWSON + events/gpu`, `JFNK + time_derivative`)은 보장 범위 밖 실패를 명시한다.

## R10. 구현 계약
- 출력 파일: `research/mosaic_shared_20261230/S04/NUMERICS.json` (원시 원장은 `/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s04/`에 저장하고 SHA-256과 논리 경로 기록).
- 기존 `research/mosaic_v10q_qualification/N04/` 읽기 전용 유지.
- `GPU` 성능·장치·인계 판정은 포함하지 않음(`S05` 담당).
