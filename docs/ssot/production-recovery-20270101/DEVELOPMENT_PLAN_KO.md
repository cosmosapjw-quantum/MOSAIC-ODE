# MOSAIC-ODE · 운영 품질 회복 계획

**2027-01-01 KST · 현재 HOLD · P01과 P02부터 병행.** [기존 종결](../../../research/mosaic_shared_20261230/S10/RELEASE_DECISION.json)을 보존한 별도 12노드 실행안이다. [이번 연구와 실측](../../../research/production_recovery_20270101/README.md), [계산 계약](../../../research/production_recovery_20270101/THEORY_KO.md), [실행 상태](../../../research/production_recovery_20270101/EXECUTION_STATE.json), [인계문](HANDOFF_KO.md)을 함께 읽는다. 이 문서의 계획 수립과 후속 노드의 달성은 구별한다. 기존 SSOT·M10·Q·S 노드, 잠금 파일과 발표 권한은 바꾸지 않는다.

현재 병목은 첫 호출의 장치 준비와 잔여 적분 모두에 있다. 정책을 훈련하기 전에 거짓 양성을 차단하고 개선 CPU를 고정한다. 가장 빠른 실용적 결론은 CPU 범위의 독립 재현과 복구 가능성이다. 단일 IVP 순가속을 포함한 원래 제품 목표는 계속 검증한다.

## 의존관계

[DAG.json](DAG.json)이 모든 직접 의존성을 명시한다. 그림은 이행 간선을 생략했다. 점선은 성공 여부와 관계없이 최종 상태를 읽는 관계다.

```mermaid
flowchart TD
  P01["P01 후보 고정"] --> P03["P03 CPU 수치"]
  P02["P02 독립 판정"] --> P03
  P01 --> P05["P05 CUDA 수치"]
  P02 --> P05
  P03 --> P04["P04 외부 비교"]
  P03 --> P06["P06 전환과 비용"]
  P05 --> P06
  P03 --> P07["P07 시계 대조"]
  P03 --> P11["P11 배포 복구"]
  P06 --> P08["P08 교정과 보류"]
  P07 --> P08
  P08 --> P09["P09 정책 동결"]
  P09 --> P10["P10 독립 확인"]
  P04 -.-> P12["P12 최종 심사"]
  P10 -.-> P12
  P11 -.-> P12
```

| ID | 담당 | 필요한 선행 | 종전 근거 | 산출물 |
|---|---|---|---|---|
| [P01](#p01) 후보의 출처와 지원 범위 | build | 기준 SHA | S01, S10 | `CANDIDATE.json` |
| [P02](#p02) 독립 판정기와 원장 결속 | audit | 기준 SHA | S03, S09, S10 | `ATTEST.json` |
| [P03](#p03) 강화된 CPU와 API의 수치 인증 | numerics | P01, P02 | S03, S04 | `CPU.json` |
| [P04](#p04) 외부 솔버의 동일 오차 대조 | comparators | P03 | S08 | `EXTERNAL.json` |
| [P05](#p05) 장치 수치성과 분할 피벗 검증 | cuda | P01, P02 | S05 | `DEVICE.json` |
| [P06](#p06) 공개 경로의 선택·이력·초기화 비용 | runtime | P03, P05 | S05, S06 | `ROUTING.json` |
| [P07](#p07) 공유 호스트의 시계와 기권 대조 | measurement | P03 | S02 | `CLOCK.json` |
| [P08](#p08) 교정과 시간 보류에서 비용 판정 | calibration | P02, P03, P05, P06, P07 | S06 | `COST.json` |
| [P09](#p09) 모듈 상호작용과 자동 선택 동결 | policy | P02, P03, P05, P06, P08 | S07 | `POLICY.json` |
| [P10](#p10) 최초 단일 IVP 확인과 교란 검사 | confirmation | P02, P03, P05, P06, P07, P08, P09 | S09 | `CAMPAIGN.json` |
| [P11](#p11) 설치·호환성과 복구 리허설 | packaging | P01, P02, P03 | S01, S10 | `PACKAGE.json` |
| [P12](#p12) 독립 재현과 최종 판정 | independent | P01–P11 종결 | S10 | `DECISION.json` |

## 병행 규칙과 재개

- 공용 Linux 호스트를 허용한다. clean room, 유휴 GPU, 전용 호스트, 새 clone, clean Git 상태를 요구하지 않는다. S01 작업자의 변경·AGENTS.md·세션·캐시를 보존한다. 충돌하는 소스·출력만 별도 경로에 둔다. 타 작업 중단, 장치 리셋·클럭 변경, 부하 표본 선별 금지. 집계 부하, 클럭, 메모리와 시간대를 남긴다.
- 시작 시 `git research status` 및 예상 최대 쓰기량으로 저장소 정책 확인. 200 GB 여유 목표를 훼손하는 새 대용량 산출물은 HDD로 보낸다. 자원 부족이면 해당 단위만 유예하고 독립 경로를 진행한다. 이 프로젝트 안에서는 타이밍 쌍이 서로 겹치지 않게 한다. 시간 한도와 seed를 미리 기록하고 같은 조건의 진단 재시도는 1회, 확인 쌍 대체는 0회다.
- 분기 간 변경을 통째로 합치지 않는다. P01의 선별 패치로 코드가 바뀔 때 기존 증거는 입력 파일, 빌드·참조·장치·통계 및 호출 경로 일치가 입증된 항목만 재사용한다. P02는 양성·음성 fixture로 먼저 검증하고 실험 결과의 사후 심사는 P12에서 수행한다. P07은 P06과 병행 가능하다. **P08 직전** P07의 B 기권 코드·경로·바이너리가 P06과 다르면 P07 대조를 갱신한다. P11 CPU 패키징은 병행하되 **P12 직전** P09의 최종 정책·동반물·wheel에 P11의 검증을 다시 결속한다. 재검증에 실패하면 해당 범위는 미검증이다.
- 예정 단계마다 질문·근거·정의·경쟁가설·유도·독립 반례·판별 계산·판정·교란·구현 계약을 R1–R10에 남긴다. 이어 재현·최소 실패·계약·구현·회귀·과학 대조·비용·복구·독립 심사·판정을 C1–C10에 남긴다. 이전 증거는 출처와 재사용 가능한 이유를 기록한다. HIC는 목표·권한·문제군·지표 변경처럼 과학적 판단이 갈릴 때만 쓴다.
- 노드마다 `research/production_recovery_20270101/Pxx/` 아래 지정 JSON과 `NODE_CLOSEOUT.json`을 작성한다. 출력은 id, status와 측정 본문을 포함한다. 영수증에는 id, status, source_commit, source_tree, output_sha256, inputs(이름→SHA-256), commands(배열), environment(객체), failures(배열), independent_review(별도 검토 기록 경로)를 넣는다. 각 직접 선행 ID를 inputs의 키로 넣어 그 영수증 SHA-256에 결속한다. P12의 blocked 선행은 검증기의 input_digest(row)로 사유까지 묶는다. 상류 영수증을 교체하면 영향받는 하류를 재검증하고 새 영수증을 발행한다. 원본은 HDD, Git에는 해시·위치·재생 명령을 둔다. 원격 SHA와 tree, 로컬 복구용 최신 ZIP의 무결성을 확인한다.
- `EXECUTION_STATE.json`의 행은 status, reason, receipt_sha256으로 구성한다. pending → running → achieved / qualified_limited / refuted_within_scope가 완료 경로다. 완료 시 영수증 파일의 SHA-256을 기록한다. 미완료면 해시는 null이다. 영구적 선행 실패나 입력 불가만 blocked와 구체적 reason으로 종결한다. 그 외 reason은 null이다. 검증기의 pending_with_failed_inputs를 확인해 차단을 전파한다. 잠시 바쁜 GPU는 pending을 유지한다. P12는 전부 종결되면 시작하며 blocked로 남길 수 없다.
- P12의 achieved는 심사 절차 완료를 뜻한다. 현 구조 검증기는 HOLD만 허용한다. 신규 과학 판정기와 별도 독립 승인 전까지 launch·release 권한이 없다. 후보 평가가 성공해도 태그, 배포, 병합은 범위 밖이다.

## 실행 명령과 비교 조건

### A · 기존 전체 CPU 검사

이미 호환되는 빌드가 있으면 재사용한다. 다음은 작업 중인 빌드 경로를 다른 작업자가 쓰지 않을 때의 CI 명령이다. 충돌 시 전용 빌드 경로와 해당 경로를 참조하는 시험을 함께 조정하고 누락을 검사한다.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B setup.py build_ext --inplace
cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release
cmake --build build-verify --parallel 2
cmake --build build-verify --target mosaic_cohort_cowork_v10p --parallel 2
python -B -m pytest -p no:cacheprovider -q
ctest --test-dir build-verify --output-on-failure
python -B harness/tools/validate_harness.py
python -B tools/validate_mosaic_v10q.py
python -B tools/validate_mosaic_shared.py --self-test
git diff --check
```

### B · 기존 특정 경로 및 계획 검사

```bash
python -B tools/validate_production_recovery.py
python -B -m pytest -q -p no:cacheprovider tests/test_recovery_*.py tests/test_shared_cost_runner.py tests/test_shared_release.py
python -B -m benchmarks.recovery_experiment
```

CI와 같은 Python 환경 및 SciPy LAPACK DGBTRF/DGBTRS/DGBCON이 필요하다. 네이티브 두 시험은 A의 실행기가 빠지면 skip된다. 생략한 시험을 성공으로 세지 않는다. [실측 재생 절차](../../../research/production_recovery_20270101/README.md)를 따른다.

### C · 기존 S06 계측기의 교정 전용 호출

P08의 전제가 채워진 경우에만 별도 증거 위치를 지정한다. 아래 명령은 진단 원자료를 만든다. 계획에서 ‘신규’라고 한 실행기와 과학 판정기는 해당 노드에서 구현한다. 진단 출력만으로 P08 달성이나 P10 시작을 결정하지 않는다.

```bash
python -B -m benchmarks.run_shared_cost --binary "$COHORT" --cuda-lib "$COMPANION" \
  --raw-dir "$NEW_RAW" --out "$NEW_SUMMARY" --reps 3 --use-ctxc
```

`NEW_RAW`와 `NEW_SUMMARY`는 새 경로이며 원본 연구·문서·참조 트리 밖에 둔다. 사전 등록된 모드별 강제 측정은 비용 모형의 입력이다. 강제 실행으로 자동 선택 점수를 얻지 않는다. 교정에서 얻은 경로별 예측 상한과 별도 검증 자료로 **사전 지정한 무강제 보류 실행**까지 교차한다. P06이 전부 기권하면 외부에서 주입한 수치로 대체하지 않고 P08을 기각한다. P09에서 조합까지 포함해 같은 자동 선택을 다시 확인한다. 현재 순차로 생성되는 두 블록은 사전 고정한 독립 시간대의 증거가 부족하다. P08에서 freeze 파일과 교정 입력 해시를 저장·검증한 뒤 다른 예약 시간대에 재개하는 기능을 구현한다.

### D · 초기화 및 비용 하한

솔버 구성 전부터 호스트 출력·동기화·정리 완료까지의 경과시간을 잰다. 로딩, 첫 CUDA 접근, JIT, 그래프, 전송, 선택, 학습, 실패·폐기, 복귀, 검증, 미귀속 비용까지 포함한다. 운영에 필요한 검사는 주 시계에 둔다. 별도 원장 재생비와 프로세스 수명도 공개한다. cold는 최초 단일 IVP다. 상주 서비스, 이전 초기화, 복수 IVP, warm 결과는 별도 표다. 원래 12셀 밖의 4096 이상 공간격자는 별도 사전등록 실험으로만 남긴다. 잔여비가 예산을 넘으면 초기화 절감 단독 가설을 해당 표본에서 기각한다.

### E · 달성 오차

[동결 규약](../mosaic-shared-20261230/DEVELOPMENT_PLAN_KO.md)의 부호·경계·IC·변수 순서와 두 지표를 유지한다. 확인은 Brusselator 512/2048, Gray–Scott 2048, 주기 Allen–Cahn 4096이며 구간은 각각 [0,10], [0,100], [0,10]이다. 교정 차원은 각각 256/1024, 512, 1024다. 목표 τ는 10⁻⁴,10⁻⁶,10⁻⁸이다. Radau/BDF는 rtol=10⁻¹², atol=10⁻¹⁴로 101시점을 제공한다. 두 팔과 두 참조의 초기값·호스트 출력 배열·해시를 검증한다.

전역 상대 L2와 성분별 `max(1,max_t|R_j|)`로 정규화한 시각별 RMS의 최댓값 각각에서 두 오차를 a,c, 참조 차를 d라 한다. `d≤τ/100`, `max(a,c)+d≤τ`, `min(a,c)−d>0`, `(max(a,c)+d)/(min(a,c)−d)≤1.25`를 모두 요구한다. 오차 수락은 원식 FP64로 하고 저정밀·학습은 제안에 한정한다.

### F · 순가속 통계

12셀 각각에서 15쌍의 log(A/B) 평균을 얻고 셀 등가중 평균을 지수화한다. PCG64 20261214로 셀 안 완전한 쌍 15개를 10,000회 복원추출한다. 선형 보간 2.5%와 97.5%를 쓴다. cold 전체 하한 >1, 세 모델 각각 점추정 ≥1을 반올림 전에 검사한다. 전체 로그 하한은 b를 엄격히 초과해야 한다. 시간대마다 모든 셀의 5쌍을 같이 움직이는 3³=27개 순서 있는 재표본의 로그 2.5% 값 >0, AB와 BA 로그 이득 각각 >0을 추가로 요구한다. 시간대 하나씩 제외한 결과도 공개한다. 시간대 3개의 민감도 결과를 일반적인 모집단 신뢰 보장으로 확대하지 않는다.

## 노드별 작업

<a id="p01"></a>

### P01 · 후보의 출처와 지원 범위

**입력**  기준 db020119, 이 연구 분기의 인계 SHA, PCR 실험 fcb714a3의 변경 목록, Q의 105개 해시, 기존 S01 wheel

**구현 위치**  CMakeLists.txt, setup.py, scripts/verify_preproduct.sh, cpp/cowork/, src/mosaic_ode/

세 트리의 API·메서드·컴파일 옵션·ABI·커널 차이를 파일별로 매핑한다. 수락 기준과 기능을 유지하는 개선 A를 고정하고 후보 패치만 선별한다. 필수 CPU 프로필과 별도 companion 프로필의 지원 OS·Python·SM·권한·오류 계약과 이전 wheel 복귀점을 먼저 기록한다. 배포물의 실사용 경로가 계측 실행기와 같은지 추적한다.

**검증**  git diff --name-status db020119 fcb714a3, cmake 및 전체 CPU 회귀(아래 A). 타 브랜치가 없으면 명시 ref를 fetch한다. 필수 파일 한 개 변경과 무관한 dirty 파일을 대조한다.

**수락**  입력·산출물 SHA와 재현 명령 100% 대응, CPU 필수 실패 0, Q 105 및 이전 실행 원장 불변. 사전 빌드 동반 라이브러리의 자격 승계 0.

**실패와 재개**  충돌 파일만 분리한다. ABI 불일치는 해당 프로필 제외와 원인 기록 후 재빌드 1회. 빌드 불가면 하위 실행 차단.

**자원**  빌드 2스레드 이하, 공용 캐시 재사용

**결과**  `research/production_recovery_20270101/P01/CANDIDATE.json`

<a id="p02"></a>

### P02 · 독립 판정기와 원장 결속

**입력**  이전 HOLD, COST, 새 PROBE와 합성 반례. 원본 Q 누락 29,900행은 null

**구현 위치**  benchmarks/step_oracle.py, tools/validate_mosaic_shared.py, 신규 tools/replay_recovery_evidence.py

별도 읽기 전용 판정기를 작성한다. 선언 JSON 대신 원본 파일을 열어 tree·바이너리·참조·출력·워크카운터·승인 ID를 연결한다. 101개 출력은 클립된 끝점 또는 해당 스텝의 dense 계수로 재구성한다. 시간 실행에는 원장과 대조 가능한 경량 스텝 지문을 포함하고 비용을 지불한다. 확인 통계와 패키지 복구는 독립 구현으로 재계산한다.

**검증**  B 검사에 더해 미세한 내부 스텝 변경, 중복 ID·JSON 키, NaN, 다른 장치, 복제 fold, 내부 폴백, 잘못된 분모, 패키지 자기증명 및 S06 실패 후 확인 실행을 주입한다. 전체 양성 합성 자료 하나와 실제 HOLD를 대조한다.

**수락**  변조 검출 100%, 정상 오탐 0, accepted=audited=unique>0, 순서 동일, 오수락·권한 위반 0. 독립 재생 영수증과 패키지 원본의 발행자·해시 분리. 합성 결과 발급 0.

**실패와 재개**  누락·미측정은 미검증으로 유지한다. 최소 입력을 보존하고 검사기 수정 후 전체 반례군 1회 재생. 미해소 시 승격 불가.

**자원**  CPU 1스레드, 원장별 순차 읽기

**결과**  `research/production_recovery_20270101/P02/ATTEST.json`

<a id="p03"></a>

### P03 · 강화된 CPU와 API의 수치 인증

**입력**  후보 A, 동일 해시인 Radau·BDF 참조, S04 CPU 시험군, 원식 허용 기준 E

**구현 위치**  benchmarks/reaction_reference.py, benchmarks/step_oracle.py, benchmarks/qualification.py, cpp/cowork/integrated_driver.cpp

선택기·적분기·콜백·선형계 시간을 구분한다. 3회 경로 선택 후 오차만 보고 허용오차를 최대 6회씩 10배 축소한다. 강성·비강성·고진동·선언 범위의 분기 추적과 거부·복구를 재생한다. 미지원 DAE, 잘못된 길이, 사건, 비유한 RHS, 무권한 FD/JVP와 rollback을 음성군에 둔다.

**검증**  A, B 및 tests/test_shared_numerics.py. 해석해 h/2 수렴표와 강성 극한을 분리하고 각 셀 101시점, 수락·거절·폐기, 잔차와 원장 일치를 검산한다.

**수락**  필수 CPU 12/12와 API 계약 전수, 매끄러운 5차 p≥4.8, d≤τ/100, 두 오차 상한 통과, 오수락·권한 위반 0. 비교 후보가 있으면 E의 하한·비율도 적용한다.

**실패와 재개**  최초 실패 시점·계수·도함수를 격리한다. 수정 후 영향받은 전 셀을 다시 시험한다. 유리한 이전 A로 복귀해 비교하지 않는다.

**자원**  CPU 1스레드, 기존 참조 동일성 확인 후 재사용

**결과**  `research/production_recovery_20270101/P03/CPU.json`

<a id="p04"></a>

### P04 · 외부 솔버의 동일 오차 대조

**입력**  S08의 matched 3, unmatched 31, unavailable 36, timeout 2와 P03의 고정 A

**구현 위치**  benchmarks/run_shared_external.py, benchmarks/qualification.py, 신규 외부 어댑터 시험

CVODE, SciPy Radau·DOP853, Hairer RADAU5, Diffsol, VigilODE 각각의 호출·바인딩·라이선스·도함수 권한·버전·선형계 설정을 확정한다. 미구현 어댑터와 실제 미설치를 따로 진단한다. 오차만으로 tol을 결정하고 2개 타임아웃은 마지막 정상 지점과 비용을 보존한다.

**검증**  6×4×3 키와 101개 출력, 두 지표 E, 동일 호스트 15쌍. 정책 학습에 결과를 공급하지 않는다. 경로별 작은 해석해·비정상 종료·잘못된 반환 코드 대조를 추가한다.

**수락**  72개 상태와 원시 로그 전수 일치. 필수 비교군 누락 0을 목표로 하되 허가 불가 등의 사유를 확인한 완전 조사도 기록 요건은 충족한다. 매칭·완전한 15쌍을 모두 갖춘 키만 속도비 허용.

**실패와 재개**  미가용·불일치·실패 분모 유지, 포괄 우월성 금지. 필수 계약 자체가 빠지면 제한 판정한다. GPU 경로는 계속한다.

**자원**  CPU 1스레드, 팔당 120초

**결과**  `research/production_recovery_20270101/P04/EXTERNAL.json`

<a id="p05"></a>

### P05 · 장치 수치성과 분할 피벗 검증

**입력**  P01 동반 라이브러리, S05 장치 시험, R5–R7, fcb714a3의 Block-CR/Warp-PCR 구현 차이

**구현 위치**  benchmarks/recovery_schur.py, benchmarks/recovery_experiment.py, benchmarks/cohort_cowork_v10p.cpp, CUDA 빌드 타깃

기준 PCR과 후보를 먼저 동일 W로 교차한다. 채택할 경우 다중 CTA에서 내부 피벗 대역 LU 및 네 계면 열을 병렬 분해하고, 인접 계면 결합까지 풀어 역대입한다. 시도 내 8개 RHS에서만 재사용한다. 잔차·피벗·비유한·조건수 이상이면 원 체크포인트에서 전역 CPU 재개한다. D4는 경계·IC 불변성 증명 시만 허용한다.

**검증**  B 및 필수 장치 시험, sanitizer, 비정렬 길이 31/32/33·127/128/129, 비가환 계수, t=0,±2⁻⁴⁰ 특이군, 고의 손상, h 또는 J 변화. 블록 수·공유 메모리·동기화·작업공간·왕복 바이트 측정. CUDA를 추가하면 변경 경로 전수 재검증.

**수락**  각 원식 η∞≤10⁻¹¹, 안정 시험군 단계·상태 Δ∞≤10⁻¹¹, 12/12 장치 E, 미검출 오류 0. 실패 복구는 장치 성공에서 제외. 신형 분할 미달 시 검증한 기존 경로만 유지한다.

**실패와 재개**  최소 W와 스텝을 보존하고 실패 후보 제외. 기존 장치 경로도 미달 시 P06과 장치 가속을 차단한다. 큰 격자 결과로 원 12셀을 교체하지 않는다.

**자원**  GPU 1프로세스, 사용 가능 VRAM 내에서만

**결과**  `research/production_recovery_20270101/P05/DEVICE.json`

<a id="p06"></a>

### P06 · 공개 경로의 선택·이력·초기화 비용

**입력**  P03·P05 대상, 진단 PROBE, R9, CPU 전용 기권과 실제 장치 인계

**구현 위치**  cpp/cowork/integrated_driver.cpp, cpp/cowork/companion_loader.cpp, include/mosaic_ode/companion_loader.hpp, benchmarks/cohort_cowork_v10p.cpp

공개 진입점의 capability 덮어쓰기와 고정 CPU 하한 5 ms 및 GPU 상한 8 ms을 추적해 제거한다. 불명확하면 동적 로딩 전 기권하고 CPU 경로의 복사와 제어비를 측정한다. AOT 대상 SM, 크기별 지연 할당, 중복 동기화 제거를 단독 절제한다. 실제 인계에는 t,y,h,출력 인덱스와 PI 오차·거절 이력을 전달한다. 중첩은 전체 임계경로를 직접 잰다.

**검증**  실제 제품과 측정기 양쪽에서 예산 ±1 ns, 무권한, 라이브러리 부재, suffix 오류, CPU 선완료, stale 캐시 및 재시작 대비 연속 제어를 시험한다. V 기권은 A와 별도 측정한다. PROBE와 강제 플래그는 적격 집계에서 배제한다.

**수락**  미지 비용과 무권한 진입 0, 이력·원장·작업량 결속, 실패 시 중복 수락 0. B 하한 비교식은 R9. 이 노드는 경로·비용 산정의 정확성만 판정한다. 기권만 가능해도 기록하고 속도 평가는 P08에서 한다.

**실패와 재개**  실패한 경로를 끄고 CPU로 회복한다. 비용 상한 부재를 임의 상수로 메우지 않는다. 재진입 시험 1회 뒤 결론을 기록한다.

**자원**  공유 CPU 1, GPU 1, 최초 프로세스 기준

**결과**  `research/production_recovery_20270101/P06/ROUTING.json`

<a id="p07"></a>

### P07 · 공유 호스트의 시계와 기권 대조

**입력**  고정 A와 B 기권 경로, 호스트·드라이버·부하 범위, 사전 seed와 3개 시간대

**구현 위치**  benchmarks/shared_probe.py, tests/test_shared_probe.py, benchmarks/qualification.py

각 시간대 A/A와 A/B기권을 각각 4블록 이상 계획한다. 한 블록은 AB·BA 인접 쌍이며 첫 순서를 PCG64로 고정한다. 시작·종료 부하 및 메모리, solver·process 시계, 블록 상관을 기록한다. B 변경 시 대조를 갱신한다.

**검증**  대조 로그비의 블록 95% 구간 [l,u]와 b=max(|l|,|u|), 순서별 결과, 시간대 하나 제외 표를 작성한다. A/A 궤적·수락 ID·해시와 기권 시 GPU 호출 0을 검산한다.

**수락**  동일 입력 A/A 완전 일치, 비율 구간에 1 포함, 유효 블록 누락 0. 효과가 순서나 시간대 하나에 의존하면 P10에 적용할 근거 불충분.

**실패와 재개**  혼잡 표본을 제거하지 않는다. 실패 블록을 보존하고 계측비만 분해한다. 새로운 시계의 독립 대조 없이 확인 단계로 넘어가지 않는다.

**자원**  CPU 1, 성능 측정은 같은 프로젝트 안에서 한 팔씩

**결과**  `research/production_recovery_20270101/P07/CLOCK.json`

<a id="p08"></a>

### P08 · 교정과 시간 보류에서 비용 판정

**입력**  교정 전용 4×3, 두 시간 구간, 고정 개선 CPU, P06 경로, 교정 참조 8개, 기존 S06 해시

**구현 위치**  benchmarks/run_shared_cost.py, benchmarks/recovery_loco.py, benchmarks/replay_shared_cost.py, 신규 독립 어댑터

교정과 뒤 시간 보류에 A·serial·overlap 각 3회 이상으로 108+108회 이상 측정한다. V 기권 별도. 첫 구간에서만 같은 방법·경로의 셀별 극값을 학습하고 자기 셀을 뺀 예측과 해시를 보류 전 동결한다. 모든 반복을 원장에 연결하고 조건부 피복과 기권 분모를 공개한다.

**검증**  C 진단 후 P02 재생기와 별도 교차검산. 직렬은 max(max Tserial,Ihi+Ghi+Dhi), 중첩은 max Toverlap. 각 비용과 셀 제외 95% 예측의 벽시계·해당 직렬 성분합 상한을 각각 0.8 min A 및 0.8 A예측하한과 비교한다.

**수락**  모든 과학·경로 기준과 양의 예측하한, 교정·보류 동일 셀·동일 경로 ≥1개 통과, 실제 장치 작업, 중첩은 지연 없는 자연 인계 필수. 훈련 불능·비적격은 기권한다. 진단 JSON만으로 달성 불가.

**실패와 재개**  0개이면 범위 내 기각, 누락은 차단. P09·P10은 blocked, 확인 프로세스 0. 어떤 경우에도 P04·P11 및 최종 검토를 중단하지 않는다.

**자원**  CPU 1, GPU 1, 팔당 120초, 새 출력 경로

**결과**  `research/production_recovery_20270101/P08/COST.json`

<a id="p09"></a>

### P09 · 모듈 상호작용과 자동 선택 동결

**입력**  P08의 적격 후보와 P03 기준, 원 B/W/E/T/H/M/G/A 16조합과 7개 상호작용, 교정 데이터만

**구현 위치**  benchmarks/run_v10q_factorial.py, 신규 benchmarks/run_shared_factorial.py, 공개 C ABI 및 Python 경로

조합당 5회 이상 측정하고 log(Tij T0/(Ti Tj))와 블록 불확실성, 분기·폐기·학습·복귀 비용을 남긴다. fold 추적과 단순 seed 성공을 분리한다. 메모리·캐시 노후·권한·장치 오류를 프로세스 내 주입한다.

**검증**  강제 플래그 없는 공개 API와 동일 바이너리에서 입력, 선택기, 통계 코드, 동반물, 허용오차, 정책, 인계 경계를 해시로 동결한다. 미리 등록한 선택만 제거·유지하고 비용·정확도 재대조를 실시한다.

**수락**  ≥80개 유효 실행, 상호작용 7개 부호 또는 미식별 근거, 주입 4종 안전, 무권한·중복·오수락 0. 정책이 적격 경로를 자동 선택하고 P08과 동일한 비용 범위임을 입증한다.

**실패와 재개**  한 항목이라도 달라지면 정책 동결을 거절한다. P10 시작 금지. 확인 자료를 보고 재학습하지 않는다.

**자원**  교정 전용 CPU 1, 공유 GPU 1

**결과**  `research/production_recovery_20270101/P09/POLICY.json`

<a id="p10"></a>

### P10 · 최초 단일 IVP 확인과 교란 검사

**입력**  서명된 P08·P09 원자료 재생 결과와 공통 입력 해시, P07의 b, 별도 확인 12셀

**구현 위치**  신규 benchmarks/run_shared_confirmation.py, benchmarks/qualification.py, 독립 통계 재생기

실행 전 입력 불일치·재사용 PID/캐시·중복 셀·페어 누락 거절 시험을 수행한다. 셀마다 cold 15쌍과 별도 warm 15쌍, 시간대 3×5쌍으로 배정한다. 0부터 짝수 AB·홀수 BA, 층별 셀 순서만 사전 무작위화한다. 매 cold 팔은 새 프로세스·자체 빈 JIT 경로, warm은 3회 예열 후 수치·학습 상태를 초기화한다.

**검증**  E 및 F 전수 검산, 두 팔 종료 후 원장을 재생한다. 배치·벡터화한 복수 IVP 사용 0. 실패·폐기·기권·부하·준비 시간과 실제 GPU 진입 횟수를 팔별로 기록한다.

**수락**  cold 180/180과 360개 고유 프로세스, warm 180/180, 실제 GPU warm B 180 및 cold B>0. 전 셀 E, F 전체와 모델·시간대·순서 문턱을 모두 통과해야 한다.

**실패와 재개**  대체와 사후 선택 0. 필수 측정 누락은 blocked, 완전 자료 효과 미달은 refuted_within_scope, 교란은 qualified_limited. 이미 본 확인 데이터를 다시 교정하지 않는다.

**자원**  전체 7200초, 팔당 120초, 한 팔씩

**결과**  `research/production_recovery_20270101/P10/CAMPAIGN.json`

<a id="p11"></a>

### P11 · 설치·호환성과 복구 리허설

**입력**  P03 CPU 후보와 S01 복귀 wheel, 지원표, 의존성·라이선스·ABI 목록. 장치판에는 같은 대상 P05와 최종 동반물이 추가로 필요하다.

**구현 위치**  setup.py, CMakeLists.txt, src/mosaic_ode/, README.md, 신규 배포물 검사

같은 source tree에서 wheel과 sdist를 빌드하고 소스 경로 밖에 설치해 공개 API·심볼·예제·업그레이드·롤백을 시험한다. 선택 .so 이동·누락·버전 충돌 시 안전 기권과 명시 오류를 검산한다. CPU 결과를 먼저 보존하고 이후 변경분이 있으면 해당 프로필을 다시 검증한다.

**검증**  A 및 설치 대상에서 import 경로·모듈 해시 검사, sdist 재빌드와 ABI 호출, 지원 Python 조합 전수. 장치판은 필수 CUDA·sanitizer를 실제 배포물과 연결한다. 재현 차이는 파일별로 해명한다.

**수락**  CPU 설치·ABI·복구 모두 성공하고 필수 기록 누락 0. GPU 미확보는 해당 프로필 미검증으로 남긴다. 전체 후보에는 동일한 최종 바이트로 장치 프로필도 필수다.

**실패와 재개**  불명확한 파일과 첫 실패 명령 보존, 이전 wheel 복구 후 재검증 1회. CPU 단독 성공은 자동 RC가 아니다.

**자원**  CPU 빌드 병렬도 2 이내, 선택 장치는 순차

**결과**  `research/production_recovery_20270101/P11/PACKAGE.json`

<a id="p12"></a>

### P12 · 독립 재현과 최종 판정

**입력**  전 노드의 종결 상태, 최초 실패, 후보와 선행 빌드 사이의 변경 목록, 패키지·복귀 영수증

**구현 위치**  tools/validate_production_recovery.py, 신규 과학 판정기, P01–P11 원본과 배포 파일

원 구현과 다른 검토자가 원본에서 주장과 통계를 재현한다. 실행 의미가 바뀐 선행 결과는 무효화하고 대체 근거가 없으면 HOLD로 종결한다. 범위별 지원·제외·재개 조건·위험을 명시한다.

**검증**  동일 artifact의 전체 pytest·CTest, 수치·장치·통계·실패 입력, 설치·이전 wheel 복귀를 독립 재생한다. 선언만 채운 가짜 출시와 자기검증을 거절한다.

**수락**  전부 achieved, 완전한 최종 프로필, 원자료 재현 및 독립 심사를 모두 갖춰야 production 후보 심사 가능. 제한 RC는 P01·02·03·11과 별도 서면 범위, GPU 단독은 P05까지 요구한다. 자동 승격 0.

**실패와 재개**  실패·미검증을 포함해 HOLD로도 종결한다. 다음 근거와 책임 경로를 지목하고 새 노드를 만들지 않는다. 병합·태그·게시 없음.

**자원**  독립 검토자, 순차 재생 및 별도 복구 경로

**결과**  `research/production_recovery_20270101/P12/DECISION.json`
