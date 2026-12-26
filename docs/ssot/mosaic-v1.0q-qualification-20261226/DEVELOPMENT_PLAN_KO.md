# MOSAIC-ODE의 production 자격 회복 계획

**현재 판정은 HOLD다.** [실측·재심사](../../../research/mosaic_v10q_qualification/RELEASE_REVIEW_KO.md)에서 확인한 결함을 해결하기 위한 별도 계획이다. 기존 v1.0, v1.0r, v1.0p의 동결 계획과 실험 결과는 유지한다. 10개 노드 모두 미실행이다. 첫 노드만 착수 가능하다. [기계 원본](DAG.json) · [실행 원장](../../../research/mosaic_v10q_qualification/EXECUTION_STATE.json) · [로컬 인계문](HANDOFF_KO.md)

## 무엇이 출시를 막는가

오수락을 세지 않은 채 0을 보고할 수 있었고 기존 비용식은 GPU를 한 번도 선택할 수 없었다. 기기 독점만으로는 두 문제가 해결되지 않는다. 정확한 수락 증거와 비용을 측정할 수 있는 실행 경로를 먼저 만든다. 단일 ODE, FP64 원식 검증, 도함수 권한, 실제 GPU 연산, 단일 IVP의 cold 순가속을 지킨다. 정규 질량행렬은 실험, DAE는 연구 범위다.

```mermaid
flowchart TD
  A["01 빌드 기준"] --> B["02 API·이벤트"]
  A --> C["03 독립 스텝 검증"]
  B --> D["04 수렴·배터리"]
  C --> D
  B --> E["05 장치 검증"]
  C --> E
  C --> F["06 비용 교정"]
  E --> F
  D --> G["07 정책 동결"]
  E --> G
  F --> G
  G --> H["08 외부 비교"]
  D --> H
  G --> I["09 정식 확인"]
  D --> I
  E --> I
  H -.-> J["10 최종 판정"]
  I -.-> J
```

실선은 기술 결과가 필요한 간선이다. 마지막 노드는 앞선 아홉 판정 전부를 읽는다. 그림에는 최종 두 경로만 점선으로 보였다. 02와 03, 04와 05, 08과 09는 논리적으로 병행 가능하다. 전용 호스트 시간 측정에는 다른 작업을 섞지 않는다. 최종 정책을 동결하기 전에는 확인 자료를 비용 교정에 다시 쓰지 않는다.

## 운용과 판정

- 완료 결과가 achieved이고 명시한 포트·산출물·검사 근거가 있어야 기술 입력으로 사용한다. 흐름은 planned → ready → running → completed 또는 blocked다. 한도 초과·미설치·수치 실패·이론 반례를 구분한다. 실행 불가능한 후속 노드는 선행 차단 원인과 재개 조건을 남긴다. 모든 결과가 종결 또는 차단으로 기록되면 10은 부정 판정을 내릴 수 있다.
- 새 결과는 각 노드 기록 경로 안에 둔다. NODE_CLOSEOUT.json에 노드 ID, outcome, source commit/tree, 입력과 산출물 SHA-256, 명령·실행시간·환경, 재현 실패와 독립 검토를 남긴다. 오직 원본 실행 원장에서 진행 상태를 바꾼다. 각 노드가 시작되기 전 차원·attempt·반복·RAM·VRAM·디스크·시간 한도를 확정한다. 아래 한도는 착수 설계이며 호스트 자원과 사용자 예산을 초과할 수 없다. cold 확인의 기존 한도는 고정이다.
- [검증 프로토콜](../mosaic-v1.0-prod-20261214/VALIDATION_PROTOCOL.md) §3–4, [공통 규약](../mosaic-v1.0-prod-20261214/COMMON_CONTRACTS.md), [이론 검산](../../../research/mosaic_v10q_qualification/THEORY_KO.md)이 기준이다. 동일 입력 무변경 재시도는 한 번까지, 실질 변경은 영향받은 검사만 반복한다. 새로운 노드를 자동 생성하지 않는다.

## 노드별 실행 계약

### M10Q-N01 · 릴리스 후보와 실제 실행 범위 확정

기존 CPU CI와 GPU 의존 검사를 분리한 상태에서 출발한다. 테스트가 읽은 보존 JSON, 새 계산, 실제 장치 실행을 각각 센다. CMake의 EXCLUDE_FROM_ALL 대상도 명시적으로 빌드한다.

- **선행 결과**  동결 원장 세 개와 이번 재심사
- **작업 위치**  CMakeLists.txt · setup.py · scripts/verify_preproduct.sh · .github/workflows/ci.yml
- **구현과 실험**  두 Python 버전의 깨끗한 환경에서 확장과 wheel을 만들고 소스 외부에서 import한다. CPU용 CTest, Python, 세 동결 그래프 검사를 실행한다. 빌드 ID에 commit, tree, 컴파일러와 옵션, SO·wheel·dependency 해시, 장치와 드라이버를 기록한다. 네이티브 라이브러리 미설치와 잘못된 ABI를 별도로 시험한다.
- **통과 기준과 증거**  Python 3.11·3.13 CPU job 모두 성공, CTest 실패 0, CPU에서 허용한 live CUDA 제외 외 누락 0. GPU 필수 모드는 산출물 제거 시 명시적으로 실패. 읽기 전용 v1.0·r·p 원장 변경 0. BUILD.json과 실행별 명령·로그를 제출한다.
- **미달 시 조치**  컴파일·fixture·환경 실패를 분리하고 해당 항목만 수리한다. 현재 소스의 실제 배터리가 통과했다고 기록하지 않는다.
- **자원**  CPU, 동시 빌드 2개 이하, 첫 점검 900 s
- **출력**  `build_identity` · `research/mosaic_v10q_qualification/N01/`

### M10Q-N02 · 전진 IVP 공개 인터페이스와 이벤트

반환 표본이 확정된 적분 구간에만 속하고 요청한 제약이 실제 스텝에 전달되는지 확인한다. 명시적 거절도 지원표에 포함한다.

- **선행 결과**  M10Q-N01 / build_identity
- **작업 위치**  src/mosaic_ode/api.py · cpp/python_module.cpp · cpp/integrators/poly_session.cpp
- **구현과 실험**  7개 방법과 callable·AST·내장 경로의 허용 조합표를 만든다. t0, 정확한 스텝 끝, 양옆 nextafter, 첫 표본 전 종료, 동시 종료, 접선근과 다중 교차를 구분한다. 초기 이벤트 전용 종료 처리와 시각 해상도 진단을 검증한다. callback shape·NaN, vector atol, derivative policy, gpu off/on, 한도 소진과 마지막 유효 prefix를 시험한다.
- **통과 기준과 증거**  허용 조합에서 t_eval 누락·중복·종료 후 표본 0, 미지원 요청의 무음 무시 0. 방향과 종료 순서를 고정하고 개발 회귀의 dense/grid 차 ≤1e−13, 일반 문제는 방법별 독립 오차표를 사용한다. FUNCTION_ONLY 도함수 호출 0. API_MATRIX.json과 실패 입력을 첨부한다.
- **미달 시 조치**  부호 교차만으로 접선근 포착을 보증하지 않는다. 지원하지 않는 경우를 공개하고 요구된 핵심 해법 결함은 보류한다.
- **자원**  CPU, 표본 101개·경계 입력, 케이스당 120 s
- **출력**  `api_contract` · `research/mosaic_v10q_qualification/N02/`

### M10Q-N03 · 수락 스텝의 독립 FP64 재검산

참조 궤적과의 일치는 중간 스텝 오수락 0의 충분조건이 아니다. 잔차·LTE·제약·분기마다 검사 가능한 입력을 남긴다.

- **선행 결과**  M10Q-N01 / build_identity
- **작업 위치**  cpp/integrators · cpp/cowork/integrated_driver.cpp · cuda · benchmarks/cohort_cowork_v10p.cpp
- **구현과 실험**  후보 ID와 스텝 인덱스, t,h, 이전 상태·다단계 이력, stage, 계수판 식별자, 척도와 거부 사유를 분리 기록한다. 별도 구현에서 RK stage와 embedded 차, BDF 가변 계수 잔차, RODAS 선형 후진오차와 LTE, JFNK 수렴 후 원 RHS를 재계산한다. 누락·중복·순서교환·부호오류·NaN·문턱 양옆을 주입한다. plain timing에는 계측을 넣지 않고 경로·수락열 해시로 동일 실행을 대조한다.
- **통과 기준과 증거**  모든 정식 팔에서 accepted_steps = 유일한 독립 검산 수 > 0, 오수락 0, 검증되지 않은 수락 0, 음성 대조군 100% 검출. 검산 대상이 없는 경우 null을 유지한다. STEP_LEDGER.jsonl 및 재생 프로그램, 부정 시험 결과, trace 해시를 제공한다.
- **미달 시 조치**  계측 실행이 plain 경로와 달라지면 그 조합의 검증은 미확정이다. 기존 상수 0과 raw v10r 카운터를 실측으로 가져오지 않는다.
- **자원**  CPU 우선, GPU는 승인된 장치에서 별도 재생, 스트리밍 기록, 팔당 120 s
- **출력**  `step_oracle` · `research/mosaic_v10q_qualification/N03/`

### M10Q-N04 · 수렴·강성·진동·보존량 실험

허용오차 변화와 전역 수렴 차수를 분리한다. 끝점, 내부 시점, 사건 시각을 별개 관측량으로 둔다.

- **선행 결과**  M10Q-N02 / api_contract, M10Q-N03 / step_oracle
- **작업 위치**  benchmarks/run_v10p_battery.py · benchmarks/reaction_reference.py · benchmarks/check_release_cpu.py
- **구현과 실험**  12문제를 새 경로에 실행한다. 매끈한 비강성 제조해에서는 고정 h,h/2,h/4,h/8로 p=log2(Eh/Eh/2)를 측정한다. 강성 PR·비정규계는 hλ 격자에서 차수저하를 따로 공개한다. Robertson 질량·양수성, HIRES, Van der Pol, Oregonator, Lawson 위상, chirp와 분기 회수율을 검사한다. 반이산 PDE는 IC·경계·성분 순서를 별도 코드로 대조한다.
- **통과 기준과 증거**  5차로 명시한 매끈한 영역의 관측 차수 ≥4.8, Robertson 질량편차 ≤1e−12와 최소 농도 ≥0, Riccati 사건시각 오차 ≤1e−7. 사전 등록한 각 방법별 기준과 새 배터리 12/12 충족. 두 독립 참조의 차이가 τ/100 이하인 셀만 인정한다. BATTERY.json과 차수표를 남긴다.
- **미달 시 조치**  선형계 조건수, 반올림 포화, LTE·보간·시간 이산화 결함을 분리한다. 불리한 셀을 사후 제외하지 않는다.
- **자원**  CPU 및 GPU, 12문제와 12셀, 101시점, FP64
- **출력**  `numerical_battery` · `research/mosaic_v10q_qualification/N04/`

### M10Q-N05 · CUDA 실제 경로와 장치 안정성

CPU/GPU가 같은 원식을 풀고, 장치 실패 시 마지막 확정 상태에서 복귀해야 한다. 측정하지 못한 경로는 지원 범위에 넣지 않는다.

- **선행 결과**  M10Q-N02 / api_contract, M10Q-N03 / step_oracle
- **작업 위치**  cuda/block_banded_pcr.cu · cuda/closed_loop_jfnk.cu · cpp/cowork/companion_loader.cpp · CMakeLists.txt
- **구현과 실험**  sm_86에서 PCR·2D halo·NVRTC·JFNK, LibTorch와 custom stream의 경계 및 재시작을 실행한다. PdeStepStats의 패딩과 조건부 그래프의 synccheck 사각지대를 교정한다. 동일 경로의 그래프 비활성 대조 및 명시적 stream/event 검사를 둔다. GIL·할당·캐시 오염·동기화·fallback을 계측한다.
- **통과 기준과 증거**  잔차/WRMS ≤4 ULP 또는 사전 유도한 결합오차 상계, 원식 FP64 재검산 전부 일치. memcheck/racecheck/synccheck/initcheck, ASan/UBSan 오류 0. 미계측은 명시. 지정 hot loop 신규 할당 0. 3개 companion의 ABI·로딩·unload·복구 검증. DEVICE.json에 로그 위치를 붙인다.
- **미달 시 조치**  CUDA 부재는 BLOCKED. CPU 대체 실행은 GPU 증거로 세지 않는다. 미지원 도구 범위는 독립 계측 또는 범위 축소 판정으로 넘긴다.
- **자원**  GPU 배타 실행 1개, 실측 VRAM 예산 사전 확인, 동시 sanitizer 금지
- **출력**  `device_evidence` · `research/mosaic_v10q_qualification/N05/`

### M10Q-N06 · 실제 커널별 독립 비용 교정

동결 비용식의 두 장벽을 분리한다. 1D는 PCR RODAS5P, 2D는 실제 dense ERK 커널과 같은 이진 경로에서 교정한다. BDF2/JFNK의 시간을 대입하지 않는다.

- **선행 결과**  M10Q-N03 / step_oracle, M10Q-N05 / device_evidence
- **작업 위치**  benchmarks/calibrate_v10p_policy.py · benchmarks/run_v10p_factorial.py · benchmarks/cohort_cowork_v10p.cpp
- **구현과 실험**  Brusselator 차원 256·1024, Gray–Scott 16²×2, Allen–Cahn 32²만 사용한다. 구현과 분리한 참조로 τ마다 rtol을 τ에서 1/10씩 최대 6회 축소하고 atol=rtol/100을 사용한다. 각 경로 3회 모두 정확해야 하며 동률은 기존 §4.2를 따른다. 초기화, 첫 커널, 전송, 적분, 동기화, 폐기·복귀를 분해한다. 직렬, CPU 접두부와 준비 중첩, CPU 기권을 비교한다. 중첩 시 이관 전후 해와 이력의 연속성을 직접 검증한다.
- **통과 기준과 증거**  경로별 예측 구간과 보류 검증의 피복률을 기록한다. 직렬의 G_hi+I_hi+D_hi ≤0.8 C_lo 또는 실제 중첩 경로의 총 상한 ≤0.8 C_lo인 허용 셀이 하나 이상 있어야 다음 정책을 동결한다. 확인 격자·기존 warm 수치 사용 0. COST.json에 비용·가정·추정 오차와 부정 실험을 보존한다.
- **미달 시 조치**  모든 셀 기권 시 신규 확인 측정을 하지 않는다. 커널별 본 계산과 초기비 중 어느 쪽이 여유를 소진했는지 기록하고 유한한 현재 계획을 HOLD로 닫을 수 있다. 승인 없는 기준 변경 금지.
- **자원**  격자·허용오차·경로별 3회, 1 GPU, 1팔 120 s, 원시자료 순차 기록
- **출력**  `cost_envelope` · `research/mosaic_v10q_qualification/N06/`

### M10Q-N07 · 상호작용과 라우팅 정책 동결

저렴한 기권과 유효한 GPU 발동을 구분한다. replayer가 관찰하는 원식과 실행 경로의 권한을 유지한다.

- **선행 결과**  M10Q-N04 / numerical_battery, M10Q-N05 / device_evidence, M10Q-N06 / cost_envelope
- **작업 위치**  benchmarks/run_v10p_factorial.py · cpp/cowork/integrated_driver.cpp · cpp/cowork/companion_loader.cpp
- **구현과 실험**  교정 전용 문제에서 B,W,E,T,H,M,G,A 기존 16개 조합과 7개 상호작용의 기반·단독·결합을 재현한다. 최소 5회씩, 비용에는 학습·롤백·JIT·폐기를 포함한다. 기존 homotopy_continue의 정상상태 0%와 seed 수락을 구별하고 fold·경로 잔차·분기 변경을 추적한다. capability 거절·OOM·stale cache·GPU 오류를 주입해 CPU 복귀를 확인한다.
- **통과 기준과 증거**  16×5개 이상 완결 실행, 미측정 모듈을 실실행으로 세지 않음, 상호작용은 부호와 불확실성 공개. 오수락·무허가 도함수 0. 실제 companion 경로와 교정 경로 동일. 허용된 셀·기권 기준·통계 코드·컴파일 옵션·입력·위험 상계를 POLICY.json과 SHA256SUMS로 확인 실행 전에 고정한다.
- **미달 시 조치**  성공 조합만 선택해 원장을 덮지 않는다. 기권 또는 조합 제한을 사전 선언하고 핵심 요구 미달이면 다음 확인 측정을 차단한다.
- **자원**  실험당 120 s, 16개 조합, 독립 GPU 1개, 저장량 사전 산정
- **출력**  `frozen_candidate` · `research/mosaic_v10q_qualification/N07/`

### M10Q-N08 · 외부 솔버와 동등오차 비교

원래 §1 L4의 비교군을 되살린다. 기존 SciPy 자료는 목표 충족 30/30, 엄격 매칭 3/30이다.

- **선행 결과**  M10Q-N04 / numerical_battery, M10Q-N07 / frozen_candidate
- **작업 위치**  benchmarks/run_v10_cross_solver_campaign.py · benchmarks/qualification.py · docs/ssot/mosaic-v1.0-prod-20261214/VALIDATION_PROTOCOL.md
- **구현과 실험**  CVODE, SciPy Radau·DOP853, Hairer RADAU5, Diffsol, VigilODE 각각의 버전·라이선스·지원 선형대수·도함수 권한과 미설치 사유를 기록한다. 같은 물리 문제, 같은 참조와 요청 시각으로 work–precision 표를 만든다. 확인 자료를 비용 정책에 노출하지 않는다. 외부 측정은 후보 동결 후 별도 저장소에서 진행한다.
- **통과 기준과 증거**  비교군×문제×τ마다 matched/unmatched/failed/unavailable을 분모에 포함한다. 두 지표의 엄격 매칭과 동일 호스트 AB/BA 15쌍이 모두 있을 때만 해당 속도비를 싣는다. 전반적 우월성 문구는 미검증 비교군이 있으면 금지한다. EXTERNAL.json에 원시 행과 실패율을 연결한다.
- **미달 시 조치**  미설치는 비교 주장만 제한한다. 외부 표로 주 시험의 누락을 대체할 수 없다. 미설치도 최종 심사에 제출한다.
- **자원**  비교별 설치 확인 후 실행, 팔당 120 s, CPU 코어·스레드 동수
- **출력**  `external_matrix` · `research/mosaic_v10q_qualification/N08/`

### M10Q-N09 · 정식 단일 IVP 확인과 반증

동결 후 새 전용 호스트 실행만 사용한다. 현 v1.0p 재심사 도구는 과거 정책 전용이다. Q 전용 runner와 독립 evidence join을 작성한다.

- **선행 결과**  M10Q-N04 / numerical_battery, M10Q-N05 / device_evidence, M10Q-N07 / frozen_candidate
- **작업 위치**  benchmarks/qualification.py · benchmarks/run_v10p_qualification.py · benchmarks/review_cold_policy.py
- **구현과 실험**  호스트 전용성·GPU 점유·온도·클럭·스레드 고정과 전후 부하를 확인한다. 12셀×15쌍, 짝수 AB·홀수 BA, cold 360개 고유 프로세스와 전용 빈 캐시를 확인한다. A와 B의 시작은 입력 준비 후 solver 초기화 전, 종료는 동기화와 호스트 결과 준비 후다. warm은 3회 예열 뒤 상태와 학습을 매번 초기화한다. 시간·경로·원식 replay와 원시 궤적 해시를 교차 연결한다.
- **통과 기준과 증거**  cold 180/180, warm 180/180, warm B 장치 실행 180, cold B 장치 실행 >0, 모든 수락에 독립 오수락 0. 두 오차 모두 원래 §3을 적용한다. PCG64 seed 20261214로 셀 내 쌍 10,000회 bootstrap, 전체 기하평균 95% 하한 >1, 세 모델별 점추정 ≥1. 셀별 절감 ms·실제 발동/기권/오류 공개. CAMPAIGN.json과 원시행, 실패 기록을 제출한다.
- **미달 시 조치**  호스트 부적격·유실·중복·오수락·누락·실패·시간 초과는 전체 부적격이다. 대체 실행·리라벨링·warm 혼합 금지. 과학적 음성 결과도 판정을 넘긴다.
- **자원**  정식 cold 총 7,200 s 이내, 팔당 120 s, 전용 GPU 1개, warm 별도 한도 사전 지정
- **출력**  `campaign_result` · `research/mosaic_v10q_qualification/N09/`

### M10Q-N10 · 동일 소스의 패키지·독립 심사와 판정

검증한 바이너리와 배포 후보가 동일한 소스인지 확인하고 사용자가 실제로 호출할 수 있는 지원 범위를 확정한다.

- **선행 결과**  N01–N09 전부의 종결 또는 차단 판정
- **작업 위치**  scripts/package_release_v1.sh · tests · README.md · CHANGELOG.md · VERSION
- **구현과 실험**  모든 선행 결과와 차단 사유를 모은다. 깨끗한 동일 소스에서 CPU/GPU wheel과 source bundle을 빌드하고 격리 설치·제거·재설치, RPATH, 심볼, ABI, 의존성, 예제 및 CPU fallback을 검증한다. 버전·지원표·제약·릴리스 노트와 재현 명령을 맞춘다. 산출물 SHA, 복구 지점과 독립 리뷰 결과를 첨부한다.
- **통과 기준과 증거**  RELEASE_DECISION.json에 모든 노드 상태와 증거 경로를 명시한다. 핵심 노드 전부 달성, 후보와 검증 빌드 동일, CI 성공, 검증된 배터리·장치·공식 cold 통과, 미해결 중대 결함 0일 때만 PRODUCTION_ELIGIBLE을 제안한다. N08 외부 비교 범위는 별도로 표시한다. 심사와 실제 태그·배포는 구분한다.
- **미달 시 조치**  핵심 미달 또는 증거 누락이면 HOLD. 사용 가능한 제한 범위만 명시하고 과거 SCOPED_RC를 신규 인증으로 승계하지 않는다. 산출물 재생 실패 시 마지막 검증 빌드를 유지한다.
- **자원**  CPU/GPU 격리 환경 각 1개, 새 복제본 대신 소형 복구 시험, 수정 후 영향 범위 재검사
- **출력**  `release_decision` · `research/mosaic_v10q_qualification/N10/`
