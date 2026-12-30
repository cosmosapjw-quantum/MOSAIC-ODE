# MOSAIC-ODE 출시 재심사 · 2026-12-30

**HOLD.** 현재 버전 0.2.0a0의 연구용 사용 범위를 유지한다. 첫 단일 IVP 비용 기준에 맞는 GPU 경로가 두 교정 자료 모두 0/12다. 기존 검산기에 실제로 부적절한 입력을 통과시키는 결함이 있었고, 이번 수정본에는 CUDA 실장치 검증과 배포물 재검증이 남아 있다. 현 단계에서 속도 향상·전면적 오수락 0·출시 가능을 주장할 근거가 없다.

[이론 R1–R10](THEORY_KO.md) · [후속 계획](../../docs/ssot/mosaic-shared-20261230/DEVELOPMENT_PLAN_KO.md) · [인계](../../docs/ssot/mosaic-shared-20261230/HANDOFF_KO.md) · [진행 상태](EXECUTION_STATE.json)

## 심사한 소스와 권위

| 범위 | 확인한 신원과 해석 |
|---|---|
| 심사 기준 | [465c5d9d41bb599771f9eb70c1dee32db7ae8dc6](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/465c5d9d41bb599771f9eb70c1dee32db7ae8dc6) · tree eec35c5e1674ca788da5a92663cea885eae69955. 직전 연구 브랜치와 로컬 워크스테이션의 HEAD 일치. 로컬 미커밋 파일은 평가 소스에서 제외하고 보존했다. |
| 기본 브랜치 | main 3bcf3dfabdd73a26ff96bb6ee4224612f8b4e319. 누적 개발이 있는 Q 종결점을 택했다. |
| 동결 패키지 | [Q N10](../mosaic_v10q_qualification/N10/RELEASE_DECISION.json)의 217d72113fae5bb0d4d5a7df8a14a8828aa654d9. 소스 동일성 주장은 지정된 Q 종결점까지다. |
| 이번 이론·코드 | [R10](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/bfbb138e141cd7de9a1e205b606630e656b6521b) · [C10 검증 코드](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/5326c6ae3997fec84a250b730ea37868353708fc) · 코드 tree 2de2967288165995c9a097679bcf5bbe3de31adf. 이후 심사 자료와 구조 검사 CI가 추가된다. |
| 재현 기록 | [실행 계약](contract.json) · [manifest](replay/manifest.json) · [원자료 재계산](replay/stdout.txt). 실행기 로컬 commit 525da510178b56ebcc698d1d6fd2b161013446e7과 원격 커밋은 동일 tree다. 생성 중인 미추적 파일로 dirty=true이며 입력 3개는 전후 해시가 같다. |

## 수치·과학 판정

- **기존 성과**. Q의 N01–05 달성, N06 해당 범위 기각, N07–09 차단, N10 제한적 종결을 [원장](../mosaic_v10q_qualification/EXECUTION_STATE.json)에서 확인했다. 10개 노드 파일의 SHA-256 대조는 105/105 일치했다. 이것은 보관본의 신원 검사다.
- **기존 배터리**. [N04](../mosaic_v10q_qualification/N04/BATTERY.json)의 12/12와 매끄러운 시험에서 DOPRI5·Tsit5·RODAS5P의 관측 차수 5.0033·4.9403·5.0240은 의미가 있다. [차수표](../mosaic_v10q_qualification/N04/ORDER_TABLES.json)에서 강성 Prothero–Robinson λ=−10⁴의 연속 h 반감 세 구간에서 얻은 약 2.954·3.031·3.114와 구별한다. [N05](../mosaic_v10q_qualification/N05/DEVICE.json)의 18개 sanitizer 기록은 당시 장치·소스에 한정한다.
- **기존 검산의 한계**. Q N03–06의 수락 집계 2,529+24,636+1,402+1,337=29,904건은 당시 보고값이다. 저장소에서 [표본](../mosaic_v10q_qualification/N03/STEP_LEDGER_SAMPLE.jsonl) 4행만 찾았으므로 새 검산기로 전체를 재인증할 수 없다. 합성 반례의 통과는 검산기의 결함을 증명한다. 실제 과거 해가 틀렸다는 결론은 유보한다.
- **정책**. 과거 중도 인계 연속성 시험 4/4에는 스텝당 4 ms 지연이 주입됐다. 과거 교정의 자연 인계는 두 조건 각각 0/36이다. 확인 실행 0/360과 외부 비교의 매칭 2, 미매칭 22, 실행 불가 48, 실패 0이라는 분모를 유지한다. 현재 연구의 공유 CPU 대조를 여기에 합산하지 않았다.

| 동결 자료에서 재계산 | 전용 | 공유 |
|---|---:|---:|
| 교정 행 / 원자료 대조 일치 | 108 / 216 | 108 / 216 |
| serial GPU 실제 실행 | 36/36 | 36/36 |
| 자연 인계 및 비용 적격 셀 | 0/36 · 0/12 | 0/36 · 0/12 |
| 각 셀 max I / (0.8 min C)의 최솟값 | 2.613579 | 2.379280 |
| 직렬 실측에서 초기비만 뺀 경우 | 0/12 | 0/12 |
| 셀 제외 95% 예측구간 피복, 관측치와 셀 중앙값 | 100/108 · 33/36 | 90/108 · 30/36 |

각각의 216회 대조는 같은 관측의 계산 검증이다. 명목 95% 구간의 실제 피복이 공유 기록에서 낮으며 cal-2의 1e−6 경로도 달랐다. 두 호스트를 합쳐 경합의 인과효과를 추정하지 않는다. 공유 Allen–Cahn 1024, τ=1e−8에서 초기비 제거 후에도 최대 잔여 비용은 7.175587 ms, 허용 비용은 7.121424 ms다. 54.163 μs 차이는 측정한 반복 안의 값이다. 초기비를 없애거나 warm으로 바꾸는 것만으로 해결됐다고 선언할 수 없다. [계산 가정과 비용 문턱](THEORY_KO.md)의 약 362 ms는 가정에 의존한 새로운 시험 예측이다.

## 이번 코딩 연구 C1–C10

| 단계 | 실제 작업과 관측 |
|---|---|
| C1 기준 재현 | [기준 CI](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/actions/runs/52534748794)의 세 실패를 추적했다. 동시 편집이 있던 첫 로컬 실행은 실패 6, 통과 227, 제외 9였다. 그중 2건은 입력 변경 감지, 1건은 종결된 패키지와 후속 코드 비교였다. 이 로컬 수치를 순수 기준선으로 쓰지 않는다. |
| C2 음성 대조 | [원식 회귀](../../tests/test_shared_oracle.py) 초기 22건 실패. 영 척도 혼재 시 약 6.999657×10⁷인 WRMS가 0으로 보이고, y′=0의 거짓 1→100 갱신이 승인됐다. [비용 음성군](../../tests/test_shared_cost.py)과 합성 정책·결과 변조도 시험했다. |
| C3 실행·증거 계약 | CPU CI에서 CMake와 별도 cohort 타깃을 pytest보다 먼저 빌드한다. CPU 전용 상태에서 장치 조회가 불가능하면 장치 부재를 기록한다. Q 패키지의 신원은 217d721→465c5d9로 고정하고, 후속 후보는 새 빌드 증거를 요구한다. 실행 중 입력 변경 방지는 유지했다. |
| C4 원식 검산 | [step_oracle.py](../../benchmarks/step_oracle.py)에서 원 차원 WRMS, 비유한 수, BDF 전·후 다항식의 왼쪽 상태, 기동·재시동 기울기, 스텝비·차수 전이 이력을 검사한다. 로컬 Robertson 179개 수락에서 1–5차 및 10개 차수 변경을 점검했다. |
| C5 정책 검증 | [campaign](../../benchmarks/run_v10q_campaign.py)에서 입력과 출력, 허용오차, 수락 ID·순서, 실제 장치 경로와 정책 해시를 연결했다. 양팔 재생을 분리하고 불일치 궤적·부족한 factorial 분모·오수락·권한 위반·난수 설정 변조를 거부한다. |
| C6 비용·격자 | [비용식](../../benchmarks/calibrate_v10q_cost.py)의 실측 총비용과 성분 상한을 함께 검사한다. LOCO 학습 입력의 폴백 혼입을 차단했다. [cohort](../../benchmarks/cohort_cowork_v10p.cpp)의 warm 예열·본 실행 두 곳에 교정 격자 표지를 전달했다. CPU 컴파일과 정적 검사는 완료했고 해당 CUDA 실행은 미확인이다. |
| C7 독립 재계산 | [표준 라이브러리 재계산기](../../benchmarks/replay_shared_cost.py)로 두 N06 파일의 반복값에서 위 표를 얻었다. 저장 stdout과 재실행 결과의 바이트가 일치했다. |
| C8 공유 환경 실험 | [측정기](../../benchmarks/shared_probe.py)에서 첫 실행의 [파생 errors 필드 비교 실패](PROBE_FAILURE.json)를 보존했다. 이후 비계측 양팔 종료 후 별도 새 프로세스로 원장·경로·궤적을 대조했다. 아래 두 실험은 수정 후 재실행이다. |
| C9 독립 반증 및 수정 | 별도 검토에서 1차 이력 생략 후 2차 곡률 위조와 최초 4차 다항식 위조의 두 반례가 y′=0에서 1→1.5를 승인했다. GPU 오류가 든 교정 자료로도 합성 6셀이 승인됐다. 누락 이력 복원·고차 열 검사·학습군 배제 및 인계 위치 검사를 보강했다. 수정 후 집중 시험 74 통과, CUDA 2 제외. |
| C10 통합 판정 | CPU pytest 292 통과·CUDA 7 제외, CTest 10/10. [수정 코드 GitHub CI](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/actions/runs/52672321948) Python 3.11·3.13도 각각 292/7, 10/10이다. 검증 도구와 Q의 동결 비용 검사 통과. 이번 수정본의 실장치·신규 배포 증거는 없으므로 HOLD. |

## 공유 CPU 측정

Allen–Cahn 주기 경계, 32×32, DOPRI5_DENSE, rtol=1e−8, atol=1e−10. 합성 부하를 넣지 않았고 측정 시 1분 평균 부하는 8.27–9.06이었다. 교차 블록당 AB와 BA가 하나씩이며 PCG64 20261230으로 순서를 무작위화했다. 10,000회 블록 재표집 결과다.

| 조건 | 쌍 | TA/TB 기하평균 [95% 구간] | AB · BA | 검산한 수락 |
|---|---:|---|---|---:|
| [동일 CPU A/A](CONTROL.json) | 8 | 1.1746 [0.6799, 1.8102] | 0.9755 · 1.4142 | 1,024 |
| [CPU / GPU 기권](ABSTAIN.json) | 8 | 0.7235 [0.6339, 0.8332] | 0.6854 · 0.7637 | 1,024 |

총 32개 시간 측정과 32개 별도 재생에서 GPU 실행은 0건이다. 모든 재생에서 64스텝, 궤적과 원장 해시가 각각 하나다. 따라서 오수락 0/2,048은 같은 해의 반복 검산을 뜻한다. [벡터 대조](VECTOR_CHECK.json)에서 101×1,024 좌표의 Radau 대비 MSE는 양쪽 3.73044×10⁻¹⁹이고 두 경로 차이는 0이다. 상대 L2 6.44738×10⁻¹⁰, 최대 WRMS 1.37258×10⁻⁹이며 참조 차는 2.56008×10⁻¹², 3.57372×10⁻¹²다. 같은 구현의 시간비도 크게 흔들렸으므로 4블록씩의 수치에서 보편적 가속 또는 퇴행을 선언하지 않는다. 저장소에는 반복별 JSON과 원장 해시를 보존했다. 동일한 원장 32개를 Git에 복제하지 않았으며 아래 명령으로 새 원장을 생성한다.

## 재현

로컬 검사 환경은 Linux x86_64, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, CPU Torch 2.8.0, pytest 9.2.0, GCC 14와 CMake 4.5.2이다. 이 작업 환경에는 CUDA 및 로컬 git research 확장이 없었다. verify_preproduct.sh 전체와 신규 wheel 배포 검사는 S01로 남긴다. 아래는 빌드 경로를 CI와 맞춘 재현 절차다. 각 측정 출력은 생성 전 경로여야 한다.

```bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B setup.py build_ext --inplace
cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release
cmake --build build-verify --parallel 2
cmake --build build-verify --target mosaic_cohort_cowork_v10p --parallel 2
python3 -B -m pytest -p no:cacheprovider -q -ra
ctest --test-dir build-verify --output-on-failure
python3 -B harness/tools/validate_harness.py
python3 -B tools/validate_mosaic_v10q.py
python3 -B tools/validate_mosaic_shared.py --self-test
python3 -B -m benchmarks.calibrate_v10q_cost --verify
python3 -B -m benchmarks.replay_shared_cost | cmp - research/mosaic_shared_20261230/replay/stdout.txt
for mode in control cpu-abstain; do
  python3 -B -m benchmarks.shared_probe --binary build-verify/mosaic_cohort_cowork_v10p \
    --out "${HDD:?set an unused trial root}/$mode" --mode "$mode" --blocks 4 --keep-ledgers
done
```

반복 시 새 시간과 프로세스 정보는 달라진다. 실행기·수치 라이브러리 차이로 마지막 비트가 달라지면 먼저 원 입력·차수·경로·오차를 수치적으로 대조한다. 새 결과와 과거 결과를 같은 관측으로 교체하지 않는다.
