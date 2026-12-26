# MOSAIC-ODE production 심사 · 2026-12-26

**HOLD** · 대상은 [main 3bcf3df](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/3bcf3dfabdd73a26ff96bb6ee4224612f8b4e319)와 [수정본 bfc8010](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/bfc8010cac1166cd7ea0cdd20ff10e7f63f3ac5c)이다. 두 경우 모두 전용 호스트의 첫 단일 IVP 순가속과 독립 오수락 검증이 없다.
기존 SCOPED_RC는 그 시점에 기록된 판정으로 유지한다. 이 브랜치에서 버전 승격·태그·배포는 하지 않았다.

[이론 R1–R10](THEORY_KO.md) · [재계산 수치](REVIEW.json) · [새 CPU 검증](CPU_LIVE.json) · [계획](../../docs/ssot/mosaic-v1.0q-qualification-20261226/DEVELOPMENT_PLAN_KO.md) · [인계문](../../docs/ssot/mosaic-v1.0q-qualification-20261226/HANDOFF_KO.md)

## 판정 근거

| 검사 | 확인한 사실 | 의미 |
|---|---|---|
| 과거 cold | 공유 호스트, 오차 일치 180/180, 정식 적격 0/180, GPU 0/180. 전체 0.97643배 [0.93585, 1.01757] | CPU끼리의 진단 자료다. 실제 GPU 순가속은 알 수 없다. |
| 과거 warm | GPU 180/180, 1.09024배 [1.08043, 1.10129]. Brusselator 0.52821, Gray–Scott 1.31831, Allen–Cahn 3.84107 | 최초 실행을 대신할 수 없고 한 문제군은 퇴행했다. |
| 비용식 | 12셀 모두 $G_{hi}/C_{lo}\ge 1$이다. 초기비만 221.30311 ms이고 가장 넉넉한 총 허용치는 195.07080 ms다. | 같은 정책·입력의 공식 재측정을 보류한다. |
| 수락 증거 | 두 phase의 720개 팔에서 수락 94,020건을 보고했으나 독립 검산 수는 미상이다. | 카운터 0은 오수락이 없었다는 증거로 사용할 수 없다. 실제 오수락이 있었다는 결론도 내리지 않는다. |
| 외부 비교 | 과거 SciPy 30건 중 30건이 목표 오차를 만족했고 엄격 매칭은 3건이다. | L4 비교군 전체에 대한 우위 주장은 미확정이다. |
| 새 CPU 결과 | 12개 셀 모두 101시점, 독립 Radau/BDF를 사용한 두 지표 통과. 수정 전 B, 수정 후 A·B 세 궤적이 각각 byte-identical | CPU 경로 회귀 검증이다. 공식 180쌍에 합산하지 않는다. |
| 실제 배터리 | 01–11 통과. 12는 NVRTC 부재, GPU 미실행, 오수락 검산 미완료로 미통과 | 과거 12/12 기록을 읽는 pytest는 신규 GPU 검증을 보장하지 않는다. |

### 측정에서 다음 실험으로

동결한 0.8 여유율에서 $0.8T_A-T_B$의 warm 쌍별 중앙값은 Allen–Cahn에서
12.567–13.798 ms, Gray–Scott에서 −0.091–0.108 ms, Brusselator에서 모두 음수였다.
초기화와 이관 비용을 흡수할 여지가 있는지 보여 주는 관찰이다. Allen–Cahn의 실제
초기비·본 계산·중첩을 독립 교정 문제에서 분리해 측정하는 것이 우선이다.
이 수치를 라우팅 상수로 쓰거나, 원래 12셀을 바꾸거나, 전용 호스트에 그대로 외삽하지 않는다.
기존 정상상태 homotopy_continue 수락 0%, 구형 패딩 initcheck 174건,
조건부 그래프 계측 사각지대 및 과거 sanitizer와 wheel의 서로 다른 소스 기준도 확인 과제로 남긴다.

## 코딩 연구 C1–C10

| 단계 | 수행한 일과 근거 |
|---|---|
| C1 | [원본 CI](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/actions/runs/51923619063)의 3.11에서 104 통과·5 실패. 세 Radau 파일 경로 의존, CUDA 드라이버 부재 및 중첩 pytest로 인한 실패다. 3.13은 취소됐다. 격리 환경 첫 실행은 103 통과·6 실패로 자식 Python의 패키지 경로 문제도 포함했다. |
| C2 | preconfirm_estimates_ns → cohort_cowork_v10p.cpp → WorkModelColdGate → assess를 추적했다. 공개 API에서는 callback JFNK와 내장·AST·LAWSON 분기를 분리했다. |
| C3 | 비용 문턱의 등호를 유지했다. 원본 assess는 시간 검정으로 유지하고 경로·정책·오수락 증거를 별도 결합했다. 무한·음수·문자열·bool·누락과 중복을 반례로 삼았다. |
| C4 | 동결 원본 읽기 → 실패 재현 → CPU 빌드 → 수치 대조 → 독립 리뷰 및 영향 검사 순으로 실행했다. BLAS·OpenMP 각각 1, CMake 병렬도 2, 새 CPU 실험 900초 제한, 팔당 120초다. |
| C5 | [C++ 계측](../../benchmarks/cohort_cowork_v10p.cpp)의 cold 시계 시작을 통일하고 강제 GPU 적격 덮어쓰기를 제거했다. [재심사](../../benchmarks/run_v10p_qualification.py)는 누락된 검산을 null로 보고한다. 닫힌 N06 경로에 CLI 재기록을 막고 별도 읽기 전용 도구를 추가했다. 새 clock 정의를 과거 시간과 직접 합산하지 않는다. |
| C6 | [첫 수정 CI](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/actions/runs/51948744255)와 [독립 리뷰 수정 CI](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/actions/runs/51949175335)는 Python 3.11·3.13에서 성공했다. bfc8010 수치 소스의 로컬 pytest 149 통과·1 CUDA 제외, CTest 10/10. 강제 CUDA 검사는 산출물이 없을 때 실패함을 확인했다. |
| C7 | [실제 배터리](CPU_LIVE.json)에서 Robertson 질량 드리프트 $4.22\times10^{-15}$, 최저 농도 0, Radau 대비 상대 L2 $2.82\times10^{-12}$. 12셀의 최대 오차/τ는 0.495452, 최대 d/τ는 0.008991이다. |
| C8 | $y'=-2y,y(0)=1$의 JFNK 종료 $t=0.625$까지 26표본. rtol $10^{-3},10^{-5},10^{-7}$에서 최대 오류 $6.71\times10^{-4},1.19\times10^{-5},1.22\times10^{-7}$, RHS 호출 214/2402/24482. dense와 격자 출력 차 0. 허용오차 스윕에 따른 관찰이며 고정 스텝 차수 증명은 남았다. |
| C9 | 독립 리뷰에서 LAWSON·AST·내장 제약 무시, 초기근 누락, 큰 시간 원점의 사건 시각 양자화, 상수 0 반환을 지적했다. 추가 반례 6건과 옵션 무시 5건을 재현해 교정했다. 원래 종료 구간의 Hermite 다항식을 유지하며 종료 이후 평가를 금지한다. |
| C10 | 새 release 판정 HOLD, 기존 세 계획 불변. 뒤의 M10Q는 별도 미실행 계획이다. 원본·검증 입력·판정과 다음 착수점을 [기계 포인터](../../SSOT_QUALIFICATION.json)에 연결했다. |

## 변경된 호출 계약과 잔여 위험

- [solve_ivp](../../src/mosaic_ode/api.py)의 미계측 false_acceptances는 None이다. 구형 solve_ivp_mosaic 및 다른 역사적 드라이버의 정수 필드는 호환용이며 독립 감사 근거로 인용하지 않는다. 새 배터리 12번의 기존 0건 요구는 그대로 두었으므로 장치만 설치해도 통과할 수 없다. 먼저 단계별 감사를 구현해야 한다.
- JFNK·LAWSON·AST·내장 문제는 지원하지 않는 비음수 제약을 거절한다. 내장 문제에서 모순인 방법, 스텝 재정의, 벡터 atol, 도함수 콜백, GPU 요구는 명시적으로 거절한다. 무제약 호출에 영향이 없는지 후속 전체 지원표에서 확인한다. JFNK 사건 탐색은 8분할 부호 교차 기반이다. 모든 접선근과 다중근 검출을 보장하지 않는다.
- 재심사 도구는 기존 정책 전용이다. 정책·입력·장비의 독립 증명과 스텝 원장 재검산까지 완료하지 않으며 자동 출시를 발행하지 않는다. 새 정책에는 후속 N09의 별도 실행기가 필요하다.

## 최종 추가 시험과 수정

[직전 CPU CI](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/actions/runs/51950045655) 통과 후 GCC 14.2의 주소·정의되지 않은 동작 검사로 C ABI의 잘못된 열거값 0xffffffff 시험을 실행했다. 누수 검출만 끄고 재현했을 때 9/10이 통과했고 capabilities_and_units에서 system_scope를 검사하는 std::bit_cast가 잘못된 열거값 읽기로 진단됐다. 세 필드 모두 부호 없는 같은 폭의 정수에 memcpy로 복사한 뒤 범위를 검증하도록 교정했다.

Python query_capabilities_v2에서도 허용 범위 밖의 정수를 열거형으로 변환하기 전에 거절한다. 기존 거절 코드와 빈 경로 마스크를 유지한다. dimension과 max_dense_dimension은 −1이나 $2^{64}+8$을 받아들이던 문제가 재현됐다. 이제 정수 인덱스로 읽은 값이 size_t를 벗어나면 OverflowError를 낸다. 새 시험은 수정 전 2실패·3통과였고 확장 모듈 재빌드 후 모두 통과했다.

- 최종 로컬 pytest 154통과·실장치 CUDA 1제외. CTest는 Release 10/10, ASan과 UBSan을 함께 적용한 Debug 10/10이다. 두 빌드에서 별도의 512차원 cold CPU 확인도 성공했다. LeakSanitizer는 이 실행 환경에서 프로세스 검사 중 치명적 오류를 냈다. **누수 여부는 미확인**이며 전용 호스트에서 다시 검사해야 한다.
- 변경 후 CPU 12셀을 재실행해 기존 출력 해시 및 수락 수의 일치를 확인했다. Release 벤치마크 실행 파일도 CPU_LIVE.json의 candidate_sha256과 같다. 기존 독립 참조를 재사용했다.
- CPython 3.12 CPU wheel SHA256은 2d412bdaae0161ca57807cb6e5cc3acb0e9a2f662dbea002d6125222f4410a91이다. 기존 의존성 환경에서 pip wheel --no-deps --no-build-isolation으로 만든 뒤 별도 대상 경로에 설치했다. 소스 외부의 python -I에서 두 모듈의 설치 경로, 차원·열거값 거절 및 JFNK 26표본을 확인했다. 최대 절대오차는 $1.2243\times10^{-7}$ 미만이다. 깨끗한 의존성 설치와 GPU wheel 검증은 남아 있다.

누수 검사와 분리하여 동일한 CPU 검사를 재현할 때는 SAN을 비어 있는 빌드 경로로 지정한다.

```bash
FLAGS="-O1 -g0 -fsanitize=address,undefined -fno-omit-frame-pointer"
cmake -S . -B "$SAN" -DCMAKE_BUILD_TYPE=Debug -DCMAKE_C_FLAGS_DEBUG="$FLAGS" -DCMAKE_CXX_FLAGS_DEBUG="$FLAGS" -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build "$SAN" --parallel 2
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir "$SAN" --output-on-failure
```

## 재현과 실패 기록

CPU_LIVE.json을 생성한 수치 코드의 공개 Git 객체는 bfc8010cac1166cd7ea0cdd20ff10e7f63f3ac5c다. 실험 환경의 로컬 커밋 f48e7a8ca207b041cb6f9d68574e47e901798d1d와 GitHub 커밋의 tree는 387a038cf9323f3efe2f8a079615aea8b82ea4d0으로 같다. 로컬 SHA는 [CPU_LIVE.json](CPU_LIVE.json) 원문 안에 보존했다. 이후 문서·검증기 커밋은 실행 소스와 구별한다. [재생 기록](REPLAY_MANIFEST.json)은 보존된 360쌍 재심사의 입력·출력 해시를 담는다.

Linux x86_64, Python 3.12.16, GCC/G++ 14.2, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.8.0+cpu, pytest 9.2.0, CMake 4.5.1. 처음 지정된 clang++ 부재는 GCC로 해결했다. 한정된 scratch에서 CPU wheel을 임시 영역으로 옮겼다. pytest의 AnyIO 폐기 예정 경고 1건이 있다. scripts/verify_preproduct.sh는 pytest·AST·기존 계획·하니스 통과 뒤 호스트 전용 git research 미설치로 exit 1이었다. CMake/CTest는 아래와 같이 격리 CPU 빌드에서 별도 실행했다.

처음에는 기본 CMake 대상에서 제외된 벤치마크를 재빌드하지 않아 null 계측 확인이 실패했다. 전용 target을 빌드한 후 통과했다. SciPy BDF의 Gray–Scott 초기행 20개 성분에서 최대 $5.55\times10^{-17}$의 보간 차이가 나타나 동일성 검사를 통과하지 못했다. 이후 100개 시각만 참조 적분기로 계산하고 초기행은 정확한 입력을 썼다. 오차 기준은 동일하다. Brusselator 512, τ=1e−4의 51,712개 좌표에서 수정 전후 Radau 기준 MSE가 모두 $1.6433963\times10^{-10}$, 비율 1, 교차항과 수정 에너지는 각각 0이다.

### 재현 명령

기준 바이너리는 원본 3bcf3df의 별도 깨끗한 소스에서 아래 CMake 명령 중 전용 target을 빌드해 준비한다. BASE는 그 실행 파일의 절대 경로, BUILD는 새 CPU 빌드 디렉터리다. Python 의존성을 설치한 뒤 수정본 루트에서 실행한다. 아래 진단은 원래 N05 배터리 파일에 쓰지 않는다.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CC=gcc CXX=g++
python3 -B setup.py build_ext --inplace
python3 -B -m pytest -q -p no:cacheprovider
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD" --parallel 2
cmake --build "$BUILD" --target mosaic_cohort_cowork_v10p --parallel 2
ctest --test-dir "$BUILD" --output-on-failure
python3 -B -m benchmarks.review_cold_policy
python3 -B -m benchmarks.check_release_cpu "$BASE" "$BUILD/mosaic_cohort_cowork_v10p"
python3 -B tools/validate_mosaic_v10q.py
```

check_release_cpu의 종료 코드는 CPU 진단에만 대응한다. 전체 판정에는 live_battery.all_passed와 12번의 장치 실행·독립 검산을 별도로 읽는다.
