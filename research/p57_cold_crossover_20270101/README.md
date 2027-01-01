# P57 · CUDA 초기화 비용과 첫 단일 IVP의 프로세스 시간

2027-01-01 KST · [설계 R1–R10](DESIGN.md) · [기준 P56](../p56_schur_pi_20270101/README.md) · [본시험](RESULTS.json) · [추가 격자와 시간 분리 대조](REFINEMENT.json) · [0.8 재시험](STRICT.json) · [드라이버·장치 시험](OPERATIONS.json)

**공유 호스트에서 실측한 단순 순가속의 최소 표본은 6,144격자, 별도 20% 절감 기준까지 만족한 최소 표본은 12,288격자다.** 연속적인 임계점의 추정이나 전체 ODE의 가속 보증은 유보한다. P56에서 16,384만 자동 선택되었으나 실험 격자와 선택 규칙이 달라 직접적인 임계점 이동량을 식별할 수 없다. 8,192의 동일 세션 대조는 아래에 별도 제시한다.

## 외부 시계

Ryzen 9 5900X, RTX 3070 Ti 8 GB, Linux, 드라이버 620.73.04, CUDA 13.5, GCC 13.3. 무차원 1D Dirichlet Brusselator N격자, 2N변수, [0,10], 101개 호스트 출력, RODAS5P, rtol=10⁻⁹, atol=0.01 rtol, 목표 10⁻⁸. A는 P56의 단일 스레드 블록 Thomas, 필요 시 전역 대역 피벗 복구와 FP64 원행렬 잔차 검사를 유지한다. A와 V 양쪽에서 동일한 PI 제어를 사용한다. 장치가 선택되면 CPU 한 스레드의 적분 중 두 번째 호스트 스레드가 CUDA를 준비한다. 양 경로를 동일 코어 사용량으로 해석하지 않는다.

각 팔은 한 IVP, 새 프로세스, 빈 CUDA 캐시에서 실행된다. 부모의 단조시계로 자식 생성 직전부터 표준 입출력·해제·프로세스 종료까지 잰다. 시작 전 데이터·임시 디렉터리 준비, 컴파일, 별도 교정·감사와 참조해 생성은 제외했다. GPU 전원과 OS 캐시는 그대로 유지했다. 프로파일이 없는 첫 문제에는 기권한다. GPU 상주 데몬과 사전 워밍업은 사용하지 않았다.

아래는 모두 ms 단위 중앙값이다. 배수는 중앙값의 비 A/V, 최악비는 max(V)/min(A)다. 실제 선택은 CPU 4회 수락 시점의 P에 대해 P+U≤L을 적용했다. L은 교정 시 CPU 외부 시간 최솟값, U는 강제 인계의 외부 시간에서 처음 네 수락까지의 내부 비용을 뺀 최댓값이다. 3쌍씩 교정을 끝낸 뒤 별도 네 블록을 실행했다. 6,144와 7,168은 본시험 결과를 확인한 뒤 중간 격자로 추가했다.

| N | CPU A | 자동 V | A/V | GPU 선택 | 최악비 | 인계 수락 번호 |
|---:|---:|---:|---:|---:|---:|---:|
|4096|259.498|257.305|1.009|0/4|1.040|기권|
|6144 추가|419.232|362.339|1.157|4/4|0.901|160|
|7168 추가|490.576|426.131|1.151|4/4|0.934|143|
|8192|536.764|435.545|1.232|4/4|0.859|126|
|10240|685.056|507.956|1.349|4/4|0.788|101|
|12288|855.599|543.564|1.574|4/4|0.675|85|
|14336|1035.413|657.462|1.575|4/4|0.676|73|
|16384|1086.169|687.551|1.580|4/4|0.651|65|

4,096에서 강제 인계 중앙값은 265.976 ms로 CPU보다 느렸다. 기권에 따른 차이는 CPU 측 변동을 포함한다. 6,144에서 상대 L₂ 오차 5.1030×10⁻¹⁰, 시간별 최대 정규화 RMS 1.1846×10⁻⁹였다. 이 표에서 선택된 28회는 모두 해당 CPU보다 빨랐다. 사후 추가 격자, 셀별 4쌍, 공유 부하와 문제별 교정이라는 한계가 있다. 시간순 블록을 독립 동일분포 표본으로 취급하지 않았다.

**시간 분리 8192 대조**에서 교정표와 바이너리를 그대로 재사용했다. CPU 550.869, P56의 4회 직후 강제 인계 579.734, P57의 자동 인계 451.606 ms였다. P57은 CPU 대비 1.220배, 기존 강제 GPU 대비 1.284배였고 양쪽을 각각 4/4 이겼다. P56 강제 인계는 CPU를 1/4 이겼다. P56 자동 정책에는 이 수치를 귀속하지 않는다. 새 정책과 CUDA 경로가 함께 달라지므로 캐시 하나의 효과로 해석할 수 없다.

### 시간 분리 재시험에서 5(P+U)≤4L 적용

두 결과를 확인한 뒤 기존 표의 정책 분자만 5에서 4로 바꿨다. 대상 격자 8개 모두에서 AB/BA 순서를 균형 있게 배치하고 32쌍을 새로 측정했다. 문턱을 다시 맞추지 않았다. N≤8192의 16회는 전부 CPU에 남았다. 기권 조건 중 6144의 중앙값은 A 397.349, V 419.030 ms로 느려졌다. 기권 비용이 항상 0이라고 가정할 수 없다.

| N | A | V | A/V | 최악비 | 관측 최악비 ≤0.8 |
|---:|---:|---:|---:|---:|---|
|10240|686.995|520.199|1.321|0.80485|미달|
|12288|830.765|546.217|1.521|0.69164|충족|
|14336|958.007|678.074|1.413|0.72652|충족|
|16384|1103.999|692.791|1.594|0.65240|충족|

네 조건 모두 실제 인계 4/4, 개별 승리 4/4다. 10240은 처음 측정한 0.78797과 재시험 0.80485가 경계를 사이에 두고 있다. **U는 경험값이다.** 실제 외부 잔여 시간은 단순 순가속 실험 10/28, 8192 추가 대조 3/4, 0.8 정책 10/16에서 U를 넘었다. 따라서 자동 인계 예측의 보증, 95% 하한, P08 또는 P10 통과를 주장하지 않는다. 다음 단계의 핵심은 부하 변동과 기권 비용을 포함해 별도 검증 구간에서도 유효한 예산을 확보하는 일이다.

## 원인과 구현 C1–C10

| 단계 | 조사와 검증 |
|---|---|
| C1 | P56의 외부 시간, 내부 시간, 초기화 및 GPU 계산을 분리했다. 기존 문제의 느린 CPU로 분모를 바꾸지 않았다. P56과 공통인 CPU 코드와 컴파일 옵션을 사용했다. |
| C2 | `p57_init_probe.sh`로 첫 드라이버 접근과 primary context 확보를 분리했다. 두 번째 탐침의 기본값 대비 단일 연결에서 retain 중앙값은 103.998→63.623 ms, cuInit은 57.013→59.920 ms였다. 특정 단계에만 효과가 있었다. 탐침은 프로세스 종료에 정리를 맡기며 솔버와 분리한다. |
| C3 | `CUDA_DEVICE_MAX_CONNECTIONS=1`을 해당 자식에서만 설정했다. 동일 바이너리의 직렬 D/S(기본/1개)를 DS SD SD DS로 비교했다. 초기화와 후속 설정·할당의 합은 8192에서 137.641→79.875, 16384에서 123.663→66.569 ms로 각각 4/4 감소했다. 전체 프로세스는 각각 578.985→478.563, 798.166→686.521 ms였다. 외부와 내부 시계의 차이에는 입출력·종료도 포함된다. |
| C4 | `p57_schur.cuh`, `p57_device.cuh`에 작은 격자용 공유 인자 캐시와 stage 0 동기화 절감을 구현했다. shared 48,960 B, 138 레지스터, 스필 0, 상주 96 CTA. N>8192에는 기존 커널을 사용한다. 8192 파일럿의 동일 입력과 환경에서 커널 시간은 P56 324.615/322.089, P57 310.470/307.275 ms였다. 네 출력 SHA-256이 일치했다. |
| C5 | `p57_cohort.cpp`, `p57_cuda.cu`에서 판단 직후 장치를 준비하며 CPU가 실제 해를 전진시킨다. worker는 y를 읽지 않고 합류 후 직전 오차, 거절 비트, t,h, 출력 위치와 지문을 인계한다. 호출부는 4회 판단 지문과 실제 인계 지문을 분리한다. 8192 V에서 준비와 후속 설정 합 70.811, 교집합 70.505, 행별 차이의 중앙값 0.306 ms였다. 마지막 값은 노출된 준비 비용이다. CPU의 126회 수락, 스레드 생성, 로드, 전송과 종료를 전부 외부 시간에 포함했다. |
| C6 | `p57_campaign.py`, `p57_review.py`에서 16개 연결 대조, 36개 교정 실행, 72개 검증 실행을 수집했다. 8개 조건에서 성능에 따른 표본 선별은 없었다. 호스트 부하 관측은 구간 경계 스냅샷이다. |
| C7 | `p57_refine.py`, `p57_validate_refine.py`는 36개 추가 격자 기록과 시간 분리 12개 대조, `p57_strict.py`는 64개 재시험을 추가했다. 구간과 소스별로 분리 보존했다. |
| C8 | GPU 제조해 176 RHS가 P56과 비트 일치했다. 최대 해 오차 5.538×10⁻¹³, 원행렬 η∞ 최대 2.019×10⁻¹⁶, 특이·근특이·비유한 대조 8건 기각. Linux CMake CUDA 시험 통과. 선형계 memcheck/synccheck/racecheck/initcheck에서 오류·위험 0. 8192 비동기 인계 궤적 memcheck/synccheck/initcheck는 오류 종료 코드 63을 설정하고 모두 0 종료, 출력 해시 동일. |
| C9 | 독립 감사에서 P56의 외부 시간 변조 허용과 무효 표의 부분 입력값 잔류를 재현했다. P57은 단조시계·순서·범위와 결정을 재구성하고, 모든 필드 검사 뒤에만 예산을 저장한다. 기권 체크포인트 및 장애 명칭 결속 누락도 수정했다. 누락, 완료 후 폐기, 첫 거절 인계, 160회 후 비동기 누락을 시험했다. P56 강제 팔의 프로파일 필드 부재로 실패한 첫 보조 감사는 실패 기록을 남기고 명시적 무프로파일로 재검산했다. 실측 행은 수정하지 않았다. `test_p57_timing.py`가 실행 파일과 라이브러리의 고정 이름, 양쪽 입력 문서 해시까지 독립 대조한다. |
| C10 | 전체 시간 기록 236개를 각 경로의 동일 출력·지문과 대조했다. 별도 원장 38개(장애 대조 포함)의 18,277 수락과 4 거절을 LAPACK 대역 LU로 재계산했다. 잘못된 수락 0, 최대 한 단계 상태 차이 1.049×10⁻¹², 재계산 η∞ 최대 3.297×10⁻¹⁶. 236개 모두에 원장 기록 비용을 부과하지 않았다. |

## 재현과 보존

Linux + sm_86용 측정 명령이다. 다른 작업을 멈추거나 호스트를 초기화하지 않는다. 여유 메모리와 공유 잠금을 존중한다. 최초 두 실행 요청이 다른 GPU 이용자로 인해 보류된 사실도 `OPERATIONS.json`에 기록했다. 실제 공유 측정은 HDD 예약과 GPU 공유 읽기 잠금을 사용했다. 사전 측정한 3개 격자의 참조해와 P56 바이너리는 기존 해시로 재사용했다. 실행기와 라이브러리는 입력 보고서의 이름을 유지한다. 컴파일러가 달라져 바이트가 바뀌면 새 교정부터 수행하고 P56 이전 해시를 대신 주장하지 않는다.

```bash
set -eu
export PYTHONPATH="$PWD/src:$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p bin refs data
g++ -std=c++20 -O3 -DNDEBUG -march=native -ffp-contract=off -Wall -Wextra benchmarks/p57_cohort.cpp -pthread -ldl -o bin/cohort57
nvcc -std=c++17 -O3 --fmad=false -gencode arch=compute_86,code=sm_86 -Xptxas=-v -Xcompiler=-fPIC --shared benchmarks/p57_cuda.cu -o bin/p57.so
nvcc -std=c++17 -O3 --fmad=false -gencode arch=compute_86,code=sm_86 tests/cuda/test_p57_cached.cu -o bin/check57
bin/check57
for n in 4096 8192 10240 12288 14336 16384; do python -B -m benchmarks.p57_reference "$n" refs; done
common=(--refs refs --binary bin/cohort57 --library bin/p57.so)
for stage in campaign shadows; do
  python -B -m benchmarks.p57_campaign "$stage" "${common[@]}" --out data/series
done
python -B -m benchmarks.p57_review "${common[@]}" --out data/series --report data/reviewed.json
for n in 6144 7168; do python -B -m benchmarks.p57_reference "$n" refs; done
# Supply the original bin/cohort and bin/p56.so as pinned by the P56 report.
prior=research/p56_schur_pi_20270101/RESULTS.json
ext=(--primary data/series --out data/follow --old_binary bin/cohort --old_lib bin/p56.so --old_report "$prior")
python -B -m benchmarks.p57_refine "${common[@]}" "${ext[@]}"
python -B -m benchmarks.p57_validate_refine "${common[@]}" "${ext[@]}" --report_primary data/reviewed.json --report data/follow.json
strict=(--out data/strict --main data/reviewed.json --refined data/follow.json)
python -B -m benchmarks.p57_strict "${common[@]}" "${strict[@]}"
python -B -m benchmarks.p57_strict "${common[@]}" "${strict[@]}" --report data/strict.json
```

컬렉션에는 `reviewed.json`을 RESULTS.json, `follow.json`을 REFINEMENT.json, `strict.json`을 STRICT.json으로 보존했다. 소형 재검산은 `python -B -m pytest -p no:cacheprovider -q tests/test_p57_timing.py tests/test_p57_replay.py tests/test_p56_evidence.py`로 실행한다. 네이티브 fixture는 `build-verify`의 `mosaic_p56_cohort`와 `mosaic_p57_cohort`를 사용한다. CMake CUDA 타깃은 `mosaic_p57_cuda` 및 `mosaic_p57_cached_test`다.

P57은 연구 브랜치 명칭이다. 공개 API, 휠, 정식 DAG와 확인 셀, 병행 브랜치의 상태표는 변경하지 않았다. 표의 해시 결속은 실행 하네스가 담당한다. 단독 네이티브 진입점은 신뢰된 로컬 프로파일을 전제한다. 실제 인계 상한의 초과와 공유 호스트 기권 비용이 남아 **제품 채택은 HOLD**다.
