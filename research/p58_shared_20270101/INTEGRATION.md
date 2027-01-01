# 로컬 회복 작업과 연구 경로의 통합

## 무엇을 합쳤는가

로컬 P01–P12가 첫 부모이며 P56–P58은 두 번째 부모에 있다. P12의 수치 시험, 비용 판정, 배포·롤백 기록과 P58의 장치 구현·측정·응용을 한 트리에서 빌드한다. P08의 교정 분모를 늘리지 않았다. 통합 평가기는 공식 P12 판정을 직접 다시 호출하고, 별도로 추가 증거들의 입력·출력·시계·수락 지문을 대조한다. 정식 패키지 평가에는 기존 P11 manifest와 P12 replay receipt의 고정 SHA가 필요하다. 두 파일을 생략하면 현재 패키지 재평가 여부와 과거 판정을 분리한다. 이전 wheel의 재현 기록은 통합본을 새로 패키징했다는 뜻이 아니다.

|융합에서 확인한 전제|실행과 결과|
|---|---|
|R1 두 이력이 공동 기준 `877a16d7b2c4413a9e2263780d4467ab40c1ae61`을 가진다.|C1 CMake가 유일한 공통 변경 경로였다. 양쪽 시험을 모두 등록하고 신규 진단은 opt-in으로 유지했다.|
|R2 P03의 기존 CLI는 정해진 차원만 허용한다.|C2 [확장 진단](../../benchmarks/p58_recovery.cpp)은 해당 소스의 시스템 생성과 `run_cpu_solve`를 호출한다. 공식 CLI와 12개 셀은 그대로다.|
|R3 P03은 기존 대역 RODAS5P, A는 구조화된 블록 CPU다. 같은 초기 벡터와 101개 출력이 필요하다.|C3 [36개 프로세스](FUSION.json)에서 PAB, BAP, ABP, PBA를 실행했다. A/B 선후는 균형을 맞췄다. 세 경로의 모든 순열을 균등하게 측정하지는 않았다.|
|R4 입력 허용오차가 같아도 오차 분포가 다를 수 있다.|C4 P03은 보통 수락 381회, A/B는 481회다. rtol=1e−9에서 두 오차가 P03 약 1.20e−9·2.75e−9, A 약 5.10e−10·1.18e−9이므로 P03 대비 속도비는 공란이다.|
|R5 P03 두 오차가 허용오차에 국소 비례한다고 가정하면 두 로그 오차 차의 제곱합을 최소화하는 배수는 $\sqrt{e_{A1}e_{A2}/(e_{P1}e_{P2})}$다.|C5 4096만 사용해 P03 rtol=4.2774058320230893e−10, atol=rtol/100으로 한 번 고정했다. 8192·12288에서 [24개 새 프로세스](TRANSFER.json)를 측정했다. 앞 시험의 두 격자 결과를 이미 보았으므로 블라인드 확인으로 세지 않았다.|
|R6 각 오차의 참조 불일치 d에 대해 $(\max(e_A,e_P)+d)/(\min(e_A,e_P)-d)\le1.25$여야 한다. 목표, 불일치, 양의 분모 조건도 그대로 둔다.|C6 P03의 상대 L₂가 약 5.37e−10까지 내려왔지만 원래 d≈4.5e−11에서 비교 불합격이었다. 이 결과는 보존했다.|
|R7 참조 정밀도에 대한 민감도는 같은 출력으로만 비교할 수 있다.|C7 [별도 사후 검산](RESOLUTION.json)은 SciPy BDF와 Radau 허용오차를 1e−13·1e−15로 줄였다. 두 격자의 d는 각각 약 6.58e−12와 6.57e−12가 됐다. 원래 P03은 계속 불합격, 보정한 P03만 비교 가능하다. 새 시간 표본 수는 0이다. 참조 간 차이는 엄밀한 참해 오차 상계가 아니다.|
|R8 P58의 시도 지문에는 거부도 포함된다. P02와 P06은 수락된 전 상태를 사용한다.|C8 [네이티브](../../benchmarks/p58_chain.cpp)는 P06 StepFingerprintChain을 실제 분기 지점에서 저장·복원한다. [Python](../../benchmarks/p58_chain.py)은 P02 구현으로 처음부터 다시 계산한다. 28개 원장 모두 접두·최종값이 일치했다. 실제 `sizeof(mosaic_traj_handoff_state)`는 해당 빌드에서 **96 B**다. 과거 심사표의 128 B를 이 구조체 크기로 사용하지 않는다.|
|R9 같은 수락 지문만으로 제어기 호환성을 판정할 수 없다.|C9 P58의 자체 PI 제안폭·직전 오차·거절 상태와 패킷을 별도로 검사한다. P06의 누적 상태와 offset만 감사 목적으로 넘긴다. `handoff_active=0`이다. P03 제어기를 적분 도중 P58로 바꾸는 경로는 활성화하지 않았다.|
|R10 제품 판정은 고정 경로의 증거로만 바꿀 수 있다.|C10 [통합 판정기](../../tools/evaluate_p58_integration.py)는 P08 반증, P09·10 차단, P12 HOLD, 실행·배포 권한 없음과 상위 영수증을 확인한다. 연구용 승리를 자동 승격시키지 않는다.|

### 통합본 외부 시간

P는 로컬 P03, A와 B는 통합본의 개선된 블록 CPU와 강제 GPU 인계다. 단위는 ms다. A/B는 동일 오차 기준을 모든 행에서 만족했다. 보정 P03 대비 배수는 더 정밀한 참조해에 따른 사후 비교에서만 제시한다. P03의 후속 검사는 101개 출력과 각 구간 끝에서 읽은 역오차를 사용한다. 이 확장 격자에서 P03 전 스텝을 새로 인증한 결과는 아니다.

|조건|N|P|A|B|A/B|B 승수|B 엄격 20%|
|---|---:|---:|---:|---:|---:|---:|---|
|동일 허용오차|4096|619.696|263.497|345.191|0.763|0/4|미달|
|동일 허용오차|8192|1217.074|542.980|475.558|1.142|4/4|미달|
|동일 허용오차|12288|1827.880|790.121|548.123|1.442|4/4|충족|
|P03 보정|8192|1434.077|551.338|508.193|1.085|3/4|미달|
|P03 보정|12288|2235.819|803.911|565.725|1.421|4/4|충족|

사후 정밀 참조해로 같은 출력 바이트와 시계를 다시 판정할 때 보정 P03 대비 A의 속도비는 2.601과 2.781이다. P03 대비 B의 배수 2.822와 3.952에는 CPU 해법 차이도 포함된다. GPU의 추가 이득은 표의 A/B를 사용한다. 여기서 B는 강제 경로다. 자동 선택에 관한 결과는 [별도 시험](README.md)에 있다.

## 실행

Linux, Python 3.12, NumPy·SciPy, gcc 13, nvcc 13.5, OpenBLAS, SM86 환경에서 작업했다. 출력 폴더는 새 경로를 준다. 저장소 루트에서 다음을 실행한다.

~~~sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmake -S . -B build-verify -DMOSAIC_P58_RESEARCH=ON -DCMAKE_BUILD_TYPE=Release
cmake -S . -B build-cuda-verify -DWEAVEODE_ENABLE_CUDA=ON -DMOSAIC_P58_RESEARCH=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-verify -j2
cmake --build build-cuda-verify -j2
python -B -m tools.evaluate_p58_integration
python -B -m pytest -p no:cacheprovider -q tests/test_p58*.py
~~~

P58의 최초 timing 바이너리는 아래 직접 빌드를 사용했다. P57 대비 비교용 `bin/p57.so`는 [P57 명령](../p57_cold_crossover_20270101/README.md)을 사용한다. `cohort58`은 초기 연구에서 건수 하한 3의 실행 파일이었다. 독립 감사 후 상한 없는 프로필을 거절하도록 4–8로 강화한 것이 `guard`와 현재 소스다. 유효 데이터의 건수는 4–8이다. 재실행 바이너리의 바이트가 같다고 가정하지 않는다.

~~~sh
mkdir -p bin refs
for n in 1536 2048 3072 4096 6144 8192 12288 16384; do
    python -B -m benchmarks.p58_reference "$n" refs
done
g++ -std=c++20 -O3 -DNDEBUG -march=native -ffp-contract=off -Wall -Wextra -DMOSAIC_P58 benchmarks/p57_cohort.cpp -pthread -ldl -o bin/guard
nvcc -std=c++17 -O3 --fmad=false -gencode arch=compute_86,code=sm_86 -Xcompiler=-fPIC --shared benchmarks/p58_small.cu -o bin/p58.so
nvcc -DMOSAIC_P58_REGISTER -std=c++17 -O3 --fmad=false -gencode arch=compute_86,code=sm_86 -Xcompiler=-fPIC --shared benchmarks/p58_small.cu -o bin/reg.so
cold=(--binary bin/guard --library bin/p58.so --old bin/p57.so --refs refs --out newseries)
python -B -m benchmarks.p58_campaign campaign "${cold[@]}"
python -B -m benchmarks.p58_campaign shadows "${cold[@]}"
python -B -m benchmarks.p58_review "${cold[@]}" --report newreview
python -B -m benchmarks.p58_guard --binary bin/guard --library bin/reg.so --old bin/p58.so --refs refs --out newguard
python -B -m benchmarks.p58_geo --cpu build-verify/mosaic_p58_geo_cpu --gpu build-cuda-verify/mosaic_p58_geo_gpu --out newgeo.json
python -B -m benchmarks.p58_fusion --recovery build-verify/mosaic_p58_recovery --binary build-verify/mosaic_p58_cohort --library build-cuda-verify/libmosaic_p58_register.so --refs refs --out newfusion
~~~

대조 검증은 저장된 원장과 바이너리 식별자를 요구한다. 새 측정은 별도 자료로 보관한다. 과거 영수증을 새 바이너리로 덮어쓰지 않는다. 원장의 압축 전 크기는 약 1.6 GiB이므로 Git에는 지문과 재검산 결과만 포함한다. 원래 실행 환경에서는 다음을 사용한다.

~~~sh
python -B -m benchmarks.p58_chain --binary build-verify/mosaic_p58_chain --folder "$SERIES" --out newchain.json
python -B -m benchmarks.p58_transfer --recovery build-verify/mosaic_p58_transfer --binary build-verify/mosaic_p58_cohort --library build-cuda-verify/libmosaic_p58_register.so --refs refs --out newtransfer
python -B -m benchmarks.p58_resolution --recovery build-verify/mosaic_p58_recovery --transfer build-verify/mosaic_p58_transfer --series "$SERIES" --refs "$TIGHT_REFS" --out newresolution.json
python -B -m tools.evaluate_p58_integration --package-manifest "$RECOVERY/P11/package_manifest.json" --replay-receipt "$RECOVERY/P12/replay_receipt.json"
~~~

`TIGHT_REFS`는 `benchmarks.p58_resolution.generate`로 두 격자에 대해 만든다. `SERIES`는 당시 cold 원장 경로다. 처음 검사에서 제어 실험 파일명이 P57의 태그와 달라 거절된 사례가 있었다. 원래 파일명, 역할, 코드와 SHA를 확인한 후 어댑터에서 의미가 같은 태그를 명시적으로 매핑했다. 원자료를 수정하지 않았다. 28개 원장에서 LAPACK 재검산 수락 13,467회, 거절 4회, 오수락 0회였다. 외부 프로필 건수, 기권 이력 변조, 재생 실패 위장도 회귀시험으로 차단했다.
