# 로컬 에이전트 인계 · S01을 중단하지 않는 S06 연구 통합

## 복사할 지시문

> 기존 S01 작업과 다른 연구를 유지하라. 전용 호스트, 유휴 GPU나 별도 clean room을 의무화하지 않는다. `research/s06-cold-ivp-20261230`을 fetch만 한 다음 `research/s06_cold_ivp_20261230/README.md`와 이 문서를 읽어라. 실행 도중인 체크아웃의 HEAD·소스·결과 경로를 바꾸지 말고 현재 분기의 S02·S04·S05 변경과 차이를 대조한다. 시간 측정에 쓴 코드 tree는 `572dd29a87522a90b51042ff6b4e29cc50065ab7`이다. 합칠 때 과거 측정을 새 바이너리 증거로 쓰지 않는다. 먼저 실패 후 수락 수·초기화 실패·감사 인계 경계와 검산기 회귀 시험을 가져오고, 대칭 축약을 두 CPU 팔에 동등하게 연결한다. RODAS 혼합 소거는 CPU 참조 코드다. 자격이 있는 자동 GPU 순가속은 아직 없다. 정식 S06은 S02·S04·S05 달성 뒤 같은 소스로 다시 측정한다. 실장치 가용성만 해당 측정의 조건이다. 아직 없는 GPU 결과를 합성하지 말고 병행 가능한 CPU·분석 작업을 계속한다. S07·S09, 병합·태그·배포는 이 인계로 승인되지 않는다.

## 진단 결과 읽기

```bash
git fetch origin refs/heads/research/s06-cold-ivp-20261230:refs/remotes/origin/research/s06-cold-ivp-20261230
ref=refs/remotes/origin/research/s06-cold-ivp-20261230
git rev-parse "$ref"
git merge-base --is-ancestor 2b2f9f12c3ba76c54f8210e595b5cb5fa23abf8a "$ref"
git show "$ref":research/s06_cold_ivp_20261230/README.md
git diff --stat HEAD..."$ref"
git status --short --branch
```

공통 기준 commit은 `56c7211db6dcdbc6ab5108feb6dbf6e4ad83eceb`다. 병렬 연구에서 원격 분기를 읽기만 해도 충분하다. 필요한 파일을 합치는 시점에는 충돌이 없는지 확인한다. 시간 측정 중 같은 트리에서 커밋하면 result_store의 신원 검사가 중단될 수 있다. 실행별 출력 폴더와 빌드 경로를 분리하고 동일 파일을 수정할 작업만 시간상 나눈다. 다른 프로젝트 중지, GPU reset, 전력·클럭 변경, 전체 캐시 비우기는 필요 없다.

## CPU에서 재현

다음 명령은 연구 코드가 들어 있는 체크아웃에서 실행한다. 동일한 빌드가 있으면 재사용한다. 저장소의 빌드·저장공간 조건을 확인하고, 로컬의 다른 작업이 build-verify를 사용 중이면 전용 경로에서 동일 타깃을 빌드한다. pytest 네이티브 fixture는 build-verify가 기본이므로 경로가 다르면 해당 대상의 미실행 여부를 따로 확인한다. 여기서 사용한 실행기에는 git research 확장이 없었다.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
D=research/s06_cold_ivp_20261230
RUN=$(mktemp -d "${TMPDIR:-/tmp}/mosaic-s06.XXXXXXXX")
echo "$RUN"
python3 -B -m benchmarks.s06_pairs --archive "$D/pairs" >"$RUN/published.json"
python3 -B -m benchmarks.s06_cold_floor >"$RUN/floor.json"
python3 -B -m benchmarks.calibrate_v10q_cost --verify
python3 -B tools/validate_mosaic_shared.py --self-test
B="${MOSAIC_S06_BUILD:-build-verify}"
if [ ! -x "$B/mosaic_cohort_cowork_v10p" ]; then
  cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$B" --target mosaic_cohort_cowork_v10p --parallel 1
fi
exe="$B/mosaic_cohort_cowork_v10p"
sha256sum "$exe"
python3 -B -m pytest -p no:cacheprovider -q -ra tests/test_s06*.py tests/test_shared_probe.py
python3 -B -m benchmarks.s06_cpu_science --binary "$exe" --out "$RUN/science" >"$RUN/cpu.json"
python3 -B -m benchmarks.s06_block_cr --binary "$exe" --out "$RUN/block" >"$RUN/cr.json"
```

이 두 CLI는 비어 있는 새 출력 경로를 요구한다. 원본 및 실패한 실행을 덮어쓰지 않는다. 12셀에서 지표·오차·기준해·101개 출력과 각 스텝을 확인한다. 같은 컴파일러라도 바이트가 다르면 새로운 시험으로 기록한다. 기존 통계의 재집계와 신규 시간 측정을 별도 보관한다. 원본 ZIP의 index.json은 논리 경로를 raw/ 아래 SHA-256 이름으로 연결한다. 각 파일의 stem과 SHA-256이 일치해야 한다. 실행본과 대조할 때 두 시범군은 제외한다.

### 시간 비교가 필요할 때만

아래 코드는 두 구간을 새로 측정한다. 4블록씩 새 결과를 만들며 기존 증거와 합치지 않는다. 첫 구간에 없던 프로세스 CPU 시간 필드가 현재 코드로는 양쪽에 남는다. 시간 비율의 분자는 A이며 1보다 클 때 B가 빠르다.

```bash
measure_window() {
  local phase=$1 seed=$2 grids=$3 tolerances=$4 modes=$5
  local i power mode
  for i in $grids; do
    for power in $tolerances; do
      for mode in $modes; do
        python3 -B -m benchmarks.shared_probe --binary "$exe" --blocks 4 --keep-ledgers \
          --mode "$mode" --seed "$seed" --cell "cal-$i:1e-$power" \
          --out "$RUN/$phase/$mode/cal-${i}_1e-$power"
      done
    done
  done
}
measure_window primary 20261230 "2 3" "04 06 08" "cpu-orbit orbit-control"
measure_window reverse 20261248 "3 2" "08 06 04" "orbit-control cpu-orbit"
python3 -B -m benchmarks.s06_pairs --primary "$RUN/primary" --reverse "$RUN/reverse" \
  --archive "$RUN/portable" >"$RUN/new-summary.json"
```

## 집중할 실제 장치 실험

아래 항목은 S06 안의 실험 순서다. 고정 DAG의 노드를 추가하거나 판정 문턱을 바꾸지 않는다.

1. **동일 대조**. 현재 후보는 CPU 기권·A용 선택 기능이다. 이를 동일하게 적용한 최적 A와 B의 CPU 접두부를 먼저 만든다. B에서 장치로 인계하려면 궤도 상태, FSAL, 직전 오차·제안 h, 다음 출력 번호, 시각, 출력 스냅숏을 원공간으로 복원하고 CUDA 수락 이력과 맞춘다. 인계로 제어기가 재시작되면 경로 차이와 비용을 기록한다. 현재 코드는 축약과 GPU 동시 플래그를 거부한다.
2. **첫 호출 분해**. 같은 환경의 새 프로세스에서 capability 질의, 동반 라이브러리, 최초 runtime, occupancy 3종, context/stream, pinned·device 메모리, 첫 전송과 launch, 동기화·최종 복사·회수를 구간별로 계측한다. 비사용 family의 occupancy 조회 생략만 먼저 절제한다. 앞에서 줄어든 시간이 첫 launch로 이동하는지 확인한다. 중첩은 총 벽시계로 판정하고 구간 합을 쓰지 않는다. $I_{min}>0.8 C_{max}$가 유지되면 해당 구성에서 GPU 본체 최적화만으로 해결된다는 가설을 닫는다.
3. **강성 분리**. 인수분해, 8회 RHS, Schur 보정, barrier, 후방오차·전송 비중을 나눈다. 현재 1024차 예산에서는 [필요 비중](README.md)을 우선 확인한다. 비용 근거가 있을 때만 32블록 CR/PCR을 별도 비교한다. 안전한 피벗 LU 복귀와 전체 적응 궤적을 확인한다. 오차와 거절 이력이 바뀌면 동일 정확도 매칭을 다시 검사한다.
4. **두 독립 경로**. 한 프로세스에는 한 IVP만 둔다. GPU 1개 작업 단위씩 진행하고 부하·메모리 부족 시 해당 블록만 연기한다. serial-gpu와 overlap-cowork는 강제 진단이다. 자동 실행은 공개 API에서 실제 권한과 사전 비용 추정으로 결정해야 한다. 현재 integrated_driver의 상수 비용·eligibility 덮어쓰기를 고친 후 대조한다. 과거 최종 스텝 수나 확인값으로 분기하지 않는다.
5. **정식 판정**. 정식 선행 노드들을 충족한 후 4×3셀에서 모드별 3회 이상, 별도 시간대의 보류 블록을 기록한다. GPU transfer·kernel·실제 suffix와 handoff 양의 진척, 무주입·무폴백·오수락 0, 두 오차 매칭이 필요하다. 감사의 강제 접두 재현은 자연 인계 횟수에 산입하지 않는다. 직렬은 $\max(\max T,I_{hi}+G_{hi}+D_{hi})$, 중첩은 $\max T$를 각각 $0.8\min C$와 비교한다.
6. **예측과 중단**. [screen](../../benchmarks/s06_cold_floor.py)은 한 family의 같은 route·build·host에 대해 6셀의 과거 적합 자료와 해당 셀의 별도 보류 기록을 요구한다. 시간·격자·허용오차·방법을 해시에 묶는다. 대상 셀을 제외한 5셀의 두 차원 수준별 평균과 합동 잔차분산, 자유도 3의 t 예측구간으로 CPU 하한과 GPU 상한을 계산한다. 직렬 성분합에도 따로 적용한다. 동일 경로가 부족하거나 구간 피복·무결성에 문제가 있으면 기권한다. 현재 교정은 DOPRI5와 Tsit5가 섞여 있어 이 조건을 만족하는 동일 경로 전수 자료가 새로 필요하다. 작은 표본·등분산 가정은 실측 피복을 대체하지 않는다. 이 함수에는 장치 실행과 정책 반영 권한이 없다.
7. **종결**. 교정·보류·예측 모두에서 같은 셀·경로가 살아남지 못하면 기존 규칙대로 해당 범위 기각과 부족 ms를 보존한다. S07·S09를 열지 않는다. 더 크거나 긴 단일 IVP에서의 손익분기 탐색은 외삽 연구로만 둔다. 기존 12셀 성능과 섞지 않는다. 장기 입력은 먼저 해의 활발한 구간과 출력 의무를 정하고, 시간을 늘려도 평형에 도달해 스텝 수가 포화되는 반례를 검사한다.
