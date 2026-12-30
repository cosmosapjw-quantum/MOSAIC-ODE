# S06 CUDA 재현과 로컬 인계

[연구 판정](README.md) · [정식 개발 계약](../../docs/ssot/mosaic-shared-20261230/DEVELOPMENT_PLAN_KO.md)

## 로컬 에이전트에게 전달할 지시문

> 진행 중인 S01 이후 작업을 그대로 유지한다. `research/s06-cold-ivp-20261230`에서 `research/s06_cuda_20261230/README.md`와 이 파일을 읽고 작업 중인 `benchmarks/run_shared_cost.py`, S05·S06 증거 경로와의 차이를 먼저 확인하라. 지금은 코드를 병합하거나 공식 COST.json을 대체하지 않는다. 공유 GPU의 12셀에서 직렬 순가속 0/264, 중첩 자연 인계 0/48이다. GPU 준비를 시작하지 않는 CPU 경로를 기본으로 두고 대칭이 확인된 ERK의 D4 가중 축약을 비교 양팔에 동일하게 반영한다. 중첩 시 축약 접두부를 원공간으로 복원하고 제안 h, 제어기 재시작, 조밀 출력 인덱스, 폴백과 원장 연속성을 검사하라. 통합 전후의 단일 CTA 실험 플래그는 기본 OFF이며 실험 전용 reserved 표식은 정식 ABI 검토 없이 노출하지 않는다. 같은 검사량의 PCR8과 비교하고 초기화·종료·호스트 회수까지 계상하라. 기존 12셀에서는 보류 구간 진입 근거가 없다. 신규 빌드에 대해 S02·S04·S05와 영향을 받는 S03 회귀를 확인한 뒤 공식 계약의 LOCO·보류 검증을 독립적으로 시행하라. 0셀이면 결손 ms와 경로를 남기고 S07·S09 진입을 차단하라. 다른 연구를 중지시키거나 clean room을 기다릴 필요가 없다. 병합·배포·태그는 수행하지 않는다.

## 신원과 변경 범위

| 이력 | GitHub commit |
|---|---|
| 개선 CPU와 기준 코드 | [4a589c36](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/4a589c361057f50f2480baf8a33054cbfb046cad) |
| 실험 전 이론 | [4443601f](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/4443601fb5481bbddbdc9a932bc863984fc79527) |
| 측정에 쓴 CUDA 및 호스트 코드 | [2a05e171](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/2a05e1715747b08bce8534fa37dee5ef81e46c65) · tree `66be7c667b90ed558ac7a5cf9b0a2f500aa448ea` |
| 직렬 실험·재생 | [0656c37f](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/0656c37ffdcd12362ad710a3afc86a6ec04eaa1a) |
| 대조·안전성 | [5280ac85](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/5280ac85cbdf754469e17bbba27c49e31f709431) |
| 드라이버 분리·집계 | [c0f4ec86](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/c0f4ec868316b7b58b12961e26efc9e6482c563e) |
| 중첩 측정과 마지막 코드 | [da42ae8a](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/commit/da42ae8a43e9851643ade3ce0d9efcd26d5858ea) · tree `9d09739cc7b89aee55ce1f30353eb52efda05a9c` |

실제 장치 빌드는 기준 core와 변경 없는 companion 오브젝트를 재사용하고 변경된 CUDA 단위와 호스트 실행기만 교체했다. 바이너리 해시는 [INDEPENDENT.json](INDEPENDENT.json)과 [CONTROLS.json](CONTROLS.json)에 있다. 수집 중 판정기 SHA-256 `61ed263d9a1af5e734dcfa69a18670d0063b046c63103ea96ab1fe2a55db5534` 이후 압축 원본 검증을 포함한 판정기 `5857564cf02df71e92e1d9e8e392c4410dcc4d239375cb7883c1b7de8382226c`로 같은 원본을 다시 검사했다. 실제 수집 스크립트 해시는 각 실험 설계 파일에 있다. 별도 실험 디렉터리를 사용했고 로컬 통합 분기의 HEAD와 실행 파일을 바꾸지 않았다.

## 재측정 없이 확인

저장소 루트에서 실행한다. 원본이 없는 환경에서 `raw_digest_pairs=0`은 예상 결과다. 재집계가 새 장치 측정을 뜻하지 않는다.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=research/s06_cuda_20261230
R=$(mktemp -d "${TMPDIR:-/tmp}/mosaic-s06.XXXXXXXX")
printf '%s\n' "$R"
python3 -B -m benchmarks.s06_independent "$D/data" --self-test > "$R/review.json"
python3 -B -m benchmarks.s06_results > "$R/results.json"
python3 -B -m benchmarks.s06_controls --out "$D/data" --audit "$D/data"
python3 -B -m benchmarks.s06_context "$D/data/driver.jsonl"
python3 -B -m benchmarks.s06_overlap "$D/overlap" --audit "$D/data/audit.jsonl"
python3 -B -m pytest -p no:cacheprovider -q tests/test_s06_independent.py tests/test_s06_cuda_evidence.py
python3 -B tools/validate_mosaic_shared.py --self-test
python3 -B tools/validate_mosaic_v10q.py
python3 -B harness/tools/validate_harness.py
```

연구용 CPU 실행기 Python 3.12에서 전체 pytest 412 통과, GPU 빌드를 요구한 기존 7건 미실행, anyio 폐기 예정 API 경고 1건, Release CTest 10/10. 공유·Q 구조 및 하네스 검증도 실행했다. 위에 기록한 별도 실장치 검사가 미실행 7건을 대체하지 않는다.

로컬 백업 디스크의 전용 영역 두 곳에 압축 파일을 만들었다. 각 파일 내부의 `SHA256SUMS.json`을 원본과 대조하고 CRC와 개별 SHA-256도 재검사했다. 경로는 백업 루트 기준이다. 원본 파일은 Git에 중복 저장하지 않았다.

| 보관 경로 | 내용 | 바이트 | SHA-256 |
|---|---|---:|---|
| `MOSAIC-ODE-S06-4a589c36/latest.zip` | 원장·출력 48쌍, 빌드 로그, 검사 기록 등 144개 | 102687100 | `4e45e4afe418598375eed803672ce5b4240cd37ca9b555eb8a0fb745cc2a703f` |
| `MOSAIC-ODE-S06-4a589c36-overlap/latest.zip` | 중첩 원장 12개, 드라이버 기록 등 20개 | 34340444 | `dd905b23d2c55b5cfc79d0b811afb24ea416c8fd350209503e812c7d877da7af` |

첫 ZIP의 `audit1`을 보관용 경로에 풀고 `python3 -B -m benchmarks.s06_independent "$D/data" --raw "$RAW/audit1" --self-test`로 48쌍을 다시 검증한다. 이 명령은 바이트, 유한성 및 헤더를 검증한다. 원식으로 상태를 재계산하려면 아래 audit을 실행한다.

## 같은 장치에서 새로 측정하는 경우

위의 환경변수와 전용 `R` 경로를 사용한다. 다른 연구와 동시에 실행할 수 있다. 기존 빌드·결과 디렉터리와 겹치지 않도록 한다. 아래는 Linux, CMake Unix Makefiles, NVIDIA sm_86용 재현 명령이다. 컴파일러·경로·빌드 방식이 바뀌면 새로운 증거로 기록한다. CUDA 대상은 장치 파일별 `--fmad=false`를 사용한다. 실험 시 소스 파일을 덮어쓰지 않는다.

```bash
set -euo pipefail
B="$R/build"
cmake -S . -B "$B" -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE=Release \
  -DWEAVEODE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real \
  -DMOSAIC_S06_PROFILE_INIT=ON -DMOSAIC_S06_LEAN_INIT=OFF -DMOSAIC_S06_HYBRID=OFF
cmake --build "$B" --parallel 2 --target mosaic_cohort_cowork_v10p mosaic_cuda_fast weaveode_device_trajectory_kernels
cp "$B/mosaic_cohort_cowork_v10p" "$B/s06"
cp "$B/libmosaic_cuda_fast.so" "$B/P.so"
for k in L H LH; do
  lean=OFF
  hybrid=OFF
  if [[ "$k" == *L* ]]; then lean=ON; fi
  if [[ "$k" == *H* ]]; then hybrid=ON; fi
  cmake -S . -B "$B" -DMOSAIC_S06_LEAN_INIT="$lean" -DMOSAIC_S06_HYBRID="$hybrid"
  cmake --build "$B" --parallel 1 --target mosaic_cuda_fast
  cp "$B/libmosaic_cuda_fast.so" "$B/$k.so"
done
python3 -B -m benchmarks.s06_pcr8_control --out "$B/pcr8.cu"
nvcc -Dmosaic_cuda_fast_EXPORTS -Iinclude -Icuda -O3 -DNDEBUG -std=c++20 \
  --generate-code=arch=compute_86,code=sm_86 -Xcompiler=-fPIC -Xcompiler=-fvisibility=hidden \
  --fmad=false -DMOSAIC_S06_PROFILE_INIT=1 -DMOSAIC_S06_LEAN_INIT=1 \
  -c "$B/pcr8.cu" -o "$B/L8.o"
(
  cd "$B"
  link=CMakeFiles/mosaic_cuda_fast.dir/link.txt
  grep -Fq 'CMakeFiles/mosaic_cuda_fast.dir/cuda/device_trajectory_kernels.cu.o' "$link"
  grep -Fq -- '-o libmosaic_cuda_fast.so' "$link"
  sed -e 's|CMakeFiles/mosaic_cuda_fast.dir/cuda/device_trajectory_kernels.cu.o|L8.o|' \
      -e 's|-o libmosaic_cuda_fast.so|-o L8.so|' "$link" > L8.link
  bash L8.link
  sha256sum s06 P.so L.so H.so LH.so L8.so > versions.sha256
  sha256sum -c versions.sha256
)
nvcc -std=c++20 --fmad=false -arch=sm_86 -Icuda -Iinclude tests/cuda/test_s06_block_cr.cu -o "$B/s06check"
"$B/s06check"
for tool in memcheck initcheck synccheck racecheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 91 "$B/s06check"
done
for k in L LH; do
  mkdir "$R/discovery-$k"
  cp "$B/weaveode_device_trajectory_kernels" "$R/discovery-$k/"
  cp "$B/$k.so" "$R/discovery-$k/libmosaic_cuda_fast.so"
  MOSAIC_CUDA_FAST_LIB="$R/discovery-$k/libmosaic_cuda_fast.so" \
    "$R/discovery-$k/weaveode_device_trajectory_kernels" --sanitizer
done
for i in 0 1 2 3; do
  k=LH
  if (( i >= 2 )); then k=L; fi
  read -r route rt at < <(python3 -B -c "from benchmarks.s06_independent import grid; c=grid()['cal-$i:1e-04']; print(c['route'],c['rtol'],c['atol'])")
  compute-sanitizer --tool memcheck --error-exitcode 91 --log-file "$R/cal$i.log" \
    "$B/s06" --cal-case "$i" --phase cold --route "$route" --rtol "$rt" --atol "$at" \
    --arm B --cold-mode serial-gpu --lib "$B/$k.so" > "$R/cal$i.bin" 2> "$R/cal$i.json"
done
```

기본 CUDA 환경에서 시작한다. 계측 패스의 trace는 시간 측정 프로세스와 분리한다. 중앙값과 역순 결과, 실패한 셀을 함께 보존한다.

```bash
python3 -B -m benchmarks.s06_device timed --build "$B" --out "$R/time"
python3 -B -m benchmarks.s06_device audit --build "$B" --out "$R/audit" --data "$R/time"
python3 -B -m benchmarks.s06_device profile --build "$B" --out "$R/profile"
cp "$R/audit/audit.jsonl" "$R/time/"
python3 -B -m benchmarks.s06_independent "$R/time" --raw "$R/audit" --self-test > "$R/independent.json"
python3 -B -m benchmarks.s06_controls --build "$B" --audit "$R/audit" --out "$R/controls"
g++ -std=c++20 -O3 -I/usr/local/cuda/include benchmarks/s06_primary_context.cpp -lcuda -o "$B/context"
python3 -B -m benchmarks.s06_context "$R/driver.jsonl" --exe "$B/context"
python3 -B -m benchmarks.s06_overlap "$R/overlap" --audit "$R/audit/audit.jsonl" --build "$B"
```

중첩 명령은 측정이 끝나기 전 감사 원장을 쓰지 않는다. `--audit-prefix`는 재생에만 사용한다. 새 실행에서 실제 인계가 일어나면 요약된 팔 정보만으로 경로 승인을 내리지 않는다. 원본 장치 표식과 경계의 전체 상태·제어기·스텝 원장·안전성 검사를 추가로 보존해야 한다.
