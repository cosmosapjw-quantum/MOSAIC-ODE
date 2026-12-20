# M10-N03 착수 명세 · 단일 IVP 디바이스 런타임

**준비 단계** · 2026-12-20 · [기계 입력](START_SPEC.json) · [R1–R10 및 C1–C10 계약](../../../docs/ssot/mosaic-v1.0-prod-20261214/nodes/M10-N03.md)

첫 질문은 CPU와 같은 이산 인자를 GPU 상주 후보에 적용하면서 매 시도마다 발생하는 할당과 전송을 줄일 수 있는가이다. 이 문서는 실험 전 입력이다. 노드 실행, 세 출력 포트 승인, 솔버 가속 판정은 각각 별도의 증거가 필요하다.

## 진입과 재현

- [실행 원장](../EXECUTION_STATE.json)과 [N01 종결 기록](../N01/NODE_CLOSEOUT.json)에서 두 입력 포트와 헤더를 확인한다. [N02](../N02/REPORT_KO.md)의 CPU 경로는 런타임 오류 복귀에 사용한다. 기존 그래프에 새 의존성을 추가하지 않는다.
- 실행할 때 실제 HEAD와 변경분, CMake 옵션, 컴파일러·드라이버·GPU·LibTorch 버전, 가용 메모리와 저장 공간을 기록한다. 준비 기준 장치는 RTX 3070(sm_86), CUDA 13.5와 LibTorch 2.15.0+cu132다. 하드웨어가 없는 CI에서는 CPU 회귀만 보고한다.
- 실제 GPU 작업 전 고유 소유자로 GPU 작업 표시를 설정하고 작업이 끝나면 같은 소유자만 해제한다. 기존 빌드를 재사용하고 2 GiB 풀 외에 컨텍스트·라이브러리 여유도 확인한다. 할당 불가 시 CPU 복귀를 시험하고 GPU 자격은 미검증으로 남긴다.

## R1–R10 설계 순서

| 단계 | 결정할 내용 | 반증 또는 중단 조건 |
|---|---|---|
| R1–R2 | 기존 후보 우선 배열과 새 차원 우선 슬랩을 [stride 계약](../../../docs/ssot/mosaic-v1.0-prod-20261214/INTERFACES.md)에 따라 구분한다. 생산 이벤트 이후에만 소비하고 모든 소비 완료 이전에는 슬롯을 재사용하지 않는다. | 포인터 불일치, 패딩 변경, 뒤늦은 쓰기 |
| R3–R4 | 순수 산술과 허가된 초등함수만 IR로 낮춘다. JVP 생성도 도함수 권한을 따른다. 미분 허용이 명시되지 않은 경우에는 자동미분을 생성하지 않는다. 캐시 키에 정규 IR, 생성기와 커널 소스 버전, 컴파일 옵션, NVRTC 버전, 아키텍처, 정밀도, ABI 및 레이아웃을 포함한다. | 무허가 미분 호출, 변경된 코드에 과거 PTX 적중 |
| R5–R6 | 원소별 잔차와 WRMS를 따로 검증한다. SoA의 연속 접근과 후보별 차원 감축을 분리해 타일 배치와 warp 감축을 비교한다. | 유효 입력에서 4 ULP 초과, 무효 후보 성공, 교착 |
| R7–R8 | 복사·런치·컴파일·동기화·폴백을 시도별로 합산한다. 불투명 콜백, OOM, PTX 로드 실패 시 미확정 결과를 폐기한다. | 이중 과금, 확정 상태 오염, 권한이 없는 CPU 경로 선택 |
| R9–R10 | 소비자 N04·N05·N06·N09에 뷰 수명과 오류 반환 계약을 넘긴다. | 선행 포트·테스트 기준이 미확정이면 구현 승격 보류 |

## C1–C4 첫 실패와 입력 동결

1. 기계 입력의 공통값과 각 행을 결합한다. 기존 CPU C 함수에 직접 전달하고 상태와 점수를 모두 비교한다. 준비 점검에서 스케일 넘침은 성공과 0, 제곱합 넘침은 성공과 무한대, 제곱 언더플로는 성공과 0(기대값 `1e-200`)을 반환했다. 점수 계산의 결함이며 실제 적분 스텝의 오수락은 확인되지 않았다.
2. 별도 참조는 입력 binary64 값을 정확히 읽어 고정밀로 잔차와 스케일을 계산한다. 실제 계약상 FP64로 표현할 수 없는 스케일은 거절한다. 양의 유한 스케일에서는 최대 절댓값으로 정규화한 제곱합을 사용하고 최종 반올림 후 비교한다. 유효 점수 0은 모든 정규화 잔차가 0인 경우와 최종 반올림이 0인 경우를 구별한다. CPU와 GPU 모두 독립 기준에 대조하고 상호 차이도 검사한다.
3. 선형 감쇠·Robertson·Van der Pol(μ=100,1000)에서 동일 상태·시점·스텝을 사용한다. 저장된 RHS와 융합 평가를 분리해 차이의 원인을 찾는다. NaN과 ±Inf는 테스트 생성 시 활성 상태·RHS에 각각 주입한다. 비활성 후보와 패딩은 쓰기 전후 보호값이 같아야 한다.
4. 레이아웃 픽스처의 활성 상태를 서로 다른 값 `(i+1) + (j+1)/8192`로 채운다. 기존 연속 배열로 변환한 참조와 후보별로 비교한다. 0개·257개 후보, 차원 0·4097, 범위 초과 stride는 런치 전에 거절한다. 실제 C4에서만 RUN.json을 만들고 각 테스트의 시간 상한과 풀 상한을 적용한다.

## C5–C10 구현과 검증

먼저 CPU 참조 결함을 수정하고 기존 v1 호출 및 N01·N02 회귀를 확인한다. 이후 슬랩과 스트림, 제한 IR과 캐시, 융합 커널 순으로 각 실패 테스트를 통과시킨다. 초기화 이후에는 할당 훅으로 디바이스 할당·해제와 호스트 힙 할당을 확인한다. 캐시 미스, 적중, 소스 변경, 손상, CPU 복귀를 각기 독립적으로 실행한다.

다음은 C5에서 테스트 타깃을 등록한 **후** 실행할 명령이다. CUDA에서 실제 계산하지 않았거나 대상 테스트가 없으면 통과로 집계하지 않는다.

```bash
set -e
prefix="$(.venv/bin/python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake -S . -B build-cuda-verify -DCMAKE_BUILD_TYPE=Release \
  -DWEAVEODE_ENABLE_CUDA=ON -DWEAVEODE_ENABLE_NVRTC=ON \
  -DWEAVEODE_ENABLE_LIBTORCH=ON -DCMAKE_PREFIX_PATH="$prefix"
cmake --build build-cuda-verify --target weaveode_arena_nvrtc_parity --parallel 2
ctest --test-dir build-cuda-verify -R arena_nvrtc_parity --no-tests=error --timeout 60 --output-on-failure
for tool in memcheck racecheck; do
  timeout 60s compute-sanitizer --tool "$tool" --error-exitcode 1 ./build-cuda-verify/weaveode_arena_nvrtc_parity
done
```

새니타이저와 별도로 스트림 지연·슬롯 재사용을 주입하고 이벤트 순서를 검사한다. C9에서 독립 리뷰와 지적 사항 재검증을 마친다. C10에서만 REPORT_KO.md, FP64_PARITY_REPORT.json, NODE_CLOSEOUT.json과 원장을 근거에 맞게 확정한다. 시간 초과·미실행·단순 브리지 성공만으로 포트를 공개하지 않는다.
