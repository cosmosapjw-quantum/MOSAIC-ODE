# M10-N03 · 제한 범위 검증

CPU의 극단값 회귀 4건을 재현하고 정규화 제곱합으로 수정했다. 기존 CPU와 독립적인 long double 감축 및 GPU 결과를 대조했다. 선형, Robertson, Van der Pol(100, 1000)의 1,056,588개 활성 성분에서 잔차 최대 0 ULP, WRMS 최대 2 ULP였다. NaN, Inf, 스케일 넘침과 0을 차단했다. 256×4096, 부분 활성과 비정방 배열을 포함한다.

8회 반복한 여섯 구간에서 CUPTI로 관측한 cudaMalloc/cudaFree는 0건이다. 첫 컴파일, 재사용, PTX 손상 후 재생성, 식 변경, 불투명 입력과 자원 오류 복귀를 시험했다. memcheck와 racecheck 오류 0건. 전체 pytest 53개, CPU CTest 5개, CUDA CTest 7개 통과.

재현은 START_KO.md의 빌드 명령과 weaveode_arena_nvrtc_parity --profile을 사용한다. CUDA 모듈과 아레나 소유자는 스트림 완료를 보장해야 한다. 식 언어는 세 RHS 계열로 제한된다. 일반 AST·AD JVP, 임의 Python 콜백 및 GPU 가속률은 검증 범위 밖이다. 이 포트는 후보 평가용이며 스텝을 승인하지 않는다.
