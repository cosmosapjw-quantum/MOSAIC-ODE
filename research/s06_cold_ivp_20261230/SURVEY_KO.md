# 단일 IVP의 초기비와 적분 비용에 관한 조사

2026-12-30 KST. 조사 질문은 **같은 초기값 문제를 푸는 새 프로세스의 첫 결과**가 빨라지는가이다. 입력과 101개 호스트 출력, 오차 기준, 도함수 권한, 실패 후 복귀, 라이브러리·장치 준비와 회수를 고정했다. 한꺼번에 여러 IVP를 풀 때의 처리량, 미리 만든 CUDA 컨텍스트, 반복 실행, GPU 상주 출력, 저정밀도만의 결과에는 이 질문에 대한 증거 가중치를 주지 않았다.

## 자료 범위와 한계

- [검색 후보 목록](SEARCH.tsv)에 Exa 8행, SciSpace 20행, Parallel 10행, 웹 검색 82행을 보존했다. 합계 120행이며 추적 매개변수를 일부 제거한 문자열 기준 서로 다른 URL은 115개다. 중복 논문과 연관성이 낮은 검색 결과도 있다. 제목·초록 및 공개 원전에서 아래 근거를 골랐다. 115편의 독립 논문이나 전 세계 문헌의 완전한 목록으로 해석할 수 없다.
- 검색 주제는 CUDA cold start·lazy loading·primary context, within-method parallelization과 ensemble, stencil tiling·explicit RK fusion, stiff reaction diffusion, block CR/PCR·Thomas, invariant subspace·equitable partition·lumping, 측정 순서와 오차 일치다. 계산량, 적용 조건과 전이 불가능한 조건을 분리했다. 문헌에 나온 배속을 예측 모델에 대입하지 않았다.
- [고정한 저장소](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/tree/56c7211db6dcdbc6ab5108feb6dbf6e4ad83eceb)의 681개 경로를 분류했다. [소스 인덱스](CODE_INDEX.csv)는 그중 C/C++/CUDA, Python, 셸, 빌드·CI·심볼 정의 219개 전부의 Git blob, 76,163줄과 주제별 문자열 출현 수다. 여섯 검색군 중 하나 이상이 일치한 파일은 170개다. 주석·테스트도 포함한다. 실행 흐름은 아래 핵심 함수를 직접 대조했다. 정적 색인이 모든 줄의 의미 검증을 보장하지 않는다. S09 확인 측정값은 탐색과 개발에 쓰지 않았다.
- 소스 인덱스는 기준 tree `d17b9eaa50894d87d87c9646b115aca8d802daea`의 `git ls-tree -r` 결과에서 이름이 CMakeLists.txt·Makefile이거나 확장자가 py, cpp, hpp, cu, cuh, h, c, sh, map, toml, yml, cmake인 blob을 읽었다. UTF-8 splitlines와 아래 정규식의 대소문자 무시 비중첩 일치 수를 기록했다.

| 열 | 정규식 |
|---|---|
| cold | `cold\|cudaGetDevice\|cudaStreamCreate\|cudaMalloc\|dlopen\|workspace_create` |
| routing | `abstain\|gate\|cowork\|handoff\|fallback\|gpu_hi\|cpu_lo` |
| device | `launch\|h2d\|d2h\|cooperativ\|cudaGraph\|halo\|__syncthreads` |
| stiff | `pcr\|tridiag\|rodas\|rosenbrock\|banded` |
| erk | `dopri\|tsit\|erk2d\|gray.scott\|allen.cahn\|dense.output` |
| check | `wrms\|ledger\|replay\|calibrat\|backward.error` |

## 원전에서 가져온 것과 재검증할 것

| 근거 | 연구에 반영한 내용 | 적용 한계 |
|---|---|---|
| NVIDIA [CUDA Runtime 초기화](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html), [Lazy Loading](https://docs.nvidia.com/cuda/archive/12.2.2/cuda-c-programming-guide/lazy-loading.html) | 최초 runtime 진입, 장치 컨텍스트, 모듈 로드와 첫 kernel 사용을 구분한다. | 특정 호출의 비용과 귀속은 런타임 버전·드라이버·경로에 따라 다시 측정한다. |
| NVIDIA [CUDA Graph 실행](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/), [DGSF](https://www.cs.utexas.edu/~witchel/pubs/fingler23osr-dgsf.pdf) | 반복 launch 비용 절감과 준비된 서비스 사용은 따로 분류한다. | 그래프 생성·업로드, 이전 요청의 컨텍스트를 제외하면 첫 호출 비교가 바뀐다. |
| Korch·Werner [kernel fusion](https://doi.org/10.1002/cpe.4470), [stage tiling](https://doi.org/10.1016/j.future.2019.07.075) | 5점 스텐실의 읽기 거리, halo 재계산과 동기화 수를 함께 센다. | 이미 한 persistent kernel 안에 여러 단계가 있다. 차후 절제 대상은 내부 메모리와 barrier다. |
| Zhang·Cohen·Owens [CR·PCR](https://research.nvidia.com/publication/2010-01_fast-tridiagonal-solvers-gpu), [하이브리드 삼중대각 해법](https://research.nvidia.com/publication/2011-09_hybrid-method-solving-tridiagonal-systems-gpu) | 연산 수와 동기화의 교환관계에서 CR로 줄인 뒤 warp 폭 이하에 PCR을 쓴다. | 스칼라 다중 계의 성능을 단일 비가환 2×2 블록계로 옮길 수 없다. 역대입·피벗·원식 잔차를 추가했다. |
| Schaub 등 [그래프 분할과 동기화](https://arxiv.org/abs/1608.04283), [CLUE](https://github.com/clue-developers/CLUE) | 군 작용과 이웃 다중집합에서 불변 공간을 구성한다. | 관측량만 보존하는 축약과 모든 성분의 복원을 분리한다. 후자는 대칭 초기조건이 필요하다. |
| [moljax](https://doi.org/10.1016/j.cpc.2026.110205) | 큰 강성 반응확산 문제에서 FFT 전처리와 구조 활용을 차후 비교 후보로 둔다. | 현재 두 명시적 셀의 크기·경계조건, Brusselator의 1D 대역 구조에서 FFT 계획 비용 회수는 입증되지 않았다. |
| [DiffEqGPU 문서](https://docs.sciml.ai/DiffEqGPU/stable/manual/optimal_trajectories/), [SUNDIALS GPU 가이드](https://computing.llnl.gov/sites/default/files/cv_guide-5.7.0.pdf) | ensemble과 한 방법 내부의 병렬화, vector reduction과 데이터 위치를 구분한다. | 같은 방법과 오차, 동일 출력 회수 조건으로 외부 구현의 성능을 재측정하지 않았다. |
| Duplyakin 등 [실행 순서 효과](https://www.usenix.org/system/files/atc23-duplyakin.pdf) | 두 팔 순서의 균형, 동일 수치 구현 대조, 역순 재현 구간을 적용했다. | 4블록의 백분위 구간으로 호스트 간 일반화나 다중비교 유의성을 보장하지 않는다. |

## 외부 구현 대조

링크의 기본 브랜치는 이동할 수 있다. 원문을 식별할 때 아래 Git blob과 위치를 우선한다. 외부 라이브러리 코드를 제품에 복사하지 않았다.

| 저장소와 읽은 부분 | 식별자 | 설계 결정 |
|---|---|---|
| [LLNL/sundials](https://github.com/LLNL/sundials/blob/main/src/nvector/cuda/nvector_cuda.cu#L1038) N_VWrmsNorm_Cuda, fused 작업 버퍼 | `6dd077099d59469f1c5bdd9fe1596b4bf2b296fd` | 크기 정규화와 성분별 오차 가중치를 분리하고 원 격자 차원으로 검증한다. |
| [scipy/scipy](https://github.com/scipy/scipy/blob/main/scipy/integrate/_ivp/rk.py#L15) rk_step와 오차 추정 | `1ef49c8e406335bbb7425ea07ae2963c1ad9c388` | 마지막 도함수와 단계 배열을 남긴다. 독립 참조는 Radau와 BDF를 사용한다. |
| [SciML/DiffEqGPU.jl](https://github.com/SciML/DiffEqGPU.jl/blob/master/src/DiffEqGPU.jl#L239) 모듈 진입부와 ensemble exports | `0ab2f9a2877a3ac9528881dceb3d265f85b24979` | IVP 수를 늘려 이용률을 채우는 정책은 이번 실험에서 제외한다. |
| [clue-developers/CLUE](https://github.com/clue-developers/CLUE/blob/main/clue/clue.py#L2661) lumping | `3226783022746ea3eeeddd207e95495be18a427b` | 일반 선형 관측량 축약기 대신 복원 사상과 이웃 조건을 명시하는 특수 해법을 썼다. |
| [OP-DSL/tridsolver](https://github.com/OP-DSL/tridsolver/blob/09bbaf8d589f2b82a85fc7f5924bbfe2ca1d8a1a/scalar/src/cuda/trid_thomaspcr_small.h#L328-L391) | 링크의 commit 고정 | warp 내부 교환 패턴만 참고했다. 블록 곱의 순서, 중간 피벗과 8개 종속 RHS는 자체 검증했다. |

## 내부 호출 경로와 실제 병목

행 번호는 모두 위 기준 commit이다.

| 경로 | 확인한 제약과 판단 |
|---|---|
| [cohort 진입](https://github.com/cosmosapjw-quantum/MOSAIC-ODE/blob/56c7211db6dcdbc6ab5108feb6dbf6e4ad83eceb/benchmarks/cohort_cowork_v10p.cpp#L1682) → [cold gate](../../cpp/cowork/companion_loader.cpp#L586) | 기본 GPU 상한은 CPU 하한과 같아서 0.8 문턱에서 CPU로 간다. serial·overlap은 강제 진단이다. CPU 기권 경로는 이미 동반 라이브러리를 열지 않는다. |
| [integrated driver](../../cpp/cowork/integrated_driver.cpp#L1686) | 해당 경로의 두 eligibility 필드는 덮어 쓰인다. B 단독의 상수 8 ms는 CPU 하한 5 ms의 0.8배를 넘는다. 비 B 비트가 켜진 요청의 로드 경로도 별도다. 실제 공개 진입점에서 자동 선택이 검증됐다고 주장할 수 없다. |
| [N06 비용](../../benchmarks/calibrate_v10q_cost.py) → [시작 분해](../../benchmarks/profile_v10q_cold_cuda_init.py#L89) → [생성자](../../cuda/device_trajectory_kernels.cu#L3253) | 분해 실험은 실제 생성자의 RODAS, GS, AC occupancy 질의 셋을 생략한다. 비사용 커널의 조회를 미루는 실험에서는 첫 launch로 이동한 비용까지 기록해야 한다. |
| [RODAS](../../cuda/device_trajectory_kernels.cu#L3581) | 256개 이하 블록의 정적 shared memory, 그 위의 동적 단일 CTA, 필요시 cooperative 경로가 있다. 512블록이 어떤 경로를 탔는지는 장치 지원과 메모리에 달렸다. 기존 코드도 단계 간 인자를 재사용한다. 새 가설은 축소 대상 행을 줄이는 것이다. |
| [ERK](../../cuda/device_trajectory_kernels.cu#L2426) 및 [호스트 진입](../../cuda/device_trajectory_kernels.cu#L3764) | 이미 적분 구간을 장치에서 돌린다. 원래의 101개 결과 전송은 남는다. 대칭 축약 후 원공간 전개는 CPU에서 했고 동일한 연산을 GPU에서 실행한 결과가 없다. |
| [세션](../../cpp/integrators/dopri5_session.cpp) → [재생](../../benchmarks/step_oracle.py) | WRMS, 강성 지표, 조밀 출력, 실패 시 최종 수락 수가 별개다. 단계 저장에 든 시간이 중첩 경계를 바꿀 수 있다. 측정 종료 뒤 동일 경계를 강제한 재생과 자연 인계를 구분한다. |

[결과와 재현 방법](README.md) · [이론](THEORY_KO.md)
