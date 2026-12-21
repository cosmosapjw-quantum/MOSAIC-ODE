# N11 자격 판정 · HOLD

12개 셀에서 정식 판정에 사용할 수 있는 첫 실행 쌍은 0/180이다. 따라서 전체 속도비와 신뢰구간은 정의되지 않는다. 비교 가능한 전용 호스트와 동결된 교정 정책이 없고, N04의 2변수 프로브가 확인 격자를 지원하지 않는다. warm과 외부 솔버 비교도 미실행이다. 누락 원인은 [실패 원장](FAILURE_LOG.md)에 기록했다.

## 실행 결과

VigilODE 472004029d72fbf2b9d6fd2f0ff73c1b5ec2ea7a의 Gray–Scott 및 주기 Allen–Cahn과 N02의 Brusselator를 기준으로 했다. SciPy 1.18.1에서 희소 Radau·BDF 참조 8개를 생성했다. 독립 C++ 스텐실의 초기 RHS와 초기 상태를 대조했다. CPU 진단은 최초 rtol=목표, atol=목표/100으로 고정했다. N02 대역 RODAS5P와 DOPRI5가 모두 101점을 반환했다. 외부 두 오차 상한을 만족한 셀은 10/12였다. 두 Brusselator의 1e-8 목표에서 최대 WRMS가 각각 1.12076e-8, 1.11953e-8이었다. 이 진단은 정식 A/B 시간에 포함하지 않는다.

Python 스칼라 BDF1에서 T·E·H의 8가지 조합을 해석해와 대조했다. 같은 전역 오차 범위에서 세 쌍의 로그 비용 상호작용을 다시 계산했다. 단일 표본이며 W·M·G·A까지 묶은 네 조합은 미실행이다. 전수 허위 수락 감사와 전수 회귀 부재를 주장할 수 없다. 고전 CPU 기본값을 유지하고 실험 모듈은 삭제하지 않는다.

## 재현

1. cmake --build build-verify --target mosaic_cohort_cpu
2. mkdir -p build-verify/references 후 각 i=0..3, m=Radau 또는 BDF에 대해 OPENBLAS_NUM_THREADS=1 python -m benchmarks.reaction_reference $i $m build-verify/references/$i-$m.npy
3. OPENBLAS_NUM_THREADS=1 python -m benchmarks.run_v10_cross_solver_campaign build-verify
4. PYTHONPATH=src python -m benchmarks.run_v10_interaction_ablation
5. PYTHONPATH=src python -m benchmarks.audit_v10

참조 SHA는 C 순서 FP64 궤적 바이트에 적용한다. 원장 감사 성공은 누락과 수치 결과를 재계산했다는 의미다. 정식 출시 여부는 N12에서 판정한다.
