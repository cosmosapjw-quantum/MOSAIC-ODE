# MOSAIC-ODE v1.0 Production Release — 단일 정본 (SSOT)

**활성 계획:** `MOSAIC-V10-PROD-20261214`, version `1.0.0`, 2026-12-14 Asia/Seoul.
**Canonical branch:** `main` · **기준선 커밋:** `a799934c32cdb08d37eb2e335e98ce23f243b73e` (`0.2.0a0` integrated pre-product bootstrap).
**현재 상태:** `NODE_EXECUTION_IN_PROGRESS` · **최근 완료 노드:** **`M10-N02`** (`achieved`, [REPORT_KO.md](research/mosaic_v10/N02/REPORT_KO.md)) · **다음 진입 노드:** **`M10-N03`** (`ready_nodes = ["M10-N03"]`).

**2026-12-20 계획 보강** · [N03 착수 명세](research/mosaic_v10/N03/START_KO.md)와 [코드 대응표·입력·실행 한도](research/mosaic_v10/N03/START_SPEC.json)는 준비 자료다. N03의 연구·구현·검증 결과는 실행 후 원장에 기록한다.

**출시 필수 조건** · [첫 단일 IVP의 순가속](docs/ssot/mosaic-v1.0-prod-20261214/VALIDATION_PROTOCOL.md#cold-single-ivp)을 초기화와 JIT까지 포함해 검증한다. Brusselator·Gray–Scott·Allen–Cahn 12개 셀의 CPU 단독 대비 전체 속도비 95% 신뢰구간 하한이 1을 초과하고 각 문제군 기하평균이 1 이상이어야 한다. 현재 GPU 성능은 미검증이다.

이 계획은 `VigilODE`의 검증된 유한 비증식 DAG 거버넌스 및 Polyalgorithmic 라우팅·FRG 가드 규율을 계승하고, **LibTorch C++20/CUDA (`at::Tensor`, `torch::nn::Module`, `at::linalg`, `at::cuda::CUDAStream`, `at::cuda::CUDAGraph`) + 7개 분야의 Custom CUDA/NVRTC 커널 + 비대칭 3-스트림 CPU–GPU Cowork**로 고전 ODE 솔버의 병목을 극복하여 Production Release(`v1.0.0`)에 도달하는 고정 12-노드 연구개발계획이다.

| 목적 | 정본 경로 |
|---|---|
| 기계 포인터 (활성 계획·경로·다음 노드) | [SSOT.json](SSOT.json) |
| 동기·직관·수학적 유도·CPU–GPU Cowork 연구계획 | [RESEARCH_PLAN_KO.md](docs/ssot/mosaic-v1.0-prod-20261214/RESEARCH_PLAN_KO.md) |
| 고정 12-노드(`M10-N01`–`M10-N12`) 기계 원천 | [DAG.json](docs/ssot/mosaic-v1.0-prod-20261214/DAG.json) |
| 노드 우주·간선 위상 SHA-256 잠금 | [TOPOLOGY_LOCK.json](docs/ssot/mosaic-v1.0-prod-20261214/TOPOLOGY_LOCK.json) |
| 전체 개발계획서 (`DAG.json` 생성 뷰) | [DEVELOPMENT_PLAN_KO.md](docs/ssot/mosaic-v1.0-prod-20261214/DEVELOPMENT_PLAN_KO.md) |
| 공통 의미·비증식·LibTorch/CUDA 협업·종료 규약 | [COMMON_CONTRACTS.md](docs/ssot/mosaic-v1.0-prod-20261214/COMMON_CONTRACTS.md) |
| C ABI v2·C++20·LibTorch·Custom CUDA 인터페이스 | [INTERFACES.md](docs/ssot/mosaic-v1.0-prod-20261214/INTERFACES.md) |
| 검증·상호작용 절제·`G0-MOSAIC` 공정 벤치마크 프로토콜 | [VALIDATION_PROTOCOL.md](docs/ssot/mosaic-v1.0-prod-20261214/VALIDATION_PROTOCOL.md) |
| 실제 실행 상태·완료 판정·가용 포트 원장 | [EXECUTION_STATE.json](research/mosaic_v10/EXECUTION_STATE.json) |

## 유한 비증식 및 실행 원칙

1. **고정 12-노드 잠금:** 허용 노드 ID는 정확히 `M10-N01`–`M10-N12`이며, 자동 노드 증설·감사 서브그래프 생성·자동 차기 버전(`v1.1`) 생성을 금지한다(`new_nodes_permitted = false`, `automatic_next_versions = 0`).
2. **계획과 실행의 분리:** `DAG.json`의 `NOT_RUN`은 최초 계획 스냅샷이며, 실제 진행·산출물 포트·종료 판정은 `research/mosaic_v10/EXECUTION_STATE.json`과 각 노드별 `research/mosaic_v10/Nxx/` 기록에 추가한다.
3. **잔차 우선 및 LibTorch-First 핫루프:** Python GIL을 프로덕션 핫루프에서 배제하고 LibTorch C++20/CUDA와 커스텀 `.cu`/`NVRTC` 커널을 제로-카피(`data_ptr<T>()`)로 결합하되, 모든 스텝 수락 권한은 오직 `FP64` 원 방정식 잔차·독립 국소 이산화 오차·제약조건·분기 연속성 게이트에 귀속된다.
4. **구조 검증과 수치 증명 분리:** 계획 구조 검증 통과가 GPU 성능 향상이나 Production 출시 자격을 뜻하지 않는다.

## 검증 및 렌더링 명령

```bash
python3 tools/render_mosaic_v10_plan.py --check
python3 tools/validate_mosaic_v10_plan.py --require-repo
./scripts/verify_preproduct.sh
```
