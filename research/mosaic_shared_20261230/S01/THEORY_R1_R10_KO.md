# S01 이론 분석 (R1–R10) — 소스 신원과 재현 가능한 빌드

- 계획 ID: `MOSAIC-SHARED-20261230`
- 노드: `S01` (`소스 신원과 재현 가능한 빌드`)
- 기준 인계 커밋: `56c7211db6dcdbc6ab5108feb6dbf6e4ad83eceb` (tree `d17b9eaa50894d87d87c9646b115aca8d802daea`)
- 작업 브랜치: `work/mosaic-shared-s01-20261230`

## R1. 질문과 주장
동결된 Q 패키지(`217d72113fae5bb0d4d5a7df8a14a8828aa654d9`)와 현재 트리(`56c7211`) 사이의 차이를 정확히 공개하고, 로컬 미커밋 수정(`M AGENTS.md`)을 보존하면서, 컴파일러·의존성·`.so`·드라이버·실행 파일 해시 및 저장장치 예약량을 묶은 신규 CPU 빌드 ID를 발급할 수 있는가? 과거 CUDA 패키지(`N10`) 자격은 현 CPU 빌드에 승계하지 않는다.

## R2. 기존 증거 및 커밋 신원 차이
| 커밋 (tree) | 역할 | 직전 대비 diff |
|---|---|---|
| `217d72113fae5bb0d4d5a7df8a14a8828aa654d9` (`1eebe52ab885b905c49f6faf9ca779e43d5f08bc`) | 동결 Q 패키지 소스 | 기준점 |
| `465c5d9d41bb599771f9eb70c1dee32db7ae8dc6` (`eec35c5e1674ca788da5a92663cea885eae69955`) | Q 종결점 (`audited_base`) | `N10/` 메타데이터·로그 19파일만 변경(코드 0건) |
| `bfbb138e141cd7de9a1e205b606630e656b6521b` (`28e42f86fb32df6fb156bd84f7722d93b169e70e`) | R10 이론 | `research/mosaic_shared_20261230/THEORY_KO.md` |
| `5326c6ae3997fec84a250b730ea37868353708fc` (`2de2967288165995c9a097679bcf5bbe3de31adf`) | `tested_code` | 13파일(`cohort_cowork_v10p.cpp` L2087·L2099 `is_cal_case` 전달, `step_oracle.py`, `run_v10q_campaign.py`, `calibrate_v10q_cost.py`, `shared_probe.py`, `replay_shared_cost.py`, 테스트) |
| `56c7211db6dcdbc6ab5108feb6dbf6e4ad83eceb` (`d17b9eaa50894d87d87c9646b115aca8d802daea`) | `HEAD` 인계 커밋 | 18파일(SSOT, DAG, 심사 보고, 검증기, CI) |

- `src/`, `include/`, `cpp/`, `cuda/`, `CMakeLists.txt`, `setup.py`, `scripts/`는 `217d721..56c7211`에서 0건 변경.
- `build-verify/mosaic_cohort_cowork_v10p` 및 `build-cuda-verify/mosaic_cohort_cowork_v10p`는 재빌드 전 구버전(`1b6c792be4109ba5caf598ce11617fbdee231f38b3459fb72f74f1e657b08215`, mtime `2026-12-29 15:47`)이어서 `5326c6a`의 `is_cal_case` 수정을 미반영 상태였다(stale).

## R3. 정의·단위·신원 규약
- C ABI: `MOSAIC_FAST_CUDA_ABI_VERSION=1u`, `MOSAIC_FAST_CUDA_NVRTC_ABI_VERSION=1u`, `struct_size >= sizeof(...)`, 필수 함수 포인터 non-null, `library_abi_version()` 일치.
- 심볼 격리: `libmosaic_cuda_fast.so` 정확히 4심볼(`libtorch`/`libnvrtc` 금지), `libmosaic_nvrtc_fast.so` 정확히 1심볼(`libnvrtc` 필수, `libtorch` 금지), `libmosaic_gpu.so`(`libtorch` 필수, `$ORIGIN/` RPATH 필수).
- 시간·용량 단위: 바이트(십진 200 GB = `200,000,000,000 B` NVMe 예약 하한).

## R4. 경쟁 가설
- (H0) 기존 `scripts/verify_preproduct.sh` 및 빌드 트리는 그대로 S01을 통과한다.
- (H1) `pytest` 선행 실행, `EXCLUDE_FROM_ALL` 타깃 `mosaic_cohort_cowork_v10p` 미빌드, `wheel-test` 무가드 정리, `cuda` 마커 미등록, `MOSAIC_REQUIRE_CUDA` 판별 비일관성 및 `struct_size`/누락 경로/sub-ABI/NVRTC 음성 시험 부재, stale 바이너리가 존재한다.

## R5. 유도 및 반례
- `scripts/verify_preproduct.sh`는 L28 `pytest` 후 L54–55에서 `build-verify` 기본 타깃만 빌드하므로 `mosaic_cohort_cowork_v10p`(`EXCLUDE_FROM_ALL`)가 끝내 빌드되지 않는다.
- `tests/test_v10p_factorial.py:130`과 `tests/test_v10q_step_oracle.py:232`는 `== "0"`일 때만 skip하여 미정의/비-`"1"` 값과 계약이 어긋난다.
- `tests/test_v10q_build_identity.py`는 `struct_size` 축소, 미존재 `.so` 경로, `traj` sub-ABI 손상, NVRTC bad ABI/심볼 누락, `step_oracle`/`device_evidence`의 `MOSAIC_REQUIRE_CUDA=1` 강제 실패를 미검증 상태였다.

## R6. 독립 반증
`research` 서브에이전트(`0100191d`)가 `217d721..56c7211` diff, `verify_preproduct.sh`, `CMakeLists.txt`, `companion_loader.cpp`, Q 105개 체크섬, Python 3.11/3.12/3.13 런타임 상태를 독립 대조해 H1을 확인했다.

## R7. 판별 계산 및 환경 제약
- `Q SSOT SHA256SUMS`: 11/11 OK, `Q N01..N10/SHA256SUMS`: 105/105 OK, `SHARED SHA256SUMS`: 28/28 OK.
- `build-verify`와 `build-cuda-verify` 재빌드 후 `mosaic_cohort_cowork_v10p`가 `1b6c792b...` → `e28687ab6b98a69a9ec080621d3ae44cfb0a92b3c23bb9fc47b5ce12f2912bfe`로 갱신되며 양쪽 바이트 일치.
- `cp311`/`cp312`/`cp313` CPU wheel 모두 오프라인 캐시로 빌드 성공. 단, `torch>=2.2`는 `.venv`(Python 3.12)에만 설치되어 있어 Python 3.11/3.13에서는 전체 `import mosaic_ode` 대신 `weaveode._native*.so` 직접 ABI import 및 `DOPRI5` 검증(`err=8.0087e-10`)으로 확인하고 `torch` 부재를 누락 항목으로 명시한다.

## R8. 결론
H1을 채택하고 최소 수정(`pyproject.toml`, `scripts/verify_preproduct.sh`, `tests/test_v10p_factorial.py`, `tests/test_v10q_step_oracle.py`, `tests/test_v10q_build_identity.py`)으로 보강한 뒤, 동일 빌드 ID 아래 CPU 회귀·wheel·음성 시험을 통과시켰다. CUDA 실장치 자격 및 배포 패키지(sdist/relocation/rollback) 최종 검증은 각각 `S05`와 `S10` 담당으로 분리 유지한다.

## R9. 민감도·교란 및 보호
- NVMe 여유 약 `207.45 GB` (`watch` 구간, 예약 하한 `200 GB` 대비 약 `7.45 GB` 여유). 모든 임시 venv 및 wheel 산출물은 HDD(`/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s01/`)에 생성하고 임시 venv는 검증 후 제거했다.
- `RELEASE_REVIEW_KO.md`의 Python `3.12.16`/CI `3.11·3.13` 기록과 현재 워크스테이션(`3.11.18`, `3.12.3`, `3.13.7`) 런타임 결과를 합산하지 않는다.

## R10. 구현 계약
- C1~C8 검증 완료 결과를 `S01/BUILD.json`에 기록하고, 독립 `C9` 검토 후 `S01/NODE_CLOSEOUT.json`과 `EXECUTION_STATE.json`을 갱신한다.
- 지정된 `MOSAIC_REQUIRE_CUDA=1` 강제 실패(`test_v10p_factorial.py`, `test_v10q_step_oracle.py`, `test_v10q_device_evidence.py` ELF 심볼 검사), `struct_size` 축소, 미존재 `.so`, 도달 확인된 `traj` sub-ABI 손상, 분리된 NVRTC bad `abi_version`/`struct_size`/심볼 누락이 실패·차단되어야 한다.
- `Q` 105개 체크섬·`SHARED` 28개 체크섬·기존 4개 `EXECUTION_STATE.json`은 불변 유지한다.
