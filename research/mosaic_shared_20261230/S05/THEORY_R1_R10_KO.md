# S05 이론 분석 (R1–R10) — 장치 실행과 실제 GPU 인계

- 계획 ID: `MOSAIC-SHARED-20261230`
- 노드: `S05` (`장치 실행과 실제 GPU 인계`)
- 선행 노드: `S01` (`BUILD.json`), `S03` (`ORACLE.json`)

## R1. 질문과 주장
현 S03 후보 빌드(`build-cuda-verify`, `cohort_cuda = 2c31b387...`, 이후 `8da91fd`의 `overlap-cowork` `!gpu_ok` 이중집계 수정으로 `5deee715...`로 재빌드)의 동반 라이브러리 3종(`libmosaic_cuda_fast.so`, `libmosaic_nvrtc_fast.so`, `libmosaic_gpu.so`)이 공유 GPU에서 ABI 격리·CUDA/NVRTC/LibTorch 실행·교정 격자 폭 전달(`Gray–Scott 16×16 dim=512`, `Allen–Cahn 32×32 dim=1024`)·확인 격자(`32×32 dim=2048`, `64×64 dim=4096`)·그래프 ON/OFF 비트 일치·`compute-sanitizer` 4종 무결성·GPU 스텝 원장 독립 검산(`0` false acceptances)을 통과하는가? 그리고 **인위적 지연 `0`인 자연 인계(`delay=0`)**가 실제로 발생하는가(아니면 CPU 선완료로 기권하는가)?

## R2. 기존 증거 및 한계
- 과거 `v1.0q N05/DEVICE.json`은 `217d721` 빌드에 묶여 있으며 `compute-sanitizer 18/18`과 `1,402` GPU 스텝을 보고했으나 원시 원장이 부재하므로 **현 S03 빌드에 자격을 승계하지 않는다**.
- `S01`에서 `cohort_cowork_v10p`의 warm 교정 격자 폭 전달 버그(`is_cal_case` 누락)가 수정되어 있으나 **실장치에서 `16×16`/`32×32` 교정 격자 warm·cold 실행과 오라클 검산은 본 노드에서 처음 수행**한다.

## R3. 정의·ABI·격자 경계
- `libmosaic_cuda_fast.so`: 4개 심볼(`mosaic_get_fast_cuda_{api,pde_api,traj_api,vector_api}_v1`), `libtorch`/`libnvrtc` 미의존(`NEEDED` 격리).
- `libmosaic_nvrtc_fast.so`: 1개 심볼(`mosaic_get_fast_cuda_nvrtc_api_v1`), `libnvrtc` 의존, `libtorch` 미의존.
- `libmosaic_gpu.so`: `libtorch` 의존(`mosaic_gpu_arena_probe` 등).
- 격자 폭 매핑:
  - 교정 `cal-0` Brusselator 1D `dim=256` (`m=128`), `cal-1` `dim=1024` (`m=512`).
  - 교정 `cal-2` Gray–Scott 2D `16×16×2` (`dim=512`), 확인 `case-2` `32×32×2` (`dim=2048`).
  - 교정 `cal-3` Allen–Cahn 2D `32×32` (`dim=1024`), 확인 `case-3` `64×64` (`dim=4096`).

## R4. 경쟁 가설
- (H0) 현 S03 빌드에서 3개 동반 라이브러리, 교정·확인 8개 격자 GPU 스텝 원장, CUDA Graph ON/OFF, `compute-sanitizer` 4종이 모두 오류 `0`으로 통과한다.
- (H1) 교정 격자(`16×16`, `32×32`) warm 경로의 경계/스트라이드 처리, `compute-sanitizer`의 신규 `step_audit_jsonl.hpp` 변경분, 또는 NVRTC/LibTorch 브리지에서 잠복 결함이 발견된다.
- (자연 인계 가설) `[0,10]`/`[0,100]` 교정 격자에서 `delay=0`일 때 CPU prefix가 CUDA 초기화(~110–155ms) 전에 완료되어 `natural handoff`가 발생하지 않을 수 있다. 이는 결함이 아니라 `overlap-cowork` 가속 주장 보류 사유로 정직하게 기록한다.

## R5. 실험 분리 (3가지 인계 유형 엄격 분리)
1. **자연 인계(`test_init_delay_us=0, test_cpu_step_delay_us=0`)**: `shared_probe.py --mode serial-gpu` 및 `--mode overlap-cowork`로 실제 양쪽 작업량(`cpu_prefix_steps > 0 && gpu_suffix_steps > 0`), `gpu=true`, `h2d/d2h/launch > 0`, `fallback=0` 여부를 관측. CPU 선완료 시 기권으로 분류.
2. **지연 주입 연속성(`test_init_delay_us`/`test_cpu_step_delay_us`)**: 인위적 지연을 넣어 인계를 강제하고 접합 시각·상태·이력 일치와 스텝 원장 `0` false acceptances만 검증(**성능 주장 금지**).
3. **고장 주입 복구(`test_inject_gpu_suffix_fail=1`)**: GPU suffix 실패 시 exact-LTE CPU 재개 및 중복/오수락 `0` 검증.

## R6. 독립 반증 경로
- GPU 실행 결과와 독립 NumPy `step_oracle.py`(`require_wrms_match=True`, `expected_rtol/atol`, `plain == audit traj_sha256`) 비교.
- `MOSAIC_DISABLE_CUDA_GRAPH=1` 대 `0` 비트 동일성 검증.
- `compute-sanitizer` `memcheck`, `initcheck`, `racecheck`, `synccheck` 순차 단일 GPU 실행.

## R7. 판별 기준
- 필수 CUDA pytest (`test_v10p_factorial.py`, `test_v10q_step_oracle.py` `-m cuda`; `test_v10q_device_evidence.py` 전체 5건, `-m cuda` 마커 없음) 통과 (`ctest 24/24`는 S01 동일 `build-cuda-verify` 결과 계승, `S05`에서 별도 재실행 로그 미첨부).
- 동반 `.so` 3종 `nm`/`ldd`/`RUNPATH`/재배치/누락 실패 검증 통과.
- 교정 4개 + 확인 4개 GPU 경로(warm/cold) 스텝 원장 독립 검산 `0` FA (`gpu=true`, `fallback=0`).
- `compute-sanitizer` 실행 셀 오류 `0` (미측정/제외 조합 사유 명시).
- 자연 인계 미발생 시 `S05`는 장치 단독으로 닫되 해당 경로의 가속 주장은 보류 표기.

## R8. 구현·실행 순서
- `ctxc resource run --cores 2 --ram-mib 3072 --vram-mib 2048 --wait-s 60 mosaic-shared -- env -C "$REPO" ...`로 **한 번에 GPU 작업 1개씩** 실행. 모든 로그는 HDD(`/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s05/`)에 보존.

## R9. 민감도·교란
- 공유 GPU의 타 작업 VRAM 점유 변동에 따라 여유 VRAM `< 2048 MiB`이면 GPU 단위만 연기하고 CPU 작업을 지속한다. 타 연구 프로세스 종료·리셋·클럭 변경 금지.

## R10. 구현 계약
- 출력 파일: `research/mosaic_shared_20261230/S05/DEVICE.json` (`NODE_CLOSEOUT.json` 포함).
- 기존 `research/mosaic_v10q_qualification/N05/` 읽기 전용 유지.
