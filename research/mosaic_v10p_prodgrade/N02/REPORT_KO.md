# M10P-N02 완료 보고서 — 1-H2D/1-D2H 디바이스 상주 다중 출력 적응형 커스텀 CUDA 궤적 커널

- **계획 / 노드:** `MOSAIC-V10P-PRODGRADE-20261226` / `M10P-N02`
- **기준 커밋:** `a9214efce9d4c91c109e1b3604c89b3a4dcdc6db`
- **판정:** `achieved` (독립 C9 감사 `d13ae1a9-fcc2-4447-a812-b6d4d326e492`: Fix Round 1 이후 **`APPROVED`**)
- **LLM 실행 정책:** 100% Gemini (`Model="inherit"`, 로컬 LLM/Bonsai 27B 0건)

## 1. 주요 구현 내용

1. **엄격 C11 ABI 및 휠 네이티브 탐색 (`include/mosaic_ode/trajectory_cuda_kernels.hpp`, `cuda/mosaic_cuda_fast.map`, `cuda/fast_companion_api.cu`, `cpp/cowork/companion_loader.cpp`):**
   - `libmosaic_cuda_fast.so`에 정확히 **4번째** 심볼 `mosaic_get_fast_cuda_traj_api_v1` 노출(`void *reserved[8]` 영-초기화로 `M10P-N04` JFNK 확장 슬롯 예약). `libtorch`/`libnvrtc` `DT_NEEDED` 0건.
   - `CompanionLoader::traj_api()` 추가 및 `<origin_dir>/../mosaic_ode/libmosaic_cuda_fast.so` 자동 탐색(명시적 `MOSAIC_CUDA_FAST_LIB` 지정 시 fail-closed 유지)을 통해 `os.environ` 변경 없이 휠 구조에서 즉시 로딩 가능.
2. **1-H2D / 1-Launch / 1-D2H 디바이스 상주 커널 (`cuda/device_trajectory_kernels.cu`, `--fmad=false`):**
   - **`Brusselator 1D` 적응형 `RODAS5P` `2x2` Block-PCR (`n in [2, 16384]`, `outputs <= 1024`):** 단일 블록 공유 메모리(`n <= 512`) 및 협력 그리드(`n > 512`) 커널, 2-pass max-scaled DD WRMS, stage-0 후진 오차 게이트 `<= 1e-11`, 디바이스 내 4차 `dense_H` 밀집 보간. 오류/주입 시 마지막 확정 체크포인트 `(t_last, y_last, h_last, next_output_idx)`에서 `Rodas5pWorkspace::advance_to` 실-LTE CPU 폴백(`step_fixed`/하드코딩 `wrms` 0건, `cpu_rej=6`, 거짓 수락 `0건`).
   - **`Gray-Scott 2D`(영-Neumann) / `Allen-Cahn 2D`(주기) `DOPRI5`/`TSIT5` (`side in [8, 256]`, `dim <= 65536`):** `18x18` 헤일로 타일, 제로-카피 FSAL 스테이지 인덱스 회전, `M10P-N01`과 **70/70 토큰 일치**하는 4차 밀집 출력 계수 적용.
3. **컴파일러 배리어 호이스팅 및 `smem` WAR 레이스 수정:**
   - `nvcc 13.5 -O3` 배리어 호이스팅 방지를 위해 `grid_barrier<kCoop>()` 메모리 펜스, `store_u64_volatile`/`load_u64_volatile`, 양 커널 `scalars`/`flags_buf` `volatile` 대칭 적용.
   - Fix Round 1 재빌드 중 `racecheck`가 검출한 `rodas5p_brusselator_traj_smem_kernel`의 `STS.64 [0x7240]` 4-hazard WAR 레이스를 균일 `__syncthreads()`로 근본 해결.

## 2. 패리티 및 Warm 단일 IVP 속도비 요약 (`parity.log`, Fix Round 1 기준)

전 행 `h2d=1, d2h=1, launches=1, pointer_stable=1` 확인 (`rtol=1e-8, atol=1e-10`, 공유 호스트 진단 타이밍):

| 모델 | 기법 | 차원 | 출력 | MaxDiff | Warm 속도비 범위 |
|---|---|---:|---:|---:|---|
| `Brusselator 1D` | `RODAS5P-PCR` | `512..16384` | `101` | `4.485e-14..6.897e-13` | `0.34x` (`512`) -> **`5.17x`** (`16384`) |
| `Gray-Scott 2D` | `DOPRI5`/`TSIT5` | `512..8192` | `101` | `8.882e-16..4.108e-15` | `0.40x` (`s=16`) -> **`4.36x`** (`s=64`) |
| `Allen-Cahn 2D` | `DOPRI5`/`TSIT5` | `256..16384` | `101` | `1.110e-16..6.040e-14` | `0.36x` (`s=16`) -> **`9.77x`** (`s=128`) |
| `Allen-Cahn 2D` | `DOPRI5` | `65536` | `11` | `5.218e-15` | **`18.32x`** (`s=256`) |

- 교정 전 초기 실행 대비 변동은 공유 호스트 부하 및 `volatile` 방어 가시성 비용에 기인하며, `dim >= 1024..2048`에서 뚜렷한 디바이스 상주 가속을 확인. 정식 cold 180쌍 자격 판정은 `M10P-N06`에서 수행.
- 오류 주입(`MOSAIC_TRAJ_FLAG_INJECT_PCR_FAILURE`, `resume_h=0.25`): `n=512, 2048` 모두 `fallback=1, reason=4, next_out=101, cpu_acc=252, cpu_rej=6, diff<=3.186e-08`.

## 3. 새니타이저 및 검증

- `libmosaic_cuda_fast.so`: `8cb0241f...fc7673` (4심볼, `libtorch`/`libnvrtc` 0건, `--fmad=false`)
- `weaveode_device_trajectory_kernels`: `ff98a9c6...cb8ec` (`libtorch`/`libcudart` 0건)
- `compute-sanitizer` 4종 (`compute_sanitizer.log`): `memcheck` (`0 errors, RC=0`), `racecheck` (`0 hazards, RC=0`), `synccheck` (`0 errors, RC=0`), `initcheck` (`0 errors, RC=0`).
- `ASan/UBSan` (`asan_ubsan.log`): `9/9` (`1.06s`), CUDA CTest (`5/5` 타깃 `14.95s`).
- `MOSAIC_TRAJ_CTRL_PI` CPU 폴백 시 `Integral`(동일 WRMS `<= 1.0` 게이트) 사용을 헤더에 명시.
