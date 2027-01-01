# P11 · 설치·호환성과 복구 리허설 — R1–R10 및 C1–C10

**계획:** `MOSAIC-RECOVERY-20270101` · **노드:** `P11` (`packaging`) · **상태:** `achieved` (`cpu_profile_verified: true`, **`cold_gpu_acceleration_profile: "excluded_refuted_in_p08"`**, `release_eligible: false`, `automatic_rc: false`, `release_authority: false`).

본 노드는 `setup.py`, `pyproject.toml`, `CMakeLists.txt`, `cpp/`, `include/`, `cuda/`, `src/`의 **바이트를 전혀 변경하지 않은 채** 동일 소스 트리(`4a21611e5dcbf27d7cabe57c91a4cc55b31a5147`, tree `53c8babf64998f1459a267cc05db5eca91213914`)에서 CPU wheel(`cp311`, `cp312`, `cp313`)과 `sdist`(`.tar.gz`)를 HDD에 빌드·설치해 소스 트리 외부 실행, `sdist` 재빌드 재현성, 선택 동반 `.so` 결함·재배치·ABI 충돌 안전 기권, 및 S01 `cp312` wheel 롤백/재업그레이드 리허설을 검증했다. **`NODE_CLOSEOUT.json`은 독립 검토 전이므로 작성하지 않는다.**

## R1 · 질문과 검증 범위

1. 신규 `MANIFEST.in`만으로 `sdist`가 `setup.py`의 모든 C++ 소스·로컬 헤더(`include/mosaic_ode/*.h*`, `include/weaveode/*.h*`)·빌드/메타데이터 파일을 `.so` 혼입 없이 완전 포함하는가?
2. 동일 스테이징 트리(`62` 파일, `candidate_sha256: bb08f391...`)에서 빌드한 `cp312` wheel과 `sdist` 재빌드 wheel이 `PYTHONPATH=""`·HDD 외부 `cwd`에서 저장소 `src/` 가림 없이 동작하며 파일별 재현성 차이와 수치 동치성을 설명할 수 있는가?
3. 오프라인 Python `3.11.18`, `3.12.3`, `3.13.7`을 **서로 풀링하지 않고** 각각 빌드·설치·검증할 수 있는가?
4. 선택 동반 `libmosaic_cuda_fast.so`·`libmosaic_nvrtc_fast.so`가 누락·재배치·ABI 불일치·심볼 누락·크기 절단·손상 ELF일 때 크래시·오수락 0건으로 안전 기권하고, R9 게이트는 비용 상한 미지정 시 `dlopen` 이전에 기권하는가?
5. 보존된 S01 `cp312` wheel(`66d35064...`)로의 롤백 및 P11 재업그레이드가 정확한 `_native` SHA-256 전환과 비트 동일 수치 패리티를 유지하는가?
6. `package_manifest.json`이 P02 `verify_package_receipt(..., require_package_file_sha256=True)`의 발행자·해시 분리 규약을 만족해 P12 독립 감사와 분리되는가?

## R2 · 선행 영수증 및 고정 입력

- `P01`: `958bba45bc33b6c7e0e6c00aecb656fe60d1b20bc22e1057d60b4d8c8721ad7f` (`achieved`)
- `P02`: `58eaaa6c8751acecb4f989349ddbe2292824dc752fed3aa7eb76883d48bcbc81` (`achieved`)
- `P03`: `6c6b68e1be0a2918f62d30abaef0a3e692139d45680264e9fd005d2084437c74` (`achieved`)
- 보존 S01 `cp312` 롤백 wheel: `/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s01/wheels/mosaic_ode-0.2.0a0-cp312-cp312-linux_x86_64.whl` (`66d35064c2f0655b850760f7da4e5da8578614d65d828cb279a336369f9533dc`, `2,086,291` B, `_native`: `73e1939a...`)
- 참조 동반 라이브러리(CPU wheel **미번들**): `build-cuda-verify/libmosaic_cuda_fast.so` (`6f0cc0865b636e1f795603e0e7c982bc5f8e75370d493345e5d1aa430f03a031`, P05/P06 순수 `sm_86`; `compute-sanitizer racecheck` 타임아웃은 그대로 공개·유지)

## R3 · 빌드·격리 프로토콜

- 모든 스테이징·빌드·임시 설치·`TMPDIR`·언팩 디렉터리를 HDD(`/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P11/tmp`)에 격리하고 컴파일 병렬도는 `-j 2`로 제한했다.
- `SOURCE_DATE_EPOCH=1798801549`(`git show -s --format=%ct HEAD`), `PYTHONDONTWRITEBYTECODE=1`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
- 설치 검증은 모두 `PYTHONPATH=""`, HDD 외부 `cwd`, `python -B -I` 격리 프로세스에서 수행하며 `mosaic_ode.__file__`, `weaveode.__file__`, `_native.__file__`가 격리 대상 경로에 속하고 저장소 경로가 아님과 SHA-256이 wheel 내부 멤버와 일치함을 단언했다.
- `cp311`/`cp313` 호스트 설치 환경에는 `torch`가 없으므로(`~/.cache/uv`에는 `torch 2.16.0+cpu` wheel이 캐시돼 있으나 시스템/사용자 `site-packages` 미설치) `weaveode/__init__.py`의 `torch` 의존을 건너뛰기 위해 S01과 동일하게 `importlib.util.spec_from_file_location`으로 `_native*.so` C 확장 ABI를 직접 로드했다.

## R4 · 주요 계약 및 프로필 분리

- **CPU 프로필 (`cpu_profile_verified: true`):** CPU wheel은 `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`만 `DT_NEEDED`로 가지며 `libtorch`/`libcudart`/`libnvrtc`/`libmosaic_*` 의존 및 번들 동반 `.so`가 0개다.
- **Cold GPU 가속 프로필 (`excluded_refuted_in_p08`):** P08에서 `cal`/`holdout` 모두 `0/12`로 반증됐으므로 본 패키지 산출물은 가속 인증이 아니며, 단독 CPU 성공은 자동 RC(`automatic_rc: false`)가 아니다.
- **동반 `.so` 환경변수 확인:** `cpp/cowork/companion_loader.cpp`는 `MOSAIC_CUDA_FAST_LIB`와 `MOSAIC_CUDA_NVRTC_LIB`를 읽으며 `MOSAIC_CUDA_LIB`는 읽지 않는다. 두 변수 모두 누락 음성 사례로 시험해 안전 기권을 확인했다.
- **R9 게이트 진입점:** `flags="BG"`는 명시적 GPU 모듈 요청(`ExplicitModuleGpu`)이며, `flags="B"` + `use_cold_gate=True`가 R9 인과 게이트 진입점이다(`has_cost_bounds=False` 시 `dlopen` 이전 `CpuAbstainUnknownCost`, `companion_load_ns=0`).

## R5 · 산출물 해시 및 `sdist` 재빌드 재현성

| 산출물 | 크기 (B) | SHA-256 | 내부 `_native` SHA-256 |
|---|---:|---|---|
| `cp312` wheel | 2,161,567 | `e2875a7e8294023f8a600a12f0dda2d2235c72600022b72b53d677e7c6e3c4af` | `8b587e54412ffcae2aa483ef47c2096e59c9786554eee0bff9d68fe250ed8acd` |
| `cp311` wheel | 2,175,569 | `d8841f5908043098276d54fedd6fab95471b50e576dbaa49fecaaffd290dbc75` | `c0bc8e3afeada37e36705441476f4caf21e0f77acb3c025f06c689dc021d0a46` |
| `cp313` wheel | 2,165,975 | `a3b648cef7aa2ddbd13ab7cc15fd3506422fd3337ca5dd59e7e9a4a01de66ce5` | `64f3655b4c024f68289df39f047683089dc438d264bad5f5b2cf8c02ed95a7aa` |
| `sdist` (`.tar.gz`) | 218,509 | `d597781256a0e38bf86ec6c0c7c67354c9612704976fd472e55ca658c1bebbda` | 해당 없음 (`69`파일, 바이너리 `0`) |
| `package_manifest.json` | 7,898 | 파일 `e3504398a0a3db6256a54e7409d8ef8da1d44229fd2ddb57982c81363b8c1d00` | `receipt_sha256: be5d2c1a5ec222277b1c24eec0476534083b59900077284ab1dc941a1c7a2220` |

- `sdist` 내용: `include/mosaic_ode/` 헤더 `24`개, `include/weaveode/` 헤더 `2`개, `cpp/` `.cpp` `13`개, `src/` `.py` `16`개, 최상위 7개 파일(`MANIFEST.in`, `pyproject.toml`, `setup.py`, `CMakeLists.txt`, `LICENSE`, `README.md`, `VERSION`) 모두 포함, `cuda/` 및 금지 바이너리(`.so`/`.o`/`.a`/`.pyc`) `0`개. `CMakeLists.txt`는 참조/메타데이터용이며 선택 `cuda/`·CTest 하네스는 git 트리에 유지한다.
- **`sdist` 재빌드 델타 (`ad617f3e...`, `_native: e3f1347f...`):**
  - 22개 wheel 멤버 중 **20개 바이트 완전 동일**(동일 타임스탬프 `[2027, 1, 1, 11, 5, 48]`).
  - 차이 2개: `weaveode/_native.cpython-312-x86_64-linux-gnu.so` (`5,638,808` vs `5,638,856`, `+48` B) 및 이를 해시하는 `dist-info/RECORD`.
  - ELF 섹션 해시 비교 결과 실행/데이터/심볼 섹션은 모두 동일했고, 차이는 **`.debug_info`, `.debug_line`, `.debug_line_str` (`+48` B, 빌드 경로 길이 차: `tmp/src_stage_cp312` vs `tmp/sdist_unpack/mosaic_ode-0.2.0a0`), `.note.gnu.build-id`** 4개 비실행 메타 섹션에만 국한됐다.
  - 수치 패리티: 공개 API `6`경로 최대 절대차 **`0.0`**, `solve_ivp_mosaic(case_id=0, flags="B")` 101×512 SHA-256 일치(`4f397ace...`).

## R6 · 다중 Python 런타임 매트릭스 (비풀링)

| 런타임 | 빌드/의존 출처 | 호스트 `torch` / `scipy` | 검증 범위 | `DOPRI5` `abs_err` | `RODAS5P` `abs_err` |
|---|---|---|---|---:|---:|
| `3.11.18` (`/usr/bin/python3.11`) | 오프라인 `~/.cache/uv` (`numpy 2.4.6`, `setuptools 78.1.0`, `wheel 0.48.0`) | `false` / `false` (시스템 `numpy 1.26.4`는 3.12용 빌드여서 3.11 import 실패) | wheel + 격리 `--target` 직접 `_native` ABI | `7.674e-11` | `1.290e-12` |
| `3.12.3` (`.venv`) | `.venv` (`numpy 2.5.4`, `scipy 1.18.1`, `torch 2.15.0+cu132`, `setuptools 78.1.0`, `wheel 0.48.0`) | `true` / `true` | wheel + sdist 재빌드 + 공개 API(`DOPRI5`/`TSIT5`/`RODAS5P`/`BDF`/`AUTO`/`rhs_expr`) + C ABI + 동반 결함 + S01 롤백 | `7.674e-11` | `1.290e-12` |
| `3.13.7` (`~/.local/bin/python3.13`) | 오프라인 `~/.cache/uv` (`numpy 2.6.0`, `setuptools 78.1.0`, `wheel 0.48.0`) | `false` / `false` | wheel + 격리 `--target` 직접 `_native` ABI | `7.674e-11` | `1.290e-12` |

`cp312` 추가 확인: `TSIT5` `2.886e-11`, `BDF` `7.542e-09`, `AUTO`(`TSIT5`) `2.886e-11`, `RHS_EXPR_CPU` `7.675e-11`, `query_capabilities_v2` `status=0`, `moving_wrms_guard` accept=`0`/reject=`1`, `solve_ivp_mosaic(case_id=0, flags="B")` `accepted=136`·`y_final_norm=57.028557`, `gpu="on"` 콜백·`FUNCTION_ONLY`+`jac` 거부 통과.

## R7 · 동반 `.so` 결함·재배치·R9 게이트 안전 기권

재배치된 `libmosaic_cuda_fast.so`는 정확히 4개 C ABI 심볼(`mosaic_get_fast_cuda_api_v1`, `mosaic_get_fast_cuda_pde_api_v1`, `mosaic_get_fast_cuda_traj_api_v1`, `mosaic_get_fast_cuda_vector_api_v1`)만 노출하며 `libtorch`·`libnvrtc` 의존은 0개다(`PACKAGE.json`의 `relocated_companion_elf.forbidden_gpu_deps`에 표시된 `libcudart.so.13`는 CPU wheel용 필터를 공용 `inspect_elf`에서 재사용했기 때문이며 CUDA 동반물에는 정상 의존이다).

| 시험 | `companion_status` | `auto` 실행 결과 | `gpu="on"` |
|---|---|---|---|
| `fast_missing_env` (`MOSAIC_CUDA_FAST_LIB`) | `loaded=false`, `CpuOnly`, `cannot open` | `success=true`, `gpu_used=false`, `fallbacks=1`, CPU SHA 일치 | `RuntimeError` |
| `fast_missing_legacy_env` (`MOSAIC_CUDA_LIB`) | `loaded=false`, `CpuOnly`, `cannot open` | `success=true`, `gpu_used=false`, `fallbacks=1`, CPU SHA 일치 | `RuntimeError` |
| `fast_relocated_valid` (`flags="BG"`) | `loaded=true`, `FastCuda`, ABI `1/1/1` | `success=true`, `gpu_used=true`, `fallbacks=0`, `y_sha256: 6012ab39...` | 해당 없음 |
| `fast_relocated_r9_abstain` (`flags="B"`, `use_cold_gate=True`) | 별도 신규 프로세스 | `CpuAbstainUnknownCost`(네이티브·공개 API 양쪽), `companion_load_ns=0`, CPU SHA 일치 | 해당 없음 |
| `fast_bad_abi` (`abi_version=999`) | `loaded=false`, `ABI validation failed` | `success=true`, `gpu_used=false`, `fallbacks=1`, CPU SHA 일치 | `RuntimeError` |
| `fast_missing_sym` | `loaded=false`, `undefined symbol` | `success=true`, `gpu_used=false`, `fallbacks=1`, CPU SHA 일치 | `RuntimeError` |
| `fast_truncated_size` (`struct_size=8`) | `loaded=false`, `ABI validation failed` | `success=true`, `gpu_used=false`, `fallbacks=1`, CPU SHA 일치 | `RuntimeError` |
| `fast_corrupt` (비-ELF 텍스트) | `loaded=false`, `file too short` | `success=true`, `gpu_used=false`, `fallbacks=1`, CPU SHA 일치 | `RuntimeError` |
| `nvrtc_missing_env` / `nvrtc_bad_abi` / `nvrtc_missing_sym` | 해당 없음 | `ast_cpu_gil_released`, `gpu_used=false`, 명시 오류 사유 | `RuntimeError` |

## R8 · 업그레이드·S01 롤백·재업그레이드 리허설

1. P11 `cp312` wheel 설치 → `_native: 8b587e54...` 확인 → 공개 API 6경로 + `case_id=0` (`4f397ace...`) 성공.
2. S01 `cp312` wheel(`66d35064...`)로 교체 → `_native: 73e1939a...` 전환 확인 → 동일 공개 API 6경로 최대 절대차 **`0.0`**, `case_id=0` SHA-256 일치(`4f397ace...`).
   - 호환성 기록: S01(2026-12-30)은 P06에서 추가된 `_native.solve_ivp_mosaic`의 `allow_gpu_cowork` 등 신규 kwargs와 반환 키 `gate_decision` 이전 버전이므로 공통 `flags="B"` 시그니처로 패리티를 대조했다.
3. P11 `cp312` wheel 재업그레이드 → `_native: 8b587e54...` 복귀 → 최대 절대차 **`0.0`**, `case_id=0` SHA-256 일치.

## R9 · 발행자 분리 및 P02/P12 영수증 호환

- `package_manifest.json`의 최상위 발행자는 `"issuer": "mosaic-p11-packager"`이며 중첩 발행자/서명자 키가 없다.
- `tests/test_recovery_package.py`에서 P02 `verify_package_receipt(..., require_package_file_sha256=True)`로 가상 P12 감사자(`"mosaic-p12-independent-auditor"`) 통과, 동일/대소문자 변형 발행자 `self_attestation` 거부, 및 변조된 `package_file_sha256` `unbound_package_file` 거부를 검증했다.
- `release_eligible: false`, `automatic_rc: false`, `release_authority: false`.

## R10 · 저장공간·정리 및 잔여 위험

- 임시 언팩/스테이징/설치 디렉터리(`tmp/`, `127,736,792` B) 삭제 완료(`tmp_removed: true`).
- 보존 HDD 산출물(`/media/cosmosapjw/backup/mosaic_recovery_20270101_runs/P11/`): 총 `6,908,079` B (`dist/` `6,721,620` B, `logs/` `178,561` B, `package_manifest.json` `7,898` B).
- 여유 공간 변화: NVMe `215,158,550,528` → `214,976,008,192` B, HDD `481,059,758,080` → `478,084,050,944` B.
- 잔여 한계: (1) `cp311`/`cp313` 시스템·사용자 환경의 `torch`/`scipy` 미설치로 전체 `mosaic_ode` import 대신 `_native` 직접 ABI 검증만 수행, (2) CUDA 동반물 `racecheck` 타임아웃과 P08 `0/12` 반증 미해소, (3) `sdist`는 CPU 빌드용이며 `cuda/`·CTest 하네스 미포함, (4) `P12` 독립 감사 전까지 `NODE_CLOSEOUT.json` 미발급.

## C1–C10 · 실행 및 검증 기록

| 단계 | 수행 내용 | 결과 |
|---|---|---|
| C1 | `setup.py` 소스 12개, 로컬 헤더(`include/mosaic_ode/*`, `include/weaveode/*`), `pyproject.toml`, `CMakeLists.txt`, `.venv` 도구(`pip` 부재, `uv` 오프라인 캐시) 점검 | 완료 |
| C2 | `MANIFEST.in` 작성(`global-exclude *.so ...` 포함) | 완료 |
| C3 | `benchmarks/run_recovery_package.py` 구현(HDD 격리 스테이징·빌드·설치·ELF·동반 결함·S01 롤백·매니페스트) | 완료 |
| C4 | 1차 실행에서 `moving_wrms_guard` Reject 값(`e_hat=0.1` → `verdict=1`) 단언 수정 | 해결 |
| C5 | 2차 실행에서 Python 3.11 시스템 `numpy 1.26.4` 모듈 오염 방지(호스트 `torch`/`scipy` 프로브 별도 프로세스 분리) 및 `_native*.so` 직접 로드 반영 | 해결 |
| C6 | 3차 실행에서 R9 테스트 진입점(`flags="BG"` → `flags="B"` + 공개 API 동시 확인) 및 S01 구버전 `allow_gpu_cowork`/`gate_decision` 호환 수정, `cp313` 캐시 `numpy 2.6.0` 동적 메타 기록 | 해결 |
| C7 | 최종 클린 실행 성공(`elapsed: 234.88s`, `status: achieved`, `tmp/` 삭제 완료) | 통과 |
| C8 | `tests/test_recovery_package.py` 작성 및 실행(`3 passed in 2.30s`) | 통과 |
| C9 | Suite A 검증: `ctest build-verify` `10/10`, `validate_harness.py`, `validate_mosaic_v10q.py`, `validate_mosaic_shared.py --self-test`, `validate_production_recovery.py`, `git diff --check` | 전부 통과 |
| C10 | `PACKAGE.json` 및 `THEORY_R1_R10_KO.md` 작성, 소유 범위 외 무수정·미커밋 확인 | 완료 |
