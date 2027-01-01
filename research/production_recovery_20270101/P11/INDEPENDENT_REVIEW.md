# P11 독립 검토 보고서 (`mosaic-independent-review`)

- **판정:** **`PASS_WITH_NOTES`** (차단 결함 **0**건, 경미/정보성 메모 **5**건, 읽기 전용 독립 감사)
- **검토 대상:** `MOSAIC-RECOVERY-20270101` / `P11` (`설치·호환성과 복구 리허설`)

## 검증 요약
- **소스 무결성:** `git diff 4a21611 -- cpp/ include/ cuda/ src/ setup.py pyproject.toml CMakeLists.txt` 공백(`RC=0`), `git diff --check` 정상, `HEAD`(`4a21611e...` / tree `53c8babf...`) 및 `P01`/`P02`/`P03` 선행 영수증 해시 전수 일치.
- **JSON·해시·산출물:** `PACKAGE.json` 및 HDD `package_manifest.json` 엄격 JSON(중복 키·`NaN`/`Inf` 0) 통과. 9개 핵심 해시(`MANIFEST.in` `5144e0e6...`, `PACKAGE.json` `5c41d9c8...`, `package_manifest.json` `e3504398...`, `cp312` `e2875a7e...`, `cp311` `d8841f59...`, `cp313` `a3b648ce...`, `sdist` `d5977812...`, S01 복귀 wheel `66d35064...`, `libmosaic_cuda_fast.so` `6f0cc086...`), `receipt_sha256`(`be5d2c1a...`), `candidate_sha256`(`bb08f391...`, 62파일), 매니페스트 `outputs` 47개·로그 34개 전수 일치. 4개 wheel `zipfile.testzip()` 무결, 멤버 22개, 단일 `_native*.so`, 번들 동반 `.so` 0개.
- **`sdist` 완전성:** 총 69파일, `setup.py` `sources` 12/12, `include/mosaic_ode/step_fingerprint.hpp` 및 `include/mosaic_ode` 24개·`include/weaveode` 2개 전수 포함, `cuda/` 및 컴파일 바이너리 0개.
- **계약·권한·공개:** `cpu_profile_verified: true`, `cold_gpu_acceleration_profile: "excluded_refuted_in_p08"`, `automatic_rc: false`, `release_eligible: false`, `release_authority: false`, 단일 최상위 `issuer: "mosaic-p11-packager"`.
- **로그·테스트 재생:** 34개 로그 전수 `rc=0`. `sdist` 재빌드 패리티(`max_abs_diff=0.0`, `case0` SHA `4f397ace...` 일치), `cp311`/`cp313` 직접 `_native` 풀이(`7.674e-11`/`1.290e-12`), 동반 `.so` 재배치(`FastCuda` ABI 1/1/1)·R9 사전 기권(`CpuAbstainUnknownCost`, `companion_load_ns=0`)·Fast 6종/NVRTC 3종 안전 폴백, S01 롤백·재업그레이드(`8b587e54` → `73e1939a` → `8b587e54`, `max_abs_diff=0.0`, `case0` SHA 일치), `tmp/` 정리 확인. `pytest -q -p no:cacheprovider tests/test_recovery_package.py` → `3 passed in 1.10s`.

## 경미/참고 사항 (비차단)
1. `cp311` `host_scipy`: `/usr/lib/python3/dist-packages/scipy/__init__.py`가 있으나 시스템 `numpy 1.26.4`(3.12 빌드)의 `_multiarray_umath` 누락으로 import 실패함(`PACKAGE.json` `reason`이 마지막 줄로 절단; `THEORY_R1_R10_KO.md`에 원인 명시).
2. `relocated_companion_elf.forbidden_gpu_deps`: `inspect_elf` 공용 필터 재사용으로 `libcudart.so.13`가 표기됨(`libtorch`/`libnvrtc` 0건). `license_metadata: ""`는 PEP 639 `License-File: LICENSE` 사용 때문.
3. `fast_relocated_valid`는 재배치 로딩 검증 용도(수치 검증은 동일 `6f0cc086...` 기준 P05). `sdist` 재빌드 차이는 `.debug_*` 3개 섹션(`+48` B)·`build-id`·`RECORD`에 한정(20/22 바이트 동일).
4. P12에서 `verify_package_receipt(..., require_package_file_sha256=True)` 호출 시 `package_file_sha256`은 **원본 파일 SHA-256**(`e3504398...`)을 결속해야 함.
