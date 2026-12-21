# MOSAIC-ODE v1.0 판정 · HOLD

2026-12-21에 12개 노드의 실행 판정을 마쳤다. 추가 노드는 없다. **정식 출시와 RC 승격을 보류한다.** [지원표](SUPPORT_MATRIX.json)에서 각 노드의 검증 범위와 실제 근거를 확인할 수 있다. 포트 검증은 제한된 기능 또는 부정 결과를 담은 보고서의 검증이다.

## 출시를 막은 결과

[N11](../N11/QUALIFICATION_REPORT_KO.md)의 필수 첫 단일 IVP 180쌍 중 적격 쌍이 없다. 공용 호스트에서 얻은 CPU 궤적은 12개 셀 모두 101점에 도달했고 10개 셀이 외부 오차 상한을 충족했다. 두 차원의 Brusselator에서 1e-8 목표를 초과했다. N04가 제공하는 2변수 전환과 N10의 스칼라 그래프는 512–4096차원에서 자동 협업의 순가속을 증명하지 못한다. 네 가지 통합 조합과 전수 수치 안전성 감사도 남았다. 속도비와 신뢰구간을 보고하지 않는다.

## 검증과 복원

- [회귀](verification.log)에서 Python 56개, CPU 5개, CUDA 구성 14개가 통과했다. 원장 종결 이후 추가한 별도 검사는 tests/test_v10_closeout.py에 있다.
- [UBSan 최초 실패](asan_before.log)는 C 열거형 표현 검증을 고쳐 [재실행 5개](asan_ubsan.log) 모두 통과했다. [장치 실행](device_suite.log) 9개에 memcheck·racecheck·synccheck를 수행했다. [할당 측정](allocations.log)은 워밍한 N03 경로만 포함한다.
- [패키지 소스](SOURCE_COMMIT) c363707은 최종 판정 문서를 넣기 전 실행 코드다. 깨끗한 소스에서 MOSAIC_PACKAGE_GPU=1 PYTHON=/path/to/python ./scripts/package_release_v1.sh /empty/output 명령으로 빌드한다. Python 3.12 격리 환경에서 설치·의존성 확인 후 python -I installed_smoke.py로 CPU 적분과 GPU 아레나를 검사했다. [설치 기록](package.log), [검사합](SHA256SUMS), [오프라인 복원](bundle_verify_v1.log)을 보존했다.
- 로컬 결과물은 artifacts/bootstrap/n12-c363707/에 있다. 버전은 0.2.0a0이며 CUDA 동반 라이브러리는 실험용이다. Python 기본 솔버가 이 라이브러리로 자동 가속되지는 않는다. 공개 패키지나 릴리스 태그를 발행하지 않았다.

정칙 질량행렬은 실험, DAE는 연구 전용이다. 다른 GPU 세대와 CUDA 12, 다른 LibTorch ABI, 모든 경로의 무할당, 전용 호스트 비교, 별도 독립 검토자의 승인은 확인하지 못했다.
