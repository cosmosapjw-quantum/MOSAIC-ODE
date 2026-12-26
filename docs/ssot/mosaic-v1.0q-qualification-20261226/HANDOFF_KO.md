# 로컬 에이전트용 인계 프롬프트

아래 요청 전체를 로컬 에이전트에 전달한다. 코드 블록 안의 명령은 점검 대상 저장소 루트에서 실행한다.

---

cosmosapjw-quantum/MOSAIC-ODE의 단일 IVP ODE production 자격 회복 작업을 맡아줘. 기준 브랜치는 `review/production-qualification-20261226`이고 동결 심사 기준점은 `3bcf3dfabdd73a26ff96bb6ee4224612f8b4e319`, CPU_LIVE.json의 수치 검증 소스는 `bfc8010cac1166cd7ea0cdd20ff10e7f63f3ac5c`이다. 사용자가 전달한 최종 SHA를 EXPECTED에 설정하고 현재 편집을 먼저 확인해. 원본 세 계획은 DAG_CLOSED이며 최신 과거 판정은 SCOPED_RC, 이번 심사는 HOLD다. 병합, 버전 승격, 태그, 패키지 게시, 외부 유료 컴퓨팅, 로컬 모델 추론은 이 인계 범위에 포함되지 않는다.

```bash
git remote get-url origin
git status --short --branch
git fetch origin review/production-qualification-20261226
test "$(git rev-parse FETCH_HEAD)" = "${EXPECTED:?set the reviewed commit}"
git merge-base --is-ancestor bfc8010cac1166cd7ea0cdd20ff10e7f63f3ac5c FETCH_HEAD
git worktree list
df -B1 / .
git research status
```

origin·SHA·조상이 다르면 병합하지 말고 차이를 남겨. 수정 중인 트리나 다른 연구 작업을 건드리지 마. 적격한 깨끗한 작업 공간에서 확인한 SHA를 기준으로 별도 작업 브랜치를 만들고, 기존 빌드와 호환 캐시를 우선 사용해. 필요할 때만 격리해. 실제 작업 디스크와 시스템 디스크를 모두 점검하고, 로컬 200 GB 예약 정책과 현재 하니스의 admission을 적용해. 큰 산출물은 설정된 HDD에 두고 75 반환 시 큰 재빌드와 GPU 실험을 연기해. GPU 보호 표시와 실제 실행 중인 프로세스를 모두 확인하고 전용 호스트가 확보되지 않으면 정식 측정을 시작하지 마.

먼저 AGENTS.md, SSOT_QUALIFICATION.json, research/mosaic_v10q_qualification/RELEASE_REVIEW_KO.md, THEORY_KO.md, docs/ssot/mosaic-v1.0q-qualification-20261226/DEVELOPMENT_PLAN_KO.md, DAG.json, research/mosaic_v10q_qualification/EXECUTION_STATE.json 및 원래 검증 프로토콜 §3–4를 읽어. 다음 명령으로 바뀌지 않은 근거와 평가 가능성을 검증해.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B tools/validate_mosaic_v10q.py
python3 -B harness/tools/validate_harness.py
(cd research/mosaic_v10p_prodgrade/N06 && sha256sum -c SHA256SUMS)
python3 -B -m benchmarks.review_cold_policy
```

첫 상태는 M10Q-N01만 ready다. 새로 실행한 것으로 간주하지 마. 기존 입력을 정상적으로 다시 읽었다면 cost_admissible_cells=0, cold_official_valid=0, unaudited_arms=720, decision=HOLD다. 다른 값이면 입력·버전·부동소수점·정책 불일치를 먼저 찾아. 기존 N05/N06를 출력 대상으로 실행하지 마.

기준점 이후 C ABI 열거값과 Python 차원 검사까지 고친 최종 SHA로 확장을 재빌드해. 심사 환경에서 LeakSanitizer 실행이 막혔으므로 지원 호스트에서 누수 검사를 별도로 시행해. N01에서 빌드 ID와 지원표를 고정하고 깨끗한 CPU 설치·import·CTest·pytest 검사를 실행해. CMake의 mosaic_cohort_cowork_v10p는 EXCLUDE_FROM_ALL이라 별도 타깃으로 빌드해야 해. CPU 재현은 심사 보고서의 명령을 사용해. CPU pytest가 읽는 N05 정적 JSON과 신규 12문제 실행은 구분해. 실장치 준비 후에는 build-cuda-verify의 mosaic_native_factorial_driver 및 mosaic_cuda_fast와 NVRTC·LibTorch 동반 라이브러리를 빌드하고 아래 필수 검사를 포함해.

```bash
MOSAIC_REQUIRE_CUDA=1 python3 -B -m pytest -q tests/test_v10p_factorial.py -m cuda
```

이후 실제 입력 포트가 충족된 노드만 순서대로 진행해. N02와 N03을 병행하되 원식 FP64 스텝 재생을 우선해. 현재 공개 API의 false_acceptances=None과 과거 호환 API의 정수 0을 독립 증거로 계산하지 마. 독립적인 residual·LTE·제약·분기 재생 경로를 만들어 정상 대조군과 실제로 거부해야 할 손상 스텝을 모두 시험해. 각 팔의 수락 ID 집합이 완전히 일치하고 오수락이 정수 0일 때만 검증으로 인정해. N04와 N05에서 실제 신규 배터리와 장치 검증을 각각 통과시켜.

N06에서는 동일 커널의 별도 교정 격자만 써. 512/2048 Brusselator·2048 Gray–Scott·4096 Allen–Cahn 확인행과 기존 warm 시간을 교정 입력으로 쓰지 마. JFNK의 비용을 PCR·ERK에 대입하지 마. 초기화·전송·동기화·폴백 비용을 포함한 비용식이 동결 여유율 0.8에서 모두 기권이면 N09의 360 cold 프로세스를 재실행하지 마. N07에서 상호작용과 정책을 동결하고 N08 외부 비교와 N09 정식 측정은 시간적으로 분리해. cold 180쌍 완전성·실제 GPU 실행·95% 하한 >1·문제군별 ≥1·엄격한 두 오차를 유지해. 전용 장비 미확보, 음성 결과 또는 실행 불가도 원장에 기록하고 N10이 이를 읽어 HOLD로 마감할 수 있게 해.

노드마다 현상의 최소 재현 → 원인과 수식 → 구현 → 회귀·과학 대조 → 독립 검토 한 번 → 판정과 증거 저장 순서로 진행해. 동결 DAG를 편집하지 말고 실행 원장에만 상태를 쓰고 해당 Nxx 폴더에 BUILD/RESULTS, NODE_CLOSEOUT.json, 재현 명령, 실패와 복구점, 해시를 남겨. 작업 브랜치에서 노드별 commit과 허용된 push 후 원격 SHA·tree를 대조해. 임시 파일은 소유권과 복구 가능성을 확인하고 정리해. 최종 응답에 실제 실행 노드, 원격 SHA, 검사별 분모와 실패·제외, 오수락 검증 범위, 비용식, 다음 착수점과 정확한 차단 사유를 한국어로 보고해.
