# 로컬 에이전트 인계 · MOSAIC-SHARED-20261230

MOSAIC-ODE의 공유 장비용 production 자격 회복을 맡아줘. 현재 HOLD다. 사용자가 전달한 EXPECTED에 고정한 커밋부터 시작해. 목적은 첫 단일 IVP에서 수치 검증과 초기화 비용을 포함한 순가속을 함께 입증하는 거야. R1–R10과 C1–C10의 이번 심사·수정은 이미 실행했어. 다음은 별도 후속 DAG의 S01과 S02야.

## 시작과 작업 보호

**다른 연구를 계속 허용해.** 전용 호스트·GPU, 새 계정·복제·worktree, 부하가 낮아질 때까지 대기하거나 트리 전체를 비우는 절차를 선결 조건으로 삼지 마. 현재 수정과 세션을 먼저 확인하고 로컬 AGENTS.md 수정 사항은 보존해. 다른 작업의 프로세스·캐시·브랜치·데이터는 건드리지 마. 전용 장치가 있다는 표시를 조작하거나 과거 Q 실행기로 새 자격을 발급하지 마.

```bash
set -eu
git remote get-url origin
git status --short --branch
git worktree list
git fetch origin review/shared-production-20261230
test "$(git rev-parse FETCH_HEAD)" = "${EXPECTED:?use the commit provided in chat}"
git merge-base --is-ancestor 5326c6ae3997fec84a250b730ea37868353708fc "$EXPECTED"
git diff --name-status HEAD "$EXPECTED"
git show "$EXPECTED:SSOT_SHARED.json"
df -B1 / .
git research status
(cd -P "$HOME/ctxc" && "$HOME/.local/bin/ctxc" resource status)
```

origin은 cosmosapjw-quantum/MOSAIC-ODE인지 확인해. FETCH_HEAD가 앞서 있으면 고정 SHA가 조상인지 검토하고 다른 사람의 변경과 합치지 마. 기존 개발 세션에 영향이 없고 편집 경로와 겹치지 않으면 현재 checkout에서 `git switch -c work/mosaic-shared-s01-20261230 "$EXPECTED"`를 써. 이미 브랜치가 있으면 로그와 원장을 확인해 재개해. 다른 작업이 같은 경로를 사용 중일 때만 필요한 경로를 별도 작업 공간에 배치해. stash, reset, clean, 강제 체크아웃과 타 작업 정리는 금지해.

워크스테이션의 현행 저장공간 규칙과 200 GB 예약을 존중해. 대형 작업 전 `git research admit ESTIMATED_PEAK_BYTES`에 실제 예상 쓰기량을 넣어. 75면 작은 검산·기존 캐시·스트리밍을 우선해. 대형 원장과 증거는 설정된 HDD에 둬. CTXC가 있는 호스트에서는 실제 여유량을 확인하고 `$HOME/.local/bin/ctxc resource run OWNER --cores N --ram-mib R --vram-mib V --wait-s S -- COMMAND ARG...` 형식으로 작업 단위만 예약해. 로컬에 설치된 명령 도움말과 현재 정책을 확인해. CPU 대조는 한 스레드, GPU 작업은 예약된 VRAM 안에서 한 번에 한 팔로 제한해. GPU가 부족하면 해당 단위만 연기하고 준비된 CPU 작업을 계속해. 로그에는 집계 부하와 사용량만 써.

## 첫 실행

AGENTS.md와 해당 과학 계약, SSOT_SHARED.json, 이 폴더의 DEVELOPMENT_PLAN_KO.md와 DAG.json, `research/mosaic_shared_20261230/` 아래 RELEASE_REVIEW_KO.md·THEORY_KO.md·EXECUTION_STATE.json, 원 검증 프로토콜 §3–4를 읽어. 예전 Q의 전용 호스트 지시는 닫힌 Q에만 해당해. 아래 명령은 이번 브랜치에서 실행해.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B tools/validate_mosaic_shared.py --self-test
python3 -B tools/validate_mosaic_v10q.py
python3 -B harness/tools/validate_harness.py
python3 -B -m benchmarks.calibrate_v10q_cost --verify
python3 -B -m benchmarks.replay_shared_cost
```

처음이라면 ready는 S01과 S02이며 기존 두 교정의 cold 적격 셀은 각각 0/12야. 원장에 새로운 진행 내역이 있으면 준비된 다음 노드부터 재개해. 이전 원장과 Q의 105개 해시를 보존해. SHA256SUMS에 있는 파일은 동결된 입력이야.

- **S01**에서 심사 보고서의 CPU 빌드 절차와 `scripts/verify_preproduct.sh`를 실행해. 기존 스크립트는 pytest가 먼저라서 CMake 기본 타깃과 `mosaic_cohort_cowork_v10p`를 미리 빌드해야 해. 스크립트의 임시 wheel-test 정리 대상이 타 작업 경로면 그 구간은 분리해. 소스 외부 wheel 검사, 확장 ABI, 필수 CUDA 누락 시 실패를 확인해.
- **S02**는 기존 실행 파일의 해시를 확인하고 시작해. 결과용 HDD에 새로운 경로를 지정하고 아래를 실행해. 서로 다른 시간대와 seed, 블록 수를 결과 전에 정해. 같은 디렉터리를 재사용하지 마. 실행 파일의 재링크와 측정이 겹치지 않도록 실제 측정 대상만 고정해.

```bash
python3 -B -m benchmarks.shared_probe --binary build-verify/mosaic_cohort_cowork_v10p \
  --out "${HDD:?new trial root}/control" --mode control --blocks 4 --keep-ledgers
python3 -B -m benchmarks.shared_probe --binary build-verify/mosaic_cohort_cowork_v10p \
  --out "${HDD:?new trial root}/abstain" --mode cpu-abstain --blocks 4 --keep-ledgers
```

## 이후 진행

S03은 남아 있는 원시 로컬 원장을 우선 검산하고 손상 표본을 추가해. 동일 빌드의 S04 수치 대조와 S05 실장치 검사는 병행해. CUDA 필수 모드에서 `MOSAIC_REQUIRE_CUDA=1 python3 -B -m pytest -q tests/test_v10p_factorial.py -m cuda`를 포함해. 교정 격자의 warm 변경, sanitizer, NVRTC·LibTorch·실제 GPU 실행을 새로 증명해. S05에서만 장치 진단용으로 shared_probe의 serial-gpu·overlap-cowork와 --cuda-lib를 써도 돼. 이 강제 경로로 자동 정책의 성공을 주장하지 마.

S06은 정확도 12/12와 실장치 증거를 결합한 뒤 직렬·중첩의 실제 벽시계와 셀 제외 예측을 검증해. CPU 최종 수락 수처럼 완료 뒤에만 아는 값을 사전 결정에 쓰지 마. 고정 0.8 비용 여유를 통과하는 경로가 0개면 S07·S09를 차단하고 360개 cold 프로세스를 시작하지 마. S08은 S04 뒤 CPU 대조로 계속할 수 있어. S06부터 각 노드의 새 공유용 실행기를 개발해. 원 Q 출력 경로를 재사용하지 마. S07의 상호작용·정책 동결 후에만 S09의 분리 확인 자료를 열어. 180 cold 쌍, 180 warm 쌍의 정확도·비용·장치·오수락과 블록 민감도 조건은 계획 그대로 지켜.

각 노드는 R1–R10 후 C1–C10을 실제 진행하고 실패·회귀·독립 검토를 보존해. 진행은 EXECUTION_STATE.json과 각 Sxx의 결과·NODE_CLOSEOUT.json에만 기록해. 실행 증거와 코드 변경을 노드별로 commit하고 작업 브랜치에 push한 뒤 원격 SHA/tree, 복구 가능한 로컬 백업과 재개 지점을 대조해. 판정을 바꿀 때는 S10에서 후보별 과학 검사기를 먼저 구현하고 거짓 승격을 거절하는 시험을 추가해. 현 구조 검사기의 HOLD를 단순히 삭제하지 마.

상류 기각·차단도 S10이 읽어 명시적으로 종결해. 최종 보고에는 실제 실행 분모, 누락·제외, 실패 원인, 지원 범위, 판정과 원격 링크를 한국어로 남겨. 새 계획 자동 생성, main 병합, 태그·배포·유료 컴퓨팅은 인계 범위에 없어.
