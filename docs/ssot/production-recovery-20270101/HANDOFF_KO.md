# 로컬 에이전트 인계 · MOSAIC-ODE

아래 지시를 그대로 전달해도 된다. 인계 시점의 원격 HEAD를 확인하고 소스가 바뀌었으면 차이부터 대조한다.

```text
cosmosapjw-quantum/MOSAIC-ODE의 research/production-recovery-20270101에서 이어간다. 배포 판정은 HOLD다. work/mosaic-shared-s01-20261230의 db020119df53de7cacfe2f21b216c5c034a89744가 기준이다. 기존 S01–S10은 CLOSED이므로 재개하거나 덮어쓰지 않는다. research/s06-cold-ivp-20261230의 fcb714a34cb4d27d52b6bd5374f6b66313657cd6은 대조용이다. 통째로 병합하지 않는다.

git status --short --branch, git research status부터 읽고 아래 fetch·해시 검사를 한다. 로컬 에이전트의 기존 브랜치·dirty 파일·AGENTS.md와 빌드·GPU 작업을 보존한다. 새 clone, clean room, 전용 GPU, 유휴 대기는 요구하지 않는다. 기존 경로가 충돌하면 그 부분만 분리한다. 타 작업 중단·reset·clean·강제 push 금지다.

AGENTS.md와 거기서 지시한 계약, SSOT_SHARED.json, research/production_recovery_20270101/{README.md,THEORY_KO.md,EXECUTION_STATE.json}, docs/ssot/production-recovery-20270101/{DAG.json,DEVELOPMENT_PLAN_KO.md}를 읽어라. 검증기 두 개를 돌려 기존 HOLD와 후속 ready를 구분한다. 최초 P01 후보/빌드와 P02 독립 원장·판정기를 서로 다른 담당자로 병행한다. 현재 새 GPU 지원·가속이나 RC는 미인증이다. 계획 밖 새 노드를 증식시키지 않는다.

각 노드의 입력과 수락 조건을 동결하고 R1–R10, C1–C10 순서로 실수행한다. 기존 증거는 후보·입력·실행 의미 일치 시 재사용한다. 특히 보존된 cal0 원시 자료부터 읽고 새 실험으로 둔갑시키지 않는다. 공개 integrated_driver의 capability 덮어쓰기와 고정 시간 범위, CPU 기권 추가비, controller 이력을 확인한다. 가상 예산 probe는 진단이다. 비공개 상수나 강제 GPU 결과를 자동 선택에 대입하지 않는다.

P08 전에는 교정·보류 신규 캠페인을 열지 않는다. P08 동일 셀·경로 양 블록 0.8 조건과 P09 자동 정책 동결, P02 독립 근거 및 P10 선행이 충족되기 전에는 확인 프로세스 0개다. 과거 S09는 계속 닫힌다. 실패해도 P04 외부 비교·P11 CPU 배포 복구는 가능한 범위에서 진행하고, P12에서 실패·차단까지 읽어 유한 종결한다. 구조 검증기의 ready가 과학적 권한을 주지 않는다.

실행 결과는 연구 디렉터리의 Pxx 아래에 보존한다. 입력과 상위 영수증 SHA, 실제 명령·환경·실패·독립 검토 및 수정 증거를 기록한다. 종료마다 상태 검사와 대상 회귀, 해당 파일만 커밋, 허용된 후속 작업 브랜치 push와 원격 SHA/tree 대조, 명시 목록으로 검증한 로컬 HDD 백업을 수행한다. 병합·태그·배포는 하지 않는다. 최종 보고에는 달성, 범위 내 기각, 제한, 차단과 다음 실행 가능한 ID를 구별한다.
```

## 현재 checkout을 바꾸지 않는 확인

```bash
git status --short --branch
git research status
branch=research/production-recovery-20270101
git fetch --no-tags --no-write-fetch-head origin "refs/heads/$branch:refs/remotes/origin/$branch"
tip=$(git rev-parse "refs/remotes/origin/$branch")
git show -s --format='%H %T %s' "$tip"
git merge-base --is-ancestor db020119df53de7cacfe2f21b216c5c034a89744 "$tip"
git merge-base --is-ancestor 420bf5798ca8ce2ba7cac55df67fb7f5cca2ab39 "$tip"
git show "$tip:docs/ssot/production-recovery-20270101/DAG.json" | sha256sum
git show "$tip:docs/ssot/production-recovery-20270101/DEVELOPMENT_PLAN_KO.md"
```

DAG SHA-256은 `14dc8f8bfacca6c094bb556c08f2ab24f40b752226ed4654fae51d0d2a3096bc`이다. 인계 커밋을 기반으로 사용 가능한 작업 위치에서 다음을 실행한다. 후속 커밋이 있으면 이미 완료된 항목의 영수증을 검증하고 그다음부터 진행한다.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B tools/validate_mosaic_shared.py --self-test
python -B tools/validate_production_recovery.py
python -B research/production_recovery_20270101/verify_theory.py
python -B -m pytest -q -p no:cacheprovider tests/test_recovery_*.py tests/test_shared_cost_runner.py tests/test_shared_release.py
```

검사에서 `build-verify/mosaic_cohort_cowork_v10p`가 다른 버전이거나 없어 skip되면 P01에서 일치하는 버전을 빌드해 다시 확인한다. 원본 `cal0` 재생에는 [연구 기록](../../../research/production_recovery_20270101/README.md)의 `--verify`를 사용한다.
