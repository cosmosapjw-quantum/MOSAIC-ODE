# S10 이론 분석 (R1–R10) — 독립 재현과 출시 판정

- 계획 ID: `MOSAIC-SHARED-20261230`
- 노드: `S10` (`독립 재현과 출시 판정`)
- 선행 노드 (`all_terminal`): `S01`–`S09` 전체 최종 상태(달성 6, 범위 내 기각 1, 차단 2)

## R1. 질문과 판정 원칙
공유 워크스테이션 운용 조건에서 `MOSAIC-ODE`가 **production release(`PRODUCTION_RELEASE`)** 자격을 획득했는가? 판정 원칙은 무관용이다:
- `PRODUCTION_RELEASE`: `S01`–`S09` **전원 `completed / achieved`**, `cold` 180쌍 + `warm` 180쌍 확인, 오수락 `0`, 무권한 도함수 `0`, 패키지·재배치·롤백·독립 감사 통과 시에만 허용.
- `SCOPED_RC`: 명시적 제한 범위 계약, 안전성(`0` FA), 패키지·롤백 검증 통과 시에만 별도 심사 가능.
- `HOLD`: 어떤 필수 증거라도 기각·차단·미확인이면 정직하게 유한 종결한다.

## R2. 선행 9개 노드 최종 증거 요약
| 노드 | 상태 | 결과 | 핵심 수치 / 비고 |
|---|---|---|---|
| `S01` | `completed` | `achieved` | 오프라인 CPU wheel (`cp311/312/313`), C9 감사, `pytest 301 passed` |
| `S02` | `completed` | `achieved` | 3개 사전 고정 시간대 `W1–W3`, `control` `b_noise=0.054542` (`ratio=1.0107`) |
| `S03` | `completed` | `achieved` | `step_oracle.py`·`step_audit_jsonl.hpp` 보강, `2,631`스텝 `0` FA, 음성 대조 `26/26`, 누락 `29,900`건 `null` 보존 |
| `S04` | `completed` | `achieved` | API `21/21`, 최세밀 격자 5차 `>=4.94` (`TSIT5` 초기 `h=0.25->0.125` `4.49`), `12/12` 셀, `20,704`스텝 `0` FA |
| `S05` | `completed` | `achieved` | 동반 `.so` 3종 HDD 빌드, `12/12` 격자(`cal 16×16/32×32`), `sanitizer 18/18`, `5,263`스텝 `0` FA, 자연 인계 `false` |
| `S06` | `completed` | `refuted_within_scope` | 단일 슬랩 256B 아레나·`causal-gate`, `8,742`스텝 `0` FA, `cal`/`holdout` 모두 **`0/12` 적격**(최소 `init/budget=3.80×/3.92×`), 자연 인계 `0/72` |
| `S07` | `blocked` | `null` | `S06` `0/12` 적격으로 차단 |
| `S08` | `completed` | `achieved` | `72`칸 CPU 외부 대조(`matched=3, unmatched=31, unavailable=36, failed=2`), CVODE 6.4.1 포함, 포괄적 우월성 금지 |
| `S09` | `blocked` | `null` | `S06` `0/12` 적격 및 `S07` 차단으로 **`0/360` cold 확인 미실행** |

## R3. 지원 범위 vs 기각 주장
- **입증된 범위 (`CPU 코어` / `장치 단독`):**
  - CPU ODE API 및 수치 정확도(`S01`, `S03`, `S04`), `0` FA 독립 원장 검산.
  - 일부 동일 오차 CPU 외부 대조(`S08`: `scipy_radau` Brusselator `512/2048` `7.81×/6.20×`, `sundials_cvode` Gray–Scott `2048` `3.81×`; 단 권한/선형솔버 비대칭 명시, 포괄적 우월성 금지).
  - 공유 GPU 장치 실행 무결성(`S05`: `18/18` sanitizer, `5,263`스텝 `0` FA) 및 교정 밖 warm 대규모 가속 탐색(`Brusselator-1D n=16384` `7.31×`, `Allen-Cahn-2D n=65536` `24.21×`).
- **기각·보류된 주장:**
  - 고정 12셀 격자에서 cold 단일 IVP 순가속(`0.8` 여유) 및 자연 `delay=0` `overlap-cowork` 가속.
  - `S07` 16조합 상호작용 동결, `S09` 360 프로세스 확인, `36/72` 미설치 외부 솔버(`hairer_radau5`, `diffsol`, `vigilode`) 대비 포괄적 우월성.
  - 과거 누락 원장 `29,900`건의 `0` FA 간주.

## R4. 근본 병목 및 첫 실패 입력
- **첫 실패 노드/입력:** `S06` (`cal-0..3 × {1e-4, 1e-6, 1e-8}`, 특히 최선 셀 `cal-1:1e-08`: `init_hi=343.27 ms` vs `budget=90.25 ms` `cal`, `351.46 ms` vs `89.61 ms` `holdout`).
- **담당 경로:** `cuda/device_trajectory_kernels.cu`(CUDA primary context 최초 생성 비용 지배) 및 `benchmarks/cohort_cowork_v10p.cpp`.

## R5. 패키징·재배치·롤백 검증 계약
HDD 격리 환경(`/media/cosmosapjw/backup/mosaic_shared_20261230_runs/s10/`)에서 tracked `HEAD`를 `git archive`로 스테이징해:
1. 후보 `wheel` + `sdist` 빌드 및 소스 외부 임시 venv 설치·`import mosaic_ode`·`solve_ivp` 검증.
2. **빈 `LD_LIBRARY_PATH`에서 wheel-layout `$ORIGIN/` 단독 동반 `.so` 3종 재배치 검증**(`S05 MEDIUM-1` 해소). (주: 검증 wheel은 CPU 전용이며, 3종 동반 `.so`는 `S05/build-pkg-gpu` 산출물이고 `S06` 단일 슬랩 변경분은 `nvrtc_fast`/`mosaic_gpu` 무변경 및 `s06/build-cuda` `2b90d938...`로 별도 검증됨. `packaging_verification.json` 스테이징 기준은 `15eed634...`로 `293f2c37...`까지 패키지 소스 변경 0.)
3. 누락/손상 동반 라이브러리 CPU 폴백 및 `MOSAIC_REQUIRE_CUDA=1` fail-closed 확인.
4. `S01` 기준선 `cp312` wheel로의 다운그레이드/롤백 실행 검증.

## R6–R10. 결론·재개 조건·보존 계약
- **판정:** **`HOLD`** (`outcome: "refuted_within_scope"`).
- **재개 조건:** (a) 영속 GPU 데몬/프로세스 풀 또는 드라이버 수준 초기화 단축으로 cold `I`를 `0.8 * C_lo` 이하로 낮추거나, (b) 교정 밖 탐색에서 `7.3×` warm 가속이 확인된 `dim >= 4096–16384` 단일 IVP 영역으로 사전 등록 계획을 새로 승인받은 뒤, `S06 -> S07 -> S09 -> S10`을 새 증거로 재실행한다. 자동 계획 증식은 금지한다.
- 기존 동결 `Q` 105개 체크섬, `SHARED` 28개 잠금 파일, 과거 4개 `EXECUTION_STATE.json`, 로컬 `M AGENTS.md`는 변경하지 않는다. `main` 병합·태그 발행·패키지 공개·유료 클라우드는 제외한다.
