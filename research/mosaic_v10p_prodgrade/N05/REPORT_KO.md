# M10P-N05 완료 보고서 — 공개 `mosaic_ode.solve_ivp` 파사드 및 12종 표준 문제 배터리

- **계획 / 노드:** `MOSAIC-V10P-PRODGRADE-20261226` / `M10P-N05`
- **기준 커밋:** `709a1eb263f170944b98124e9d9b3ec18a97d84a`
- **판정:** `achieved` (독립 C9 감사 `46626bd2-1121-4a97-8e24-70a80b2b4854`: Fix Round 1 이후 **`APPROVED`**)
- **LLM 실행 정책:** 100% Gemini (`Model="inherit"`, 로컬 LLM/Bonsai 27B 0건)

## 1. 주요 구현 내용

1. **환경 변이 제거 및 CPU 전용 빌드 완성 (`src/mosaic_ode/__init__.py`, `setup.py`):**
   - `src/mosaic_ode/__init__.py`에서 `os.environ["MOSAIC_CUDA_FAST_LIB"]` 변이를 완전히 제거(`src/` 전체 `os.environ` 변경 0건, 네이티브 `<origin_dir>/../mosaic_ode/` 자동 탐색 활용).
   - `setup.py`에 `cpp/integrators/poly_session.cpp`, `cpp/cowork/rhs_ast.cpp`를 추가해 `libtorch`/CUDA 없는 격리 CPU 휠 빌드 및 로딩 통과(`ldd`: `libstdc++`/`libm`/`libgcc_s`/`libc`만 링크).
2. **GIL 해제 바인딩 및 공개 `solve_ivp` 파사드 (`cpp/python_module.cpp`, `src/mosaic_ode/api.py`):**
   - `mosaic_ode.solve_ivp`, `OdeResult`, `MosaicDenseOutput`(미완료/구간 외 `[t0, t_end]` 호출 시 명시적 `ValueError`) 제공. 기존 `solve_ivp_mosaic`, `companion_status` 하위 호환 유지.
   - `method in {'AUTO','DOPRI5','TSIT5','RODAS5P','BDF','LAWSON','JFNK'}`, `t_eval`, `dense_output`, `events`, `jac`/`jac_banded`/`jvp`, `derivative_policy`, `gpu='auto'|'off'|'on'`, `rhs_expr`, `module_flags`, `params`, `stencil`, `is_autonomous` 지원.
   - 순수 네이티브(`53`틱), `rhs_expr` CPU AST(`10`틱), `rhs_expr` NVRTC GPU(`164`틱)에서 GIL 해제 검증; Python 콜백 모드는 GIL 유지 및 `PyErr_Occurred()` 즉시 전파; `FUNCTION_ONLY` 0 도함수 엄격 차단.
   - 미측정 출처 필드(`max_backward_error`, `max_residual_wrms`, `false_acceptances`)는 허위 `0.0`/`0` 대신 `None` 반환(`case_id`·`JFNK`만 실측값 기록).
3. **C9 Fix Round 1 (`HIGH-1..3`, `MEDIUM-4..8`, `LOW` 4건 해소):**
   - `LAWSON` `subtract_generator` 명시 플래그(`fun=None` 시 `A*y` 오차감 수정), `py_solve_rhs_expr` 부분/실패 궤적 `rows = traj_out.size()/dim` OOB 방지, `t_eval[0]==t0`일 때 `full_rhs` 일관성 검증 강제(`full_verified`), `ev_seq` 수명 연장, `py_solve_lawson` 1D `t_eval` 검증, `case_id` 비균등 `t_eval`/비선형 `LAWSON`+`dense_output`/비지원 `module_flags` fail-closed `ValueError`, `_solve_jfnk_python` 내부 격자점 정확 근 검출(`vals[k+2]` 피크), `y0` 사전 복사 및 GIL 해제 `try/catch(...)` 보강.

## 2. 12종 표준 문제 배터리 (`CANONICAL_BATTERY.json`, `257981b4...`)

- `12/12 PASS` (출처 메타데이터 `git_commit`, `timestamp_utc`, `seed`, `binary_sha256` 포함):
  1. 선형 지수 감쇠 `err=1.97e-09` · 2. 벡터 강성 대각/비정규 16D `5.37e-10..2.37e-08` · 3. Prothero–Robinson(`lambda=-1000`) `6.50e-09` · 4. 조화/감쇠 회전 `LAWSON` `0.0 / 1.11e-16 / 1.31e-12` (`deriv=0`) · 5. 보존 해밀토니안 `rel_energy_drift=9.87e-10` · 6. 제조 비선형 + Riccati 폭발 터미널 이벤트 `t=0.9000000000380495, y=10.0` · 7. `Robertson` 질량 드리프트 `4.22e-15`, 음수 없음(`min=0.0`), `rel_l2=2.82e-12` · 8. `HIRES` `rel_l2=3.15e-12` · 9. `Van der Pol` `mu=100,1000` `AUTO` 전환 `switches=5/5` (`2.88e-08 / 1.37e-08`) · 10. `Oregonator` `rel_l2=2.15e-10` · 11. `Chirped` (`FUNCTION_ONLY` 및 `ALLOW_FD` `AUTO` 모두 `switches=0, deriv=0, amp_drift=1.27e-08`) / 단순 접힘·피치포크(`deriv=0`) · 12. 1D/2D `rhs_expr` NVRTC GPU vs CPU AST 패리티(`bruss1d=1.07e-14, bruss2d=3.11e-15, gs2d=5.55e-17, ac2d=5.55e-16`) 및 네이티브 `bruss1d_512` 폐루프(`gpu=True, fa=0`).

## 3. 검증 요약

- `setup.py build_ext --inplace`: 경고 0건 · CPU 전용 격리 휠 빌드 통과
- `build-verify`: `10/10` (`0.07s`) · `build-cuda-verify`: `24/24` (`21.55s`, `online_adapter` 포함)
- 전체 `pytest`: **`107 passed in 109.83s`**
