# MOSAIC-ODE v1.0 제안 인터페이스 명세 (`INTERFACES.md`)

이 문서는 `M10-N01`–`M10-N12`에서 구현할 C ABI v2, C++20 Polyalgorithmic 세션, LibTorch C++20/CUDA 코어 브리지, 그리고 7대 커스텀 CUDA 커널의 목표 계약이다. N01의 ABI와 N02의 CPU 구현은 각 헤더와 완료 기록이 기준이다. N03 이후 인터페이스는 설계안이며 실제 지원은 노드별 검증 후에 확정한다.

## 1. 안정 C ABI v2 (`include/mosaic_ode/c_api.h`)

기존 `include/weaveode/c_api.h` (`WEAVEODE_ABI_VERSION = 1`)를 100% 보존하면서 v2 확장 인터페이스를 제공한다.

```c
#define MOSAIC_ODE_ABI_VERSION 2u

typedef enum mosaic_derivative_policy {
    MOSAIC_DERIV_FORBIDDEN = 0,       /* RHS-only; J/JVP/FD strictly blocked */
    MOSAIC_DERIV_PROVIDED_ONLY = 1,   /* Explicit J/JVP + autonomous or df/dt */
    MOSAIC_DERIV_ALLOW_FD = 2         /* Allow finite-difference (all RHS charged) */
} mosaic_derivative_policy;

typedef enum mosaic_route_id {
    MOSAIC_ROUTE_DOPRI5_RHS = 0,
    MOSAIC_ROUTE_TSIT5_RHS = 1,
    MOSAIC_ROUTE_LAWSON_DOPRI5 = 2,
    MOSAIC_ROUTE_EXPM_MAGNUS = 3,
    MOSAIC_ROUTE_RODAS5P_DENSE = 4,
    MOSAIC_ROUTE_RODAS5P_BANDED = 5,
    MOSAIC_ROUTE_RODAS5P_SPARSE_SYM = 6,
    MOSAIC_ROUTE_RODAS5P_SEPARABLE_FFT = 7,
    MOSAIC_ROUTE_RODAS5P_CAUSAL_MF = 8,
    MOSAIC_ROUTE_BDF_VARIABLE_ORDER = 9,
    MOSAIC_ROUTE_WINDOW_ALL_AT_ONCE = 10,
    MOSAIC_ROUTE_HOMOTOPY_ESCALATION = 11
} mosaic_route_id;

typedef struct mosaic_work_counters {
    uint64_t rhs_evals;
    uint64_t jvp_evals;
    uint64_t jacobian_evals;
    uint64_t time_deriv_evals;
    uint64_t fd_rhs_evals;
    uint64_t residual_evals;
    uint64_t linear_factorizations;
    uint64_t linear_solves;
    uint64_t krylov_iterations;
    uint64_t newton_iterations;
    uint64_t accepted_steps;
    uint64_t rejected_steps;
    uint64_t shadow_probes_discarded;
    uint64_t topology_evals;
    uint64_t eess_candidate_evals;
    uint64_t homotopy_step_evals;
    uint64_t cuda_kernel_launches;
    uint64_t libtorch_op_launches;
    uint64_t cuda_h2d_bytes;
    uint64_t cuda_d2h_bytes;
    uint64_t nvrtc_compile_ns;
    uint64_t cuda_sync_ns;
    uint64_t online_update_accepted;
    uint64_t online_update_rolled_back;
    uint64_t fallbacks;
    uint64_t hot_loop_heap_allocs;
} mosaic_work_counters;
```

## 2. C++20 Polyalgorithmic 세션 및 비대칭 CPU–GPU Cowork 스케줄러

```cpp
namespace mosaic_ode {

// N01 · include/mosaic_ode/capabilities.hpp
class PolySolverSession {
public:
    static mosaic_capabilities_result_v2 query_capabilities(
        const mosaic_system_vtable_v2 &system,
        const mosaic_solver_options_v2 &options) noexcept;
};

// N04 · proposed. Drivers wrap N02 workspaces at accepted window boundaries.
class CoworkScheduler {
public:
    // Fixed-point WorkModel-Cowork crossover decision with interval-dominance abstention.
    CoworkDecision evaluate_crossover(
        std::size_t dim, uint64_t rhs_ir_cost, std::size_t candidates,
        std::size_t window_width, const TelemetryWindow &recent) const noexcept;

    // Non-blocking shadow probe launched on LibTorch/CUDA spec_stream.
    void launch_shadow_probe_async(const CommittedStateSnapshot &snap);
    std::optional<ShadowProbeVerdict> poll_shadow_probe() noexcept;
};

}  // namespace mosaic_ode
```

N01의 26개 카운터와 v1 심볼을 유지한다. 아래 정보를 내부 실행 기록으로 분리한다.

- N04는 경로별 요구 권한과 실제 드라이버 등록 여부를 모두 확인한다. 승인된 시점·상태·남은 예산·출력 인덱스만 전환 경계를 통과한다. 적분기 전용 FSAL·다단계 이력은 호환성이 확인될 때만 재사용한다.
- N03 이후 디바이스 할당 횟수, 캐시 적중, 그래프 생성 시간과 스트림별 소요 시간은 별도 프로파일에 남긴다. 전송 바이트·컴파일 시간·폐기·폴백은 기존 필드에 누적한다. 겹쳐 실행된 시간은 종료 시각과 시작 시각의 차이로 측정한 전체 시간에 다시 더하지 않는다.
- Python의 기존 `solve_cpu_backbone` 콜백 경로는 연구·호환용이다. 제품 경로는 네이티브 함수 또는 제한된 식 IR을 사용한다. Python 객체를 호출해야 하는 문제는 네이티브 무콜백 경로에서 거절하고 프로덕션 성능 표에 넣지 않는다.

## 3. LibTorch C++20/CUDA 코어 브리지 (`include/mosaic_ode/libtorch_runtime.hpp`)

```cpp
namespace mosaic_ode::cuda {

// N03 · borrowed view. Strides are measured in elements.
struct StridedCandidateView {
    double *state, *residual, *score;
    const uint8_t *active_mask;
    std::size_t count, dimension, candidate_stride, dimension_stride;
};

struct DeviceArena {
    at::cuda::CUDAStream commit_stream;
    at::cuda::CUDAStream spec_stream;
    at::cuda::CUDAStream learn_stream;

    // Pre-allocated persistent SoA tensors backed by c10::cuda::CUDACachingAllocator.
    torch::Tensor states_f64;      // [max_dim, max_candidates]
    torch::Tensor residuals_f64;   // [max_dim, max_candidates]
    torch::Tensor scores_f64;      // [max_candidates]
    torch::Tensor reduced_f64;     // [max_candidates, max_reduced_dim (<=4)]
    torch::Tensor branch_ids;      // [max_candidates], int64
    torch::Tensor component_ids;   // [max_candidates], int64
    torch::Tensor active_mask;     // [max_candidates], uint8

    // Zero-copy raw pointer view passed directly into custom .cu / NVRTC kernels.
    std::optional<StridedCandidateView> device_view(std::size_t count, std::size_t dim) noexcept;
};

// Cold-start current-IVP online learner implemented natively in LibTorch C++ (zero Python GIL).
struct LibTorchOnlineAdapter : torch::nn::Module {
    torch::nn::Linear encoder{nullptr};        // [feature_dim -> rank], FP32/TF32
    torch::nn::Linear decoder{nullptr};        // [rank -> state_dim], zero-init
    torch::nn::Linear chart_head{nullptr};     // local damping/frequency/gauge head
    torch::Tensor encoder_snapshot;
    torch::Tensor decoder_snapshot;

    torch::Tensor propose_bounded(const torch::Tensor &features,
                                  const torch::Tensor &scale,
                                  float max_rel_bound);
    bool transactional_update_async(const torch::Tensor &features,
                                    const torch::Tensor &accepted_delta,
                                    const torch::Tensor &scale,
                                    at::cuda::CUDAStream learn_stream);
};

}  // namespace mosaic_ode::cuda
```

기존 CUDA `CandidateBundleDevice`는 후보 우선 연속 배열이다. 새 뷰의 `(i,j)` 오프셋은 `i*candidate_stride + j*dimension_stride`이다. SoA에서는 각각 1과 실제 슬랩의 행 간격을 사용한다. 부분 활성 후보 수를 행 간격으로 사용하지 않는다. 0·용량 초과·오프셋 곱셈 넘침은 실행 전 거절한다. 기존 커널에 새 뷰를 직접 캐스팅하지 않는다.

슬랩 수명은 마지막 소비 스트림의 완료 이벤트까지 유지한다. N04의 `shadow_regime_probe_kernel`은 N03 슬랩의 별도 슬롯을 사용한다. 결과는 세션·바인딩·확정 상태의 세대가 모두 일치할 때만 다음 선택에 반영한다. 미완료 슬롯이 가득 차면 프로브를 생략한다.

## 4. 7대 Custom CUDA / NVRTC 커널 시그니처 (`cuda/`)

1. **`nvrtc_fused_rhs_residual_wrms_kernel`** (`M10-N03`): SHA-256 캐시된 PTX 디바이스 RHS/JVP를 권한 범위에서 인라인 호출해 `STEP` 잔차(N05에서 WINDOW로 조합)와 이동 WRMS Warp-Shuffle 감축을 `FP64`로 단일 패스 계산.
2. **`causal_rosenbrock_stage_sweep_kernel` & `window_block_schwarz_kernel`** (`M10-N05`): `RODAS5P` 8-스테이지 동시 인과 갱신($z^{(k+1)} = L^{-1}\{g + h\gamma N(z^{(k)})\}$) 및 $W \in \{2,4,8\}$ 블록-야코비/블록-삼각/오버랩-슈바르츠 전처리.
3. **`reduced_topology_h0_h1_kernel`** (`M10-N06`): 2–4D 축소 좌표 공유 메모리 거리 행렬, Warp 협력 Union-Find `H0` 및 병합 프로파일, 소규모 비트셋 `GF(2)` `H1` 지속 호몰로지.
4. **`eess_transport_stratified_select_kernel`** (`M10-N06`): 예측기 드리프트 수송, 거절 시 스냅샷 원자적 복원, 위상 성분별 최우량 대표점 보존.
5. **`batched_bordered_pseudo_arclength_kernel`** (`M10-N07`): 단순 접힘 증강계 $[H_x, H_\lambda; \tau^T, \tau_\lambda]$ 블록 공유 메모리 QR/보더드 Schur 해법.
6. **`shared_lin_multi_jvp_block_gmres_kernel` & `poly_quotient_horner_kernel`** (`M10-N08`): 위상 클러스터별 공유 선형화 다중-`JVP`, Warp-Shuffle Tall-Skinny 블록 MGS(LibTorch `at::matmul`/`at::linalg` 협업), 그리고 명제 C4/C5 다항식 몫 $p(B)r$ Horner 전처리.
7. **`mixed_precision_low_rank_online_kernel` + `fp64_certify_gate_kernel` + `conditional_cuda_graph_epoch`** (`M10-N09`, `M10-N10`): `FP32/TF32` 저랭크 제안/갱신, 강제 `FP64` 원 잔차·오차·제약 인증, 그리고 `at::cuda::CUDAGraph` + CUDA 13.5 조건부 Graph(`WHILE`/`SWITCH`) 에폭 실행.
