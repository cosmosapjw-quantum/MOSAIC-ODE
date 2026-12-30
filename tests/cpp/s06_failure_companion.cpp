// CPU-only failure fixture. No device calls and no successful trajectory method.
#include "mosaic_ode/companion_loader.hpp"
extern "C" mosaic_status mosaic_get_fast_cuda_api_v1(mosaic_fast_cuda_api_v1 *a) {
 a->library_abi_version=[](){return MOSAIC_FAST_CUDA_ABI_VERSION;};
 a->probe_create=[](auto...){return MOSAIC_UNSUPPORTED_CAPABILITY;};
 a->probe_destroy=[](auto...){};
 a->probe_has_free_slot=[](auto...){return 0;};
 a->probe_submit_jvp=[](auto...){return MOSAIC_UNSUPPORTED_CAPABILITY;};
 a->probe_poll=[](auto...){return MOSAIC_UNSUPPORTED_CAPABILITY;};
 a->probe_finish=[](auto...){return MOSAIC_UNSUPPORTED_CAPABILITY;};
 return MOSAIC_OK;
}
extern "C" mosaic_status mosaic_get_fast_cuda_traj_api_v1(mosaic_fast_cuda_traj_api_v1 *a) {
 a->library_abi_version=[](){return MOSAIC_FAST_CUDA_TRAJ_ABI_VERSION;};
 a->workspace_create=[](size_t,size_t,size_t,mosaic_work_counters *,void **p){ static int token; *p=&token; return MOSAIC_OK;};
 a->workspace_destroy=[](auto...){};
 a->workspace_arena_fingerprint=[](auto...){return uint64_t(0);};
 a->workspace_is_pointer_stable=[](auto...){return 1;};
 a->rodas5p_brusselator_trajectory_host=[](auto...){return MOSAIC_UNSUPPORTED_CAPABILITY;};
 a->erk2d_trajectory_host=[](void*, const mosaic_traj_erk2d_config*,const double*, const double*, double*, mosaic_traj_stats* st, mosaic_work_counters* wc){
   st->accepted_steps=3; wc->accepted_steps=3; wc->rhs_evals=19;
   st->status=MOSAIC_NUMERICAL_FAILURE; st->launch_count=1; st->fallback_triggered=1;
   return MOSAIC_NUMERICAL_FAILURE;};
 return MOSAIC_OK;
}
