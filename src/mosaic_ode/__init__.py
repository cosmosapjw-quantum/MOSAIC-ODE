"""Canonical Python facade for the MOSAIC-ODE integrated pre-product."""
from __future__ import annotations

import os
from pathlib import Path

from weaveode import OnlineLowRankAdapter, SolveTrace, WeaveBDF1Solver
from weaveode import _native as _native_core
from weaveode.vector_pipeline import VectorCandidatePipeline, VectorPipelineResult, VectorPipelineTrace

_bundled_fast_cuda = Path(__file__).resolve().parent / "libmosaic_cuda_fast.so"
if _bundled_fast_cuda.is_file() and not os.environ.get("MOSAIC_CUDA_FAST_LIB"):
    os.environ["MOSAIC_CUDA_FAST_LIB"] = str(_bundled_fast_cuda)

moving_wrms_guard = _native_core.moving_wrms_guard
query_capabilities_v2 = _native_core.query_capabilities_v2
estimate_cpu_work_ir = _native_core.estimate_cpu_work_ir
solve_cpu_backbone = _native_core.solve_cpu_backbone
companion_status = _native_core.companion_status
solve_ivp_mosaic = _native_core.solve_ivp_mosaic

__project_name__ = "MOSAIC-ODE"
__version__ = "0.2.0a0"
__all__ = [
    "OnlineLowRankAdapter",
    "SolveTrace",
    "WeaveBDF1Solver",
    "VectorCandidatePipeline",
    "VectorPipelineResult",
    "VectorPipelineTrace",
    "moving_wrms_guard",
    "query_capabilities_v2",
    "estimate_cpu_work_ir",
    "solve_cpu_backbone",
    "companion_status",
    "solve_ivp_mosaic",
]
