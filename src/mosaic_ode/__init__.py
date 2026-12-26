"""Canonical Python facade for the MOSAIC-ODE integrated pre-product."""
from __future__ import annotations

from weaveode import OnlineLowRankAdapter, SolveTrace, WeaveBDF1Solver
from weaveode import _native as _native_core
from weaveode.vector_pipeline import VectorCandidatePipeline, VectorPipelineResult, VectorPipelineTrace

from .api import MosaicDenseOutput, OdeResult, solve_ivp

moving_wrms_guard = _native_core.moving_wrms_guard
query_capabilities_v2 = _native_core.query_capabilities_v2
estimate_cpu_work_ir = _native_core.estimate_cpu_work_ir
solve_cpu_backbone = _native_core.solve_cpu_backbone
companion_status = _native_core.companion_status
solve_ivp_mosaic = _native_core.solve_ivp_mosaic

__project_name__ = "MOSAIC-ODE"
__version__ = "0.2.0a0"
__all__ = [
    "MosaicDenseOutput",
    "OdeResult",
    "solve_ivp",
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