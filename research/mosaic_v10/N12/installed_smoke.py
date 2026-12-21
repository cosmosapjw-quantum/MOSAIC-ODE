"""Execute with python -I from the isolated installation."""
import ctypes
import math
from pathlib import Path
import sys
import numpy as np
import torch
import mosaic_ode

base = Path(mosaic_ode.__file__).resolve().parent
if not base.is_relative_to(sys.prefix):
    raise RuntimeError("facade was imported outside the isolation prefix")
result = mosaic_ode.solve_cpu_backbone(
    "dopri5", lambda t, y: -y, (0., 1.), np.array([1.]), rtol=1e-9, atol=1e-12
)
if not result["success"] or abs(result["y_end"][0] - math.exp(-1)) > 1e-8:
    raise RuntimeError("CPU solve failed")
lib = ctypes.CDLL(str(base / "libmosaic_gpu.so"))
if lib.mosaic_gpu_arena_probe() != 0:
    raise RuntimeError("LibTorch CUDA arena unavailable")
print("installed", mosaic_ode.__version__, "torch", torch.__version__,
      "cpu_exp_error", abs(result["y_end"][0]-math.exp(-1)), "arena_probe=0")
