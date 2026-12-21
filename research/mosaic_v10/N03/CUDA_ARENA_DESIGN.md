# R1–R2, R6, R8 · tensor storage and ordering

One CUDA tensor per field, all contiguous. The launch view addresses states and residuals at j*pitch+i in elements, with pitch fixed at allocation and i the candidate. One block owns a candidate, so reduction reads are strided. This trades single-trajectory locality for candidate-parallel reuse. No claim of optimal coalescing. A lane writes only its own component, then warp reductions use registers and at most eight warp summaries. The active mask protects whole blocks including score writes.

The arena owns the tensors and three distinct pooled streams. Per slot the event order is producer → consumer → release. Never wait on a future epoch before releasing the current one. The arena and loaded module must outlive consumers. A failed allocation, unsupported callback, or JIT/load error leaves accepted host state untouched and selects the authorized CPU route. Partial device results are scratch.
