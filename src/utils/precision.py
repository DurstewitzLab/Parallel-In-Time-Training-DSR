"""Numerical precision setup shared by all entry points."""

import jax


def configure_precision(use_float64: bool = False) -> None:
    """Set the float type and force full-precision matrix multiplications.

    Matmul precision is always "highest": with reduced-precision matmuls
    (e.g. TF32 on NVIDIA GPUs, JAX's "default"), the Newton iterations of DEER
    can fail to converge. Call before creating any JAX arrays.
    """
    jax.config.update("jax_enable_x64", bool(use_float64))
    jax.config.update("jax_default_matmul_precision", "highest")
