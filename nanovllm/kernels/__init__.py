"""Compatibility package for the flat kernel source layout."""

from .triton_basics import triton_max, triton_sum, triton_vector_add

__all__ = ["triton_max", "triton_sum", "triton_vector_add"]
