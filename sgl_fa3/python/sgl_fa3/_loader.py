"""Load dispatcher registrations without importing a CPython extension."""

from importlib.util import find_spec

import torch


def load_library():
    version = torch.__version__.split("+", 1)[0].split(".")
    if tuple(map(int, version[:2])) < (2, 11):
        raise ImportError("sgl-fa3 requires PyTorch >= 2.11")

    spec = find_spec("sgl_fa3._C")
    if spec is None or spec.origin is None:
        raise ImportError("Could not find the sgl-fa3 native library")
    torch.ops.load_library(spec.origin)
