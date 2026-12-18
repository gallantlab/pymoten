"""The "torch_mps" GPU backend, based on PyTorch with Apple MPS.

To use this backend, call ``moten.backend.set_backend("torch_mps")``.

Important Notes:
    This backend uses float32 precision due to MPS framework limitations.
    Results may be less precise than other backends.
"""
import warnings

import torch

from ._utils import _dtype_to_str
from .torch import *  # noqa
from .torch import _resolve_torch_dtype, _sanitize_negative_strides

if not torch.backends.mps.is_available():
    raise RuntimeError("PyTorch with MPS is not available.")

###############################################################################

name = "torch_mps"

_already_warned = [False]


def _check_dtype_torch_mps(dtype):
    """Warn that X will be cast from float64 to float32."""
    if _dtype_to_str(dtype) == "float64":
        if not _already_warned[0]:
            warnings.warn(
                "GPU backend torch_mps requires single precision floats "
                f"(float32), got input in {dtype}. Data will be automatically "
                "cast to float32.", UserWarning)
            _already_warned[0] = True
        return "float32"
    return dtype


def asarray(x, dtype=None, device=None):
    x = _sanitize_negative_strides(x)
    if dtype is None:
        if isinstance(x, torch.Tensor):
            dtype = x.dtype
        elif hasattr(x, 'dtype') and hasattr(x.dtype, 'name'):
            dtype = x.dtype.name
        else:
            # Infer dtype via a CPU tensor so Python bool/int inputs keep their
            # dtype (e.g. bool for torch.where) while float64 is downcast below.
            try:
                x = torch.as_tensor(x)
                dtype = x.dtype
            except TypeError:
                dtype = None
    if dtype is not None:
        dtype = _dtype_to_str(dtype)
        dtype = _check_dtype_torch_mps(dtype)
        dtype = _resolve_torch_dtype(dtype)
    if device is None:
        if isinstance(x, torch.Tensor) and x.device.type == "mps":
            device = x.device
        else:
            device = "mps"
    try:
        return torch.as_tensor(x, dtype=dtype, device=device)
    except TypeError as exc:
        warnings.warn(
            f"torch.as_tensor failed ({exc}), falling back to numpy "
            f"conversion. Input type: {type(x).__name__}, dtype: {dtype}, "
            f"device: {device}",
            UserWarning,
        )
        import numpy as np
        if torch.is_tensor(x) and x.device.type != 'cpu':
            x = x.cpu()
        arr = np.asarray(x, dtype=_dtype_to_str(dtype))
        if dtype is None:
            dtype = _resolve_torch_dtype(_check_dtype_torch_mps(arr.dtype.name))
        return torch.as_tensor(arr, dtype=dtype, device=device)


def ascontiguousarray(x, dtype=None, device=None):
    """Return a contiguous tensor on the MPS device."""
    return asarray(x, dtype=dtype, device=device).contiguous()


def array(x, dtype=None):
    return asarray(x, dtype=dtype)


def zeros(shape, dtype='float32', device=None):
    if isinstance(shape, int):
        shape = (shape, )
    if device is None:
        device = "mps"
    dtype = _check_dtype_torch_mps(dtype)
    dtype = _resolve_torch_dtype(dtype, default=torch.float32)
    return torch.zeros(shape, dtype=dtype, device=device)


def zeros_like(array, dtype=None, shape=None):
    if not isinstance(array, torch.Tensor):
        array = asarray(array)
    if dtype is not None:
        dtype = _check_dtype_torch_mps(dtype)
        dtype = _resolve_torch_dtype(dtype, default=None)
    if shape is not None:
        return torch.zeros(shape, dtype=dtype or array.dtype, device=array.device)
    return torch.zeros_like(array, dtype=dtype)


def linspace(start, stop, num, endpoint=True, dtype=torch.float32, device=None):
    if device is None:
        device = "mps"
    dtype = _check_dtype_torch_mps(dtype)
    dtype = _resolve_torch_dtype(dtype, default=torch.float32)
    if num == 0:
        return torch.empty((0,), dtype=dtype, device=device)
    if endpoint:
        return torch.linspace(start, stop, num, dtype=dtype, device=device)
    else:
        step = (stop - start) / num
        return torch.linspace(start, stop - step, num, dtype=dtype, device=device)


def arange(*args, dtype=torch.float32, device=None, **kwargs):
    if device is None:
        device = "mps"
    if dtype is not None:
        dtype = _check_dtype_torch_mps(dtype)
        dtype = _resolve_torch_dtype(dtype, default=torch.float32)
    return torch.arange(*args, dtype=dtype, device=device, **kwargs)


def meshgrid(*tensors, indexing='xy'):
    return torch.meshgrid(*tensors, indexing=indexing)


def prod(x, axis=None):
    if isinstance(x, (tuple, list)):
        x = asarray(x)
    if axis is None:
        return torch.prod(x)
    return torch.prod(x, dim=axis)


def unique(x, axis=None):
    if axis is not None:
        return torch.unique(x.cpu(), dim=axis).to(device=x.device)
    return torch.unique(x)


def mod(x, y):
    """Modulo operation compatible with numpy semantics."""
    return torch.remainder(asarray(x), y)


def allclose(a, b, rtol=1e-05, atol=1e-08):
    a = asarray(a) if not isinstance(a, torch.Tensor) else a
    b = asarray(b) if not isinstance(b, torch.Tensor) else b
    return torch.allclose(a, b, rtol=rtol, atol=atol)


def to_numpy(array):
    """Convert torch tensor to numpy array."""
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return array


def eigh(matrix):
    """Compute eigendecomposition on CPU and move results back to MPS."""
    input_device = matrix.device
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix.cpu())
    return eigenvalues.to(device=input_device), eigenvectors.to(device=input_device)


def synchronize(device=None):
    """Synchronize pending MPS commands."""
    torch.mps.synchronize()
