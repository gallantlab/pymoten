"""The "torch" CPU backend, based on PyTorch.

To use this backend, call ``moten.backend.set_backend("torch")``.
"""
import math

import warnings

try:
    import torch
except ImportError as error:
    raise ImportError("PyTorch not installed.") from error

from ._utils import _dtype_to_str

###############################################################################

name = "torch"

# Constants
pi = math.pi
inf = float('inf')
nan = float('nan')
float32 = torch.float32
float64 = torch.float64

# Math functions
sin = torch.sin
cos = torch.cos
exp = torch.exp
sqrt = torch.sqrt
hypot = torch.hypot
log = torch.log
abs = torch.abs
real = torch.real
arctan2 = torch.atan2


def mod(x, y):
    """Modulo operation compatible with numpy semantics."""
    return torch.remainder(asarray(x), y)


# Array operations
matmul = torch.matmul
diag = torch.diag


def stack(arrays, axis=0):
    """Join a sequence of tensors along a new axis."""
    return torch.stack(arrays, dim=axis)


def where(condition, x, y):
    """Select elements from ``x`` or ``y`` depending on ``condition``."""
    return torch.where(condition, x, y)


def _resolve_torch_dtype(dtype, default=torch.float64):
    """Convert a string, numpy/python dtype, or torch dtype to a torch dtype."""
    if dtype is None:
        return default
    dtype_str = _dtype_to_str(dtype)
    return getattr(torch, dtype_str)


def _sanitize_negative_strides(x):
    """Copy NumPy-like inputs with negative strides so torch.as_tensor succeeds."""
    strides = getattr(x, 'strides', None)
    if isinstance(strides, tuple) and any(s < 0 for s in strides):
        import numpy as np
        return np.ascontiguousarray(x)
    return x


def zeros(shape, dtype='float64', device='cpu'):
    if isinstance(shape, int):
        shape = (shape, )
    if device is None:
        device = 'cpu'
    dtype = _resolve_torch_dtype(dtype, default=torch.float64)
    return torch.zeros(shape, dtype=dtype, device=device)


def zeros_like(array, dtype=None, shape=None):
    if not isinstance(array, torch.Tensor):
        array = asarray(array)
    dtype = _resolve_torch_dtype(dtype, default=None)
    if shape is not None:
        return torch.zeros(shape, dtype=dtype or array.dtype,
                           device=array.device)
    return torch.zeros_like(array, dtype=dtype)


def asarray(x, dtype=None, device='cpu'):
    x = _sanitize_negative_strides(x)
    if dtype is None:
        if isinstance(x, torch.Tensor):
            dtype = x.dtype
        elif hasattr(x, 'dtype') and hasattr(x.dtype, 'name'):
            dtype = x.dtype.name
    if dtype is not None:
        dtype = _resolve_torch_dtype(dtype)
    if device is None:
        device = x.device if isinstance(x, torch.Tensor) else 'cpu'
    try:
        return torch.as_tensor(x, dtype=dtype, device=device)
    except TypeError as exc:
        import numpy as np
        warnings.warn(
            f"torch.as_tensor failed ({exc}), falling back to numpy "
            f"conversion. Input type: {type(x).__name__}, dtype: {dtype}, "
            f"device: {device}",
            UserWarning,
        )
        if torch.is_tensor(x) and x.device.type != 'cpu':
            x = x.cpu()
        arr = np.asarray(x, dtype=_dtype_to_str(dtype))
        return torch.as_tensor(arr, dtype=dtype, device=device)


def ascontiguousarray(x, dtype=None, device=None):
    """Return a contiguous tensor on the backend device."""
    return asarray(x, dtype=dtype, device='cpu' if device is None else device).contiguous()


def array(x, dtype=None):
    return asarray(x, dtype=dtype)


def arange(*args, dtype=None, device='cpu', **kwargs):
    if device is None:
        device = 'cpu'
    dtype = _resolve_torch_dtype(dtype, default=None)
    return torch.arange(*args, dtype=dtype, device=device, **kwargs)


def linspace(start, stop, num, endpoint=True, dtype=torch.float64, device='cpu'):
    if device is None:
        device = 'cpu'
    dtype = _resolve_torch_dtype(dtype, default=torch.float64)
    if num == 0:
        return torch.empty((0,), dtype=dtype, device=device)
    if endpoint:
        return torch.linspace(start, stop, num, dtype=dtype, device=device)
    else:
        # torch.linspace always includes endpoint
        # Replicate numpy endpoint=False behavior
        step = (stop - start) / num
        return torch.linspace(start, stop - step, num, dtype=dtype, device=device)


def meshgrid(*tensors, indexing='xy'):
    return torch.meshgrid(*tensors, indexing=indexing)


def prod(x, axis=None):
    if isinstance(x, (tuple, list)):
        x = torch.tensor(x)
    if axis is None:
        return torch.prod(x)
    return torch.prod(x, dim=axis)


def unique(x, axis=None):
    if axis is not None:
        return torch.unique(x, dim=axis)
    return torch.unique(x)


def ceil(x):
    if isinstance(x, (int, float)):
        return math.ceil(x)
    return torch.ceil(x)


def floor(x):
    if isinstance(x, (int, float)):
        return math.floor(x)
    return torch.floor(x)


def allclose(a, b, rtol=1e-05, atol=1e-08):
    a = asarray(a) if not isinstance(a, torch.Tensor) else a
    b = asarray(b) if not isinstance(b, torch.Tensor) else b
    return torch.allclose(a, b, rtol=rtol, atol=atol)


def concatenate(arrays, axis=0):
    return torch.cat(arrays, dim=axis)


def column_stack(arrays):
    """Stack 1-D arrays as columns into a 2-D array."""
    return torch.column_stack(arrays)


def flip(x, axis=-1):
    """Reverse the order of elements along the given axis."""
    dims = (axis,) if isinstance(axis, int) else tuple(axis)
    return torch.flip(x, dims=dims)


def to_numpy(array):
    """Convert torch tensor to numpy array."""
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return array


def eigh(matrix):
    """Symmetric eigenvalue decomposition."""
    return torch.linalg.eigh(matrix)


def synchronize(device=None):
    """Synchronize asynchronous device execution (no-op on CPU)."""
    pass


_CORR_CHUNK_ELEMENTS = 512 * 1024


def correlate1d_valid(padded_signals, kernels):
    """Compute valid 1-D cross-correlation between signals and kernels.

    Uses only tensor methods on ``padded_signals.device`` so CUDA and MPS
    backends can inherit this function directly without CPU closure capture.

    Parameters
    ----------
    padded_signals : torch.Tensor of shape (n_padded, n_signals)
        Input time series with ``n_padded = n_valid + kernel_width - 1``.
    kernels : torch.Tensor of shape (n_kernels, kernel_width)
        Temporal correlation kernels on the same device as ``padded_signals``.

    Returns
    -------
    output : torch.Tensor of shape (n_valid, n_kernels, n_signals)
        Cross-correlation values where
        ``output[t, k, s] = sum_j padded_signals[t + j, s] * kernels[k, j]``.
    """
    n_padded, n_signals = padded_signals.shape
    n_kernels, kernel_width = kernels.shape
    if kernel_width == 0:
        return torch.zeros(
            (n_padded, n_kernels, n_signals),
            dtype=padded_signals.dtype,
            device=padded_signals.device,
        )

    n_valid = n_padded - kernel_width + 1
    if n_valid <= 0 or n_signals == 0 or n_kernels == 0:
        return torch.zeros(
            (max(n_valid, 0), n_kernels, n_signals),
            dtype=padded_signals.dtype,
            device=padded_signals.device,
        )

    kernels = kernels.to(dtype=padded_signals.dtype, device=padded_signals.device)
    if kernel_width == 1:
        return padded_signals.unsqueeze(1) * kernels[:, 0].view(1, n_kernels, 1)

    kernels_t = kernels.T.contiguous()
    chunk_frames = max(1, _CORR_CHUNK_ELEMENTS // max(n_signals * kernel_width, 1))

    if n_valid <= chunk_frames:
        windows = padded_signals.unfold(0, kernel_width, 1)  # (n_valid, n_signals, T)
        return torch.matmul(windows, kernels_t).permute(0, 2, 1)

    output = torch.empty(
        (n_valid, n_kernels, n_signals),
        dtype=padded_signals.dtype,
        device=padded_signals.device,
    )
    for start in range(0, n_valid, chunk_frames):
        end = min(start + chunk_frames, n_valid)
        windows = padded_signals[start:end + kernel_width - 1].unfold(0, kernel_width, 1)
        output[start:end] = torch.matmul(windows, kernels_t).permute(0, 2, 1)

    return output


def correlate1d_paired_valid(padded_signals, kernels):
    """Compute elementwise valid 1-D cross-correlation for paired signals/kernels.

    Uses only tensor methods on ``padded_signals.device`` so CUDA and MPS
    backends can inherit this function directly without CPU closure capture.

    Parameters
    ----------
    padded_signals : torch.Tensor of shape (n_padded, n_pairs)
        Input time series with ``n_padded = n_valid + kernel_width - 1``.
    kernels : torch.Tensor of shape (n_pairs, kernel_width)
        One temporal kernel per signal column.

    Returns
    -------
    output : torch.Tensor of shape (n_valid, n_pairs)
        Cross-correlation values where
        ``output[t, m] = sum_j padded_signals[t + j, m] * kernels[m, j]``.
    """
    n_padded, n_pairs = padded_signals.shape
    _, kernel_width = kernels.shape
    if kernel_width == 0:
        return torch.zeros(
            (n_padded, n_pairs),
            dtype=padded_signals.dtype,
            device=padded_signals.device,
        )

    n_valid = n_padded - kernel_width + 1
    if n_valid <= 0 or n_pairs == 0:
        return torch.zeros(
            (max(n_valid, 0), n_pairs),
            dtype=padded_signals.dtype,
            device=padded_signals.device,
        )

    kernels = kernels.to(dtype=padded_signals.dtype, device=padded_signals.device)
    if kernel_width == 1:
        return padded_signals * kernels[:, 0].unsqueeze(0)
    chunk_frames = max(1, _CORR_CHUNK_ELEMENTS // max(n_pairs * kernel_width, 1))

    if n_valid <= chunk_frames:
        windows = padded_signals.unfold(0, kernel_width, 1)
        return (windows * kernels.unsqueeze(0)).sum(dim=-1)

    output = torch.empty(
        (n_valid, n_pairs),
        dtype=padded_signals.dtype,
        device=padded_signals.device,
    )
    kernels_3d = kernels.unsqueeze(0)
    for start in range(0, n_valid, chunk_frames):
        end = min(start + chunk_frames, n_valid)
        windows = padded_signals[start:end + kernel_width - 1].unfold(0, kernel_width, 1)
        output[start:end] = (windows * kernels_3d).sum(dim=-1)

    return output
