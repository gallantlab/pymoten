"""The "numpy" CPU backend, based on NumPy.

To use this backend, call ``moten.backend.set_backend("numpy")``.
"""
import numpy as np

try:
    import scipy.linalg as scipy_linalg
    _has_scipy = True
except ImportError:
    _has_scipy = False

###############################################################################

name = "numpy"

# Constants
pi = np.pi
inf = np.inf
nan = np.nan
float32 = np.float32
float64 = np.float64

# Math functions
sin = np.sin
cos = np.cos
exp = np.exp
sqrt = np.sqrt
hypot = np.hypot
log = np.log
abs = np.abs
real = np.real
arctan2 = np.arctan2
mod = np.mod

# Array creation
array = np.array


def zeros(shape, dtype=float, device=None):
    """Return a new array filled with zeros (``device`` ignored on CPU)."""
    return np.zeros(shape, dtype=dtype)


def zeros_like(array, dtype=None, shape=None):
    """Return an array of zeros with the same shape and type as input."""
    return np.zeros_like(array, dtype=dtype, shape=shape)


def asarray(x, dtype=None, device=None):
    """Convert input to a NumPy ndarray (``device`` ignored on CPU)."""
    return np.asarray(x, dtype=dtype)


def arange(*args, dtype=None, device=None, **kwargs):
    """Return evenly spaced values within a given interval."""
    return np.arange(*args, dtype=dtype, **kwargs)


def linspace(start, stop, num, endpoint=True, dtype=None, device=None):
    """Return evenly spaced numbers over a specified interval."""
    return np.linspace(
        start, stop, num, endpoint=endpoint,
        dtype=float if dtype is None else dtype,
    )


meshgrid = np.meshgrid

# Array operations
prod = np.prod
unique = np.unique
ceil = np.ceil
floor = np.floor
allclose = np.allclose
concatenate = np.concatenate
stack = np.stack
matmul = np.matmul
diag = np.diag
where = np.where


def column_stack(arrays):
    """Stack 1-D arrays as columns into a 2-D array."""
    return np.column_stack(arrays)


def to_numpy(array):
    """Convert array to numpy. Identity for numpy backend."""
    return np.asarray(array)


def eigh(matrix):
    """Symmetric eigenvalue decomposition."""
    if _has_scipy:
        return scipy_linalg.eigh(matrix)
    return np.linalg.eigh(matrix)


def ascontiguousarray(x, dtype=None, device=None):
    """Return a contiguous array in memory (``device`` ignored on CPU)."""
    return np.ascontiguousarray(x, dtype=dtype)


def flip(x, axis=-1):
    """Reverse the order of elements along the given axis."""
    return np.flip(x, axis=axis)


def synchronize(device=None):
    """Synchronize asynchronous device execution (no-op on CPU)."""
    pass


# Target ~4 MB (512K float64 elements) per sliding-window chunk to stay
# cache-resident without allocating large temporary im2col buffers.
_CORR_CHUNK_ELEMENTS = 512 * 1024


def correlate1d_valid(padded_signals, kernels):
    """Compute valid 1-D cross-correlation between signals and kernels.

    Parameters
    ----------
    padded_signals : ndarray of shape (n_padded, n_signals)
        Input time series with ``n_padded = n_valid + kernel_width - 1``.
    kernels : ndarray of shape (n_kernels, kernel_width)
        Temporal correlation kernels.

    Returns
    -------
    output : ndarray of shape (n_valid, n_kernels, n_signals)
        Cross-correlation values where
        ``output[t, k, s] = sum_j padded_signals[t + j, s] * kernels[k, j]``.
    """
    n_padded, n_signals = padded_signals.shape
    n_kernels, kernel_width = kernels.shape
    if kernel_width == 0:
        return np.zeros((n_padded, n_kernels, n_signals), dtype=padded_signals.dtype)

    n_valid = n_padded - kernel_width + 1
    if n_valid <= 0 or n_signals == 0 or n_kernels == 0:
        return np.zeros((max(n_valid, 0), n_kernels, n_signals),
                        dtype=padded_signals.dtype)

    if kernel_width == 1:
        kernels_0 = np.asarray(kernels[:, 0], dtype=padded_signals.dtype)
        return padded_signals[:, None, :] * kernels_0[None, :, None]

    kernels_t = np.ascontiguousarray(kernels.T, dtype=padded_signals.dtype)
    output = np.empty((n_valid, n_kernels, n_signals), dtype=padded_signals.dtype)
    chunk_frames = max(1, _CORR_CHUNK_ELEMENTS // max(n_signals * kernel_width, 1))

    for start in range(0, n_valid, chunk_frames):
        end = min(start + chunk_frames, n_valid)
        chunk_len = end - start
        sub = padded_signals[start:end + kernel_width - 1]
        # sliding_window_view over axis=0 gives shape (chunk_len, n_signals, kernel_width)
        windows = np.lib.stride_tricks.sliding_window_view(sub, kernel_width, axis=0)
        windows_2d = np.ascontiguousarray(windows).reshape(chunk_len * n_signals, kernel_width)
        corr = (windows_2d @ kernels_t).reshape(chunk_len, n_signals, n_kernels)
        output[start:end] = corr.swapaxes(1, 2)

    return output


def correlate1d_paired_valid(padded_signals, kernels):
    """Compute elementwise valid 1-D cross-correlation for paired signals/kernels.

    Parameters
    ----------
    padded_signals : ndarray of shape (n_padded, n_pairs)
        Input time series with ``n_padded = n_valid + kernel_width - 1``.
    kernels : ndarray of shape (n_pairs, kernel_width)
        One temporal kernel per signal column.

    Returns
    -------
    output : ndarray of shape (n_valid, n_pairs)
        Cross-correlation values where
        ``output[t, m] = sum_j padded_signals[t + j, m] * kernels[m, j]``.
    """
    n_padded, n_pairs = padded_signals.shape
    _, kernel_width = kernels.shape
    if kernel_width == 0:
        return np.zeros((n_padded, n_pairs), dtype=padded_signals.dtype)

    n_valid = n_padded - kernel_width + 1
    if n_valid <= 0 or n_pairs == 0:
        return np.zeros((max(n_valid, 0), n_pairs), dtype=padded_signals.dtype)

    if kernel_width == 1:
        kernels_0 = np.asarray(kernels[:, 0], dtype=padded_signals.dtype)
        return padded_signals * kernels_0[None, :]

    kernels = np.asarray(kernels, dtype=padded_signals.dtype)
    output = np.empty((n_valid, n_pairs), dtype=padded_signals.dtype)
    chunk_frames = max(1, _CORR_CHUNK_ELEMENTS // max(n_pairs * kernel_width, 1))

    for start in range(0, n_valid, chunk_frames):
        end = min(start + chunk_frames, n_valid)
        sub = padded_signals[start:end + kernel_width - 1]
        windows = np.lib.stride_tricks.sliding_window_view(sub, kernel_width, axis=0)
        output[start:end] = np.einsum('lmt,mt->lm', windows, kernels)

    return output
