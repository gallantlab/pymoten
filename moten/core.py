'''
'''
#
# Adapted from MATLAB code written by S. Nishimoto (see Nishimoto, et al., 2011; https://github.com/gallantlab/motion_energy_matlab).
# Anwar O. Nunez-Elizalde (Jan, 2016)
#
# Updates:
#  Anwar O. Nunez-Elizalde (Apr, 2020)
#
import itertools
import math

import numpy as np

from moten.backend import get_backend
from moten.backend._utils import _dtype_to_str
from moten.utils import (DotDict,
                         iterator_func,
                         log_compress,
                         sqrt_sum_squares,
                         pointwise_square,
                         )


# Threshold safety margin (in grid-index units) when converting continuous
# Gaussian support bounds to integer pixel slice indices.
_BBOX_INDEX_EPS = 1e-7
# Small float32-ULP margin above sqrt(2) because float32(|sin|)+float32(|cos|)
# can exceed float64(sqrt(2)) by ~1e-7 near pi/4.
_SQRT2_BOUND = math.sqrt(2.0) * (1.0 + 1e-6)

# Working-set caps (in elements) for Gabor filter banks:
# - low-memory mode keeps per-batch buffers <= ~2 MB float64
# - CPU batched mode keeps per-batch buffers L3-cache resident (<= ~8 MB float64)
# - GPU batched mode allows larger banks (<= ~128 MB float64 / ~64 MB float32)
_LOW_MEM_GABOR_ELEMENTS = 256 * 1024
_CPU_BATCH_GABOR_ELEMENTS = 1024 * 1024
_GPU_BATCH_GABOR_ELEMENTS = 16 * 1024 * 1024

# Default parameter values matching mk_3d_gabor.
_DEFAULT_FILTER_PARAMS = {
    'centerh': 0.5,
    'centerv': 0.5,
    'direction': 45.0,
    'spatial_freq': 16.0,
    'spatial_env': 0.3,
    'temporal_freq': 2.0,
    'temporal_env': 0.3,
    'spatial_phase_offset': 0.0,
}


##############################
# internal helpers
##############################

def _infer_device(array, backend):
    """Return the PyTorch device of ``array`` without importing torch."""
    if backend.name == 'numpy':
        return None
    if hasattr(array, 'device') and type(array).__module__.startswith('torch'):
        return array.device
    return None


def _resolve_compute_dtype(inputs, output_dtype, backend):
    """Choose working floating-point precision for backend computation.

    Follows scikit-learn's precision-preservation convention:
    - ``torch_mps`` always operates in ``float32``.
    - If every floating-point input and the requested output are ``float32``,
      stay in ``float32`` to avoid unnecessary upcasting and memory overhead.
    - Otherwise compute in ``float64`` so ``float64`` inputs (and integer
      inputs promoted to float) preserve full numerical accuracy and
      batch-size invariance.
    """
    if backend.name == 'torch_mps':
        return 'float32'

    out_dtype_str = _dtype_to_str(output_dtype)
    if out_dtype_str != 'float32':
        return 'float64'

    if not isinstance(inputs, tuple):
        inputs = (inputs,)

    for arr in inputs:
        arr_dtype = getattr(arr, 'dtype', None)
        if arr_dtype is None:
            return 'float64'
        try:
            arr_dtype_str = _dtype_to_str(arr_dtype)
        except NotImplementedError:
            return 'float64'
        if arr_dtype_str != 'float32':
            return 'float64'

    return 'float32'


def _prepare_stimulus_source(stimulus, vhsize, backend, compute_dtype=None,
                             move_to_backend=True, eager_cast=True):
    """Validate stimulus shape and prepare source storage without unnecessary copies.

    When ``move_to_backend=False`` (``frames_in_cpu=True``) or
    ``eager_cast=False`` (temporal streaming with ``stimulus_batch_size``),
    the full stimulus is neither reshaped nor cast upfront; cropping and
    casting happen per temporal chunk instead.
    """
    if stimulus.ndim == 3:
        nimages, vdim, hdim = stimulus.shape
        vhsize = (vdim, hdim)
    elif stimulus.ndim == 2:
        if not (isinstance(vhsize, tuple) and len(vhsize) == 2):
            raise ValueError(
                f"vhsize must be a (vdim, hdim) tuple for 2-D stimuli, got {vhsize!r}"
            )
        vdim, hdim = vhsize
        if vdim * hdim != stimulus.shape[1]:
            raise ValueError(
                f"vhsize={vhsize} implies {vdim * hdim} pixels, "
                f"but stimulus has {stimulus.shape[1]} columns"
            )
        nimages = stimulus.shape[0]
    else:
        raise ValueError(
            f"stimulus must be 2-D or 3-D, got {stimulus.ndim}-D array "
            f"with shape {stimulus.shape}"
        )

    if not move_to_backend:
        # Keep stimulus in CPU memory as a view/memmap; only copy/cast per chunk.
        if isinstance(stimulus, np.ndarray):
            stim_source = stimulus
        else:
            stim_source = np.asarray(backend.to_numpy(stimulus))
        return stim_source, (nimages, vdim, hdim), None

    if eager_cast:
        stim_source = backend.ascontiguousarray(stimulus, dtype=compute_dtype)
    else:
        stim_source = backend.asarray(stimulus)
    target_device = _infer_device(stim_source, backend)
    return stim_source, (nimages, vdim, hdim), target_device


def _extract_stimulus_box(stim_source, vhsize, bbox, chunk_start, chunk_end,
                          backend, compute_dtype, target_device, convert_chunk):
    """Extract a ``(chunk_len, n_box_pixels)`` view/copy cropped to ``bbox``."""
    vdim, hdim = vhsize
    v_min, v_max, h_min, h_max = bbox
    chunk_len = chunk_end - chunk_start
    n_box_pixels = (v_max - v_min) * (h_max - h_min)
    is_full_frame = (v_min == 0 and v_max == vdim and h_min == 0 and h_max == hdim)

    chunk = stim_source[chunk_start:chunk_end]
    if is_full_frame:
        box = chunk
    elif chunk.ndim == 3:
        box = chunk[:, v_min:v_max, h_min:h_max]
    else:
        box = chunk.reshape(chunk_len, vdim, hdim)[:, v_min:v_max, h_min:h_max]

    if convert_chunk:
        return backend.ascontiguousarray(
            box, dtype=compute_dtype, device=target_device
        ).reshape(chunk_len, n_box_pixels)
    if is_full_frame:
        return box.reshape(chunk_len, n_box_pixels)
    return backend.ascontiguousarray(box, device=target_device).reshape(
        chunk_len, n_box_pixels
    )


def _normalize_filter_params(vhsize, filter_params):
    """Resolve defaults, ``'auto'`` fields, and scalar types for one filter."""
    vdim, hdim = vhsize
    stimulus_fps = float(filter_params['stimulus_fps'])

    aspect_ratio = filter_params.get('aspect_ratio', 'auto')
    if aspect_ratio == 'auto':
        aspect_ratio = hdim / float(vdim)
    else:
        aspect_ratio = float(aspect_ratio)

    filter_temporal_width = filter_params.get('filter_temporal_width', 'auto')
    if filter_temporal_width == 'auto':
        filter_temporal_width = int(stimulus_fps * (2 / 3.))
    else:
        ftw_float = float(filter_temporal_width)
        if not math.isfinite(ftw_float) or not math.isclose(ftw_float, round(ftw_float)):
            raise ValueError(
                f"filter_temporal_width must be an integer, got {filter_temporal_width!r}"
            )
        filter_temporal_width = int(round(ftw_float))
    if filter_temporal_width < 0:
        raise ValueError(
            f"filter_temporal_width must be non-negative, got {filter_temporal_width}"
        )

    return {
        'centerh': float(filter_params.get('centerh', _DEFAULT_FILTER_PARAMS['centerh'])),
        'centerv': float(filter_params.get('centerv', _DEFAULT_FILTER_PARAMS['centerv'])),
        'direction': float(filter_params.get('direction', _DEFAULT_FILTER_PARAMS['direction'])),
        'spatial_freq': float(filter_params.get('spatial_freq', _DEFAULT_FILTER_PARAMS['spatial_freq'])),
        'spatial_env': float(filter_params.get('spatial_env', _DEFAULT_FILTER_PARAMS['spatial_env'])),
        'temporal_freq': float(filter_params.get('temporal_freq', _DEFAULT_FILTER_PARAMS['temporal_freq'])),
        'temporal_env': float(filter_params.get('temporal_env', _DEFAULT_FILTER_PARAMS['temporal_env'])),
        'spatial_phase_offset': float(
            filter_params.get('spatial_phase_offset', _DEFAULT_FILTER_PARAMS['spatial_phase_offset'])
        ),
        'aspect_ratio': aspect_ratio,
        'stimulus_fps': stimulus_fps,
        'filter_temporal_width': filter_temporal_width,
    }


def _compute_spatial_bounding_box(spatial_params_list, vhsize, aspect_ratio, masklimit):
    """Compute a conservative pixel bounding box covering all active filter pixels.

    Because ``|sin(p)| + |cos(p)| <= sqrt(2)`` (with a small float32 rounding
    margin) and each 1-D Gaussian factor is in ``(0, 1]``, any pixel with
    ``|sg_sin| + |sg_cos| > masklimit`` must lie within radius
    ``spatial_env * sqrt(2 * log(sqrt(2) / masklimit))`` along both axes.

    Returns
    -------
    bbox : tuple of ints (v_min, v_max, h_min, h_max)
        Half-open pixel slice bounds. Returns ``(0, 0, 0, 0)`` if no pixel can
        exceed ``masklimit``.
    """
    vdim, hdim = vhsize
    if not spatial_params_list or vdim == 0 or hdim == 0:
        return (0, 0, 0, 0)

    if math.isnan(masklimit) or masklimit >= _SQRT2_BOUND:
        return (0, 0, 0, 0)

    if (
        masklimit <= 0.0
        or vdim <= 1
        or hdim <= 1
        or not math.isfinite(aspect_ratio)
        or aspect_ratio <= 0.0
    ):
        return (0, vdim, 0, hdim)

    envelope_factor = math.sqrt(2.0 * math.log(_SQRT2_BOUND / masklimit))
    v_lo_coord = math.inf
    v_hi_coord = -math.inf
    h_lo_coord = math.inf
    h_hi_coord = -math.inf

    for params in spatial_params_list:
        spatial_env = params['spatial_env']
        centerv = params['centerv']
        centerh = params['centerh']
        if not (
            math.isfinite(spatial_env)
            and spatial_env > 0.0
            and math.isfinite(centerv)
            and math.isfinite(centerh)
        ):
            return (0, vdim, 0, hdim)
        radius = spatial_env * envelope_factor
        v_lo_coord = min(v_lo_coord, centerv - radius)
        v_hi_coord = max(v_hi_coord, centerv + radius)
        h_lo_coord = min(h_lo_coord, centerh - radius)
        h_hi_coord = max(h_hi_coord, centerh + radius)

    dv_step = 1.0 / float(vdim - 1)
    dh_step = aspect_ratio / float(hdim - 1)

    v_min = max(0, int(math.floor(v_lo_coord / dv_step - _BBOX_INDEX_EPS)))
    v_max = min(vdim, int(math.ceil(v_hi_coord / dv_step + _BBOX_INDEX_EPS)) + 1)
    h_min = max(0, int(math.floor(h_lo_coord / dh_step - _BBOX_INDEX_EPS)))
    h_max = min(hdim, int(math.ceil(h_hi_coord / dh_step + _BBOX_INDEX_EPS)) + 1)

    if v_min >= v_max or h_min >= h_max:
        return (0, 0, 0, 0)
    return (v_min, v_max, h_min, h_max)


def _make_separable_spatial_pair(dh_sub, dv_sub, spatial_params_list,
                                 backend, compute_dtype, device=None):
    """Synthesize 2-D spatial Gabor quadrature pairs via a single batched matmul.

    Computes ``exp``, ``sin``, and ``cos`` only along the 1-D vertical and
    horizontal axes (avoiding ``1 / (2 * spatial_env**2)`` overflow for tiny
    envelopes), then reconstructs ``[sin, cos]`` via the exact angle-addition
    identities as a batched ``(B, 2*v_box, 2) @ (B, 2, h_box)`` product.

    Returns
    -------
    sg_pair : array of shape (B, 2, v_box, h_box)
        ``sg_pair[:, 0]`` is the sine quadrature component and
        ``sg_pair[:, 1]`` is the cosine quadrature component.
    """
    n_filters = len(spatial_params_list)
    v_box = dv_sub.shape[0]
    h_box = dh_sub.shape[0]

    centerh = backend.asarray(
        [p['centerh'] for p in spatial_params_list], dtype=compute_dtype, device=device
    )
    centerv = backend.asarray(
        [p['centerv'] for p in spatial_params_list], dtype=compute_dtype, device=device
    )
    spatial_env = backend.asarray(
        [p['spatial_env'] for p in spatial_params_list], dtype=compute_dtype, device=device
    )
    spatial_phase_offset = backend.asarray(
        [p['spatial_phase_offset'] for p in spatial_params_list],
        dtype=compute_dtype, device=device,
    )

    fh_list = []
    fv_list = []
    has_zero_env = False
    for p in spatial_params_list:
        if p['spatial_env'] == 0.0:
            has_zero_env = True
        dir_rad = math.radians(p['direction'])
        sf_2pi = p['spatial_freq'] * 2.0 * math.pi
        fh_list.append(-sf_2pi * math.cos(dir_rad))
        fv_list.append(sf_2pi * math.sin(dir_rad))
    fh = backend.asarray(fh_list, dtype=compute_dtype, device=device)
    fv = backend.asarray(fv_list, dtype=compute_dtype, device=device)

    # Displacements along each 1-D axis: (B, h_box) and (B, v_box)
    dih = dh_sub.reshape(1, h_box) - centerh.reshape(n_filters, 1)
    div = dv_sub.reshape(1, v_box) - centerv.reshape(n_filters, 1)
    se = spatial_env.reshape(n_filters, 1)

    if not has_zero_env:
        # Divide before squaring to prevent overflow for subnormal/tiny envelopes
        # (e.g. spatial_env=1e-20 in float32).
        gauss_h = backend.exp(-0.5 * (dih / se) ** 2)
        gauss_v = backend.exp(-0.5 * (div / se) ** 2)
    else:
        is_zero = se == 0.0
        one = backend.asarray(1.0, dtype=compute_dtype, device=device)
        zero = backend.asarray(0.0, dtype=compute_dtype, device=device)
        se_safe = backend.where(is_zero, one, se)
        gauss_h = backend.where(
            is_zero,
            backend.where(dih == 0.0, one, zero),
            backend.exp(-0.5 * (dih / se_safe) ** 2),
        )
        gauss_v = backend.where(
            is_zero,
            backend.where(div == 0.0, one, zero),
            backend.exp(-0.5 * (div / se_safe) ** 2),
        )

    phase_h = dih * fh.reshape(n_filters, 1)
    phase_v = div * fv.reshape(n_filters, 1) + spatial_phase_offset.reshape(n_filters, 1)

    sin_h = gauss_h * backend.sin(phase_h)
    cos_h = gauss_h * backend.cos(phase_h)
    sin_v = gauss_v * backend.sin(phase_v)
    cos_v = gauss_v * backend.cos(phase_v)

    # Stack vertical factors as [[sin_v, cos_v], [cos_v, -sin_v]]: (B, 2*v_box, 2)
    v_top = backend.stack([sin_v, cos_v], axis=-1)
    v_bot = backend.stack([cos_v, -sin_v], axis=-1)
    v_mat = backend.concatenate([v_top, v_bot], axis=1)
    # Stack horizontal factors as [cos_h; sin_h]: (B, 2, h_box)
    h_mat = backend.stack([cos_h, sin_h], axis=1)
    # Single batched GEMM -> (B, 2*v_box, h_box) -> (B, 2, v_box, h_box)
    sg_pair = backend.matmul(v_mat, h_mat).reshape(n_filters, 2, v_box, h_box)

    if has_zero_env:
        # Match original 0.0 / 0.0 = NaN only at the exact center pixel where
        # spatial_env == 0, dih == 0, and div == 0 (never across full rows/cols).
        zero_center = (
            (se == 0.0)[:, None, :, None]
            & (div == 0.0)[:, None, :, None]
            & (dih == 0.0)[:, None, None, :]
        )
        nan_val = backend.asarray(float('nan'), dtype=compute_dtype, device=device)
        sg_pair = backend.where(zero_center, nan_val, sg_pair)

    return sg_pair


def _make_separable_spatial_gabors(dh_sub, dv_sub, spatial_params_list,
                                   backend, compute_dtype, device=None):
    """Synthesize 2-D spatial Gabor quadrature pairs using 1-D separability."""
    sg_pair = _make_separable_spatial_pair(
        dh_sub, dv_sub, spatial_params_list, backend, compute_dtype, device=device
    )
    return sg_pair[:, 0], sg_pair[:, 1]


def _make_temporal_gabors(dt, temporal_params_list, filter_temporal_width,
                          stimulus_fps, backend, compute_dtype, device=None):
    """Synthesize 1-D temporal Gabor quadrature pairs for a list of parameters.

    Returns
    -------
    tg_sin : array of shape (K, T)
    tg_cos : array of shape (K, T)
    """
    n_temp = len(temporal_params_list)
    if filter_temporal_width == 0 or n_temp == 0:
        empty = backend.zeros((n_temp, filter_temporal_width), dtype=compute_dtype, device=device)
        return empty, backend.zeros_like(empty)

    te = backend.asarray(
        [p['temporal_env'] for p in temporal_params_list],
        dtype=compute_dtype, device=device,
    ).reshape(n_temp, 1)

    ft_scale = (filter_temporal_width / float(stimulus_fps)) * 2.0 * math.pi
    ft = backend.asarray(
        [p['temporal_freq'] * ft_scale for p in temporal_params_list],
        dtype=compute_dtype, device=device,
    ).reshape(n_temp, 1)

    dt_centered = (dt - 0.5).reshape(1, filter_temporal_width)
    has_zero_env = any(p['temporal_env'] == 0.0 for p in temporal_params_list)
    if not has_zero_env:
        temporal_gaussian = backend.exp(-0.5 * (dt_centered / te) ** 2)
    else:
        is_zero = te == 0.0
        one = backend.asarray(1.0, dtype=compute_dtype, device=device)
        zero = backend.asarray(0.0, dtype=compute_dtype, device=device)
        nan_val = backend.asarray(float('nan'), dtype=compute_dtype, device=device)
        te_safe = backend.where(is_zero, one, te)
        temporal_gaussian = backend.where(
            is_zero,
            backend.where(dt_centered == 0.0, nan_val, zero),
            backend.exp(-0.5 * (dt_centered / te_safe) ** 2),
        )

    temporal_phase = dt_centered * ft
    tg_sin = temporal_gaussian * backend.sin(temporal_phase)
    tg_cos = temporal_gaussian * backend.cos(temporal_phase)
    return tg_sin, tg_cos


def _pad_temporal_chunk(signals, zero_top, zero_bot, backend):
    """Zero-pad a 2-D signal array along the time axis (axis=0)."""
    if zero_top <= 0 and zero_bot <= 0:
        return signals
    parts = []
    n_cols = signals.shape[1]
    if zero_top > 0:
        parts.append(backend.zeros_like(signals, shape=(zero_top, n_cols)))
    parts.append(signals)
    if zero_bot > 0:
        parts.append(backend.zeros_like(signals, shape=(zero_bot, n_cols)))
    return backend.concatenate(parts, axis=0)


def _make_index_selector(indices, backend, device, for_cpu_numpy):
    """Build a zero-copy slice or pre-allocated index array for column access."""
    if not indices:
        return slice(0, 0)
    first = indices[0]
    if (
        indices[-1] - first + 1 == len(indices)
        and all(idx == first + pos for pos, idx in enumerate(indices))
    ):
        return slice(first, first + len(indices))
    if for_cpu_numpy or backend.name == 'numpy':
        return np.asarray(indices, dtype=np.intp)
    return backend.asarray(indices, dtype='int64', device=device)


def _prepare_temporal_plan(targets, n_spatial, tg_sin_rev, tg_cos_rev, backend, device):
    """Precompute temporal correlation layout and index tensors for one batch."""
    n_temp, kernel_width = tg_sin_rev.shape
    if kernel_width == 0 or n_temp == 0 or not targets:
        return {'mode': 'zero', 'n_targets': len(targets)}

    n_pairs = len(targets)
    if n_temp * n_spatial <= 2 * n_pairs:
        flat_indices = [t_idx * n_spatial + u_local for u_local, t_idx, _ in targets]
        is_identity = (
            len(flat_indices) == n_temp * n_spatial
            and all(idx == pos for pos, idx in enumerate(flat_indices))
        )
        return {
            'mode': 'shared',
            'tg_pair_rev': backend.concatenate([tg_cos_rev, tg_sin_rev], axis=0),
            'n_temp': n_temp,
            'n_spatial': n_spatial,
            'flat_selector': (
                None if is_identity
                else _make_index_selector(flat_indices, backend, device, for_cpu_numpy=False)
            ),
        }

    u_indices = [t[0] for t in targets]
    t_indices = [t[1] for t in targets]
    t_sel = _make_index_selector(t_indices, backend, device, for_cpu_numpy=False)
    return {
        'mode': 'paired',
        'u_selector': _make_index_selector(u_indices, backend, device, for_cpu_numpy=False),
        't_cos': tg_cos_rev[t_sel],
        't_sin': tg_sin_rev[t_sel],
    }


def _apply_temporal_plan(padded_sc, temporal_plan, backend):
    """Apply a precomputed temporal correlation plan to interleaved spatial responses."""
    mode = temporal_plan['mode']
    if mode == 'zero':
        n_valid = padded_sc.shape[0]
        zeros = backend.zeros_like(padded_sc, shape=(n_valid, temporal_plan['n_targets']))
        return zeros, backend.zeros_like(zeros)

    if mode == 'shared':
        n_temp = temporal_plan['n_temp']
        n_spatial = temporal_plan['n_spatial']
        corr_all = backend.correlate1d_valid(padded_sc, temporal_plan['tg_pair_rev'])
        n_valid = corr_all.shape[0]
        corr_view = corr_all.reshape(n_valid, 2, n_temp, n_spatial, 2)
        ch_sin_all = (corr_view[:, 0, :, :, 0] + corr_view[:, 1, :, :, 1]).reshape(
            n_valid, n_temp * n_spatial
        )
        ch_cos_all = (corr_view[:, 0, :, :, 1] - corr_view[:, 1, :, :, 0]).reshape(
            n_valid, n_temp * n_spatial
        )
        flat_selector = temporal_plan['flat_selector']
        if flat_selector is None:
            return ch_sin_all, ch_cos_all
        return ch_sin_all[:, flat_selector], ch_cos_all[:, flat_selector]

    # Paired fallback for sparse/unique temporal kernels
    u_sel = temporal_plan['u_selector']
    pair_sin = padded_sc[:, 0::2][:, u_sel]
    pair_cos = padded_sc[:, 1::2][:, u_sel]
    pair_tcos = temporal_plan['t_cos']
    pair_tsin = temporal_plan['t_sin']
    channel_sin = (
        backend.correlate1d_paired_valid(pair_sin, pair_tcos)
        + backend.correlate1d_paired_valid(pair_cos, pair_tsin)
    )
    channel_cos = (
        backend.correlate1d_paired_valid(pair_cos, pair_tcos)
        - backend.correlate1d_paired_valid(pair_sin, pair_tsin)
    )
    return channel_sin, channel_cos


def _spatial_tile_and_sort_key(spatial_params):
    """Return ``(tile_bucket, sort_key)`` keeping same-scale local tiles intact."""
    se = abs(spatial_params['spatial_env'])
    ch = spatial_params['centerh']
    cv = spatial_params['centerv']
    direction = spatial_params['direction']
    sf = spatial_params['spatial_freq']
    dir_key = direction if math.isfinite(direction) else 0.0
    sf_key = sf if math.isfinite(sf) else 0.0

    if not (math.isfinite(se) and math.isfinite(ch) and math.isfinite(cv)):
        tile_bucket = (1, 0.0, 0, 0)
        sort_key = (1, 0.0, 0, 0, 0, 0, dir_key, sf_key)
        return tile_bucket, sort_key

    step = max(3.5 * se, 1e-3)
    ix = int(math.floor(ch / step))
    iy = int(math.floor(cv / step))
    env_key = round(se, 6)
    tile_bucket = (0, env_key, iy // 3, ix // 3)
    sort_key = (0, env_key, iy // 3, ix // 3, iy, ix, dir_key, sf_key)
    return tile_bucket, sort_key


def _group_filters(filters, vhsize):
    """Group filters by temporal metadata and partition into same-scale spatial tiles."""
    raw_groups = {}
    for out_idx, filter_dict in enumerate(filters):
        norm = _normalize_filter_params(vhsize, filter_dict)
        group_key = (
            norm['filter_temporal_width'],
            norm['stimulus_fps'],
            norm['aspect_ratio'],
        )
        group = raw_groups.get(group_key)
        if group is None:
            group = {
                'filter_temporal_width': norm['filter_temporal_width'],
                'stimulus_fps': norm['stimulus_fps'],
                'aspect_ratio': norm['aspect_ratio'],
                'spatial_map': {},
                'spatial_params': [],
                'temporal_map': {},
                'temporal_params': [],
                'spatial_targets': [],
            }
            raw_groups[group_key] = group

        spatial_key = (
            norm['centerh'],
            norm['centerv'],
            norm['direction'],
            norm['spatial_freq'],
            norm['spatial_env'],
            norm['aspect_ratio'],
            norm['spatial_phase_offset'],
        )
        s_idx = group['spatial_map'].get(spatial_key)
        if s_idx is None:
            s_idx = len(group['spatial_params'])
            group['spatial_map'][spatial_key] = s_idx
            group['spatial_params'].append({
                'centerh': norm['centerh'],
                'centerv': norm['centerv'],
                'direction': norm['direction'],
                'spatial_freq': norm['spatial_freq'],
                'spatial_env': norm['spatial_env'],
                'aspect_ratio': norm['aspect_ratio'],
                'spatial_phase_offset': norm['spatial_phase_offset'],
            })
            group['spatial_targets'].append([])

        temporal_key = (norm['temporal_freq'], norm['temporal_env'])
        t_idx = group['temporal_map'].get(temporal_key)
        if t_idx is None:
            t_idx = len(group['temporal_params'])
            group['temporal_map'][temporal_key] = t_idx
            group['temporal_params'].append({
                'temporal_freq': norm['temporal_freq'],
                'temporal_env': norm['temporal_env'],
            })

        group['spatial_targets'][s_idx].append((t_idx, out_idx))

    groups = []
    for group in raw_groups.values():
        keys = [_spatial_tile_and_sort_key(p) for p in group['spatial_params']]
        order = sorted(range(len(group['spatial_params'])), key=lambda idx: keys[idx][1])
        sorted_params = [group['spatial_params'][idx] for idx in order]
        sorted_targets = [group['spatial_targets'][idx] for idx in order]

        # Partition sorted filters into tiles sharing both spatial_env scale and
        # local 3x3 center bucket so batches never wrap rows or mix scales.
        spatial_tiles = []
        current_bucket = None
        for sorted_idx, orig_idx in enumerate(order):
            bucket = keys[orig_idx][0]
            if bucket != current_bucket:
                spatial_tiles.append([])
                current_bucket = bucket
            spatial_tiles[-1].append(sorted_idx)

        groups.append({
            'filter_temporal_width': group['filter_temporal_width'],
            'stimulus_fps': group['stimulus_fps'],
            'aspect_ratio': group['aspect_ratio'],
            'spatial_params': sorted_params,
            'temporal_params': group['temporal_params'],
            'spatial_targets': sorted_targets,
            'spatial_tiles': spatial_tiles,
        })
    return groups


def _iter_spatial_batches(groups, vhsize, masklimit, requested_batch_size,
                          max_gabor_elements, max_batch_cap=None):
    """Yield ``(group, tile_indices)`` sub-batches respecting tile and memory caps."""
    batches = []
    for group in groups:
        spatial_params = group['spatial_params']
        aspect_ratio = group['aspect_ratio']
        for tile in group['spatial_tiles']:
            tile_bbox = _compute_spatial_bounding_box(
                [spatial_params[i] for i in tile], vhsize, aspect_ratio, masklimit
            )
            v_min, v_max, h_min, h_max = tile_bbox
            tile_box_pixels = max((v_max - v_min) * (h_max - h_min), 1)
            mem_cap = max(1, max_gabor_elements // (2 * tile_box_pixels))
            if max_batch_cap is not None:
                mem_cap = min(mem_cap, max_batch_cap)
            effective_batch = (
                mem_cap if requested_batch_size is None else min(requested_batch_size, mem_cap)
            )
            for start in range(0, len(tile), effective_batch):
                batches.append((group, tile[start:start + effective_batch]))
    return batches


def _cast_output(array, dtype, backend):
    """Cast a backend array to ``dtype`` when needed."""
    target_str = _dtype_to_str(dtype)
    if target_str is None:
        return array
    try:
        current_str = _dtype_to_str(array.dtype)
    except (AttributeError, NotImplementedError):
        current_str = None
    if current_str == target_str:
        return array
    return backend.asarray(array, dtype=target_str, device=_infer_device(array, backend))


def _allocate_outputs(nimages, nfilters, dtype, return_raw, backend,
                      responses_in_cpu=False, device=None):
    """Allocate output buffer(s) on device or CPU NumPy memory."""
    if responses_in_cpu:
        out_dtype = _dtype_to_str(dtype)
        if return_raw:
            return (np.zeros((nimages, nfilters), dtype=out_dtype),
                    np.zeros((nimages, nfilters), dtype=out_dtype))
        return np.zeros((nimages, nfilters), dtype=out_dtype)

    if return_raw:
        return (backend.zeros((nimages, nfilters), dtype=dtype, device=device),
                backend.zeros((nimages, nfilters), dtype=dtype, device=device))
    return backend.zeros((nimages, nfilters), dtype=dtype, device=device)


def _build_masked_spatial_bank(dh, dv, spatial_params, vhsize, aspect_ratio,
                               masklimit, backend, compute_dtype, device=None):
    """Build flattened interleaved masked ``[sin_0, cos_0, ...]`` filter bank."""
    bbox = _compute_spatial_bounding_box(spatial_params, vhsize, aspect_ratio, masklimit)
    v_min, v_max, h_min, h_max = bbox
    if v_min >= v_max or h_min >= h_max:
        return bbox, None

    n_spatial = len(spatial_params)
    n_box_pixels = (v_max - v_min) * (h_max - h_min)
    sg_pair = _make_separable_spatial_pair(
        dh[h_min:h_max], dv[v_min:v_max], spatial_params,
        backend, compute_dtype, device=device,
    ).reshape(n_spatial, 2, n_box_pixels)

    # Match dotspatial_frames masking exactly inside the bounding box.
    # Use in-place masked zeroing on NumPy (no extra 2*B*npixels buffer) and
    # backend.where on Torch (autograd-safe). Both turn NaN * False into 0.0.
    gabor_mask = (backend.abs(sg_pair[:, 0]) + backend.abs(sg_pair[:, 1])) > masklimit
    if backend.name == 'numpy':
        inv_mask = ~gabor_mask
        sg_pair[:, 0][inv_mask] = 0.0
        sg_pair[:, 1][inv_mask] = 0.0
    else:
        zero = backend.asarray(0.0, dtype=compute_dtype, device=device)
        sg_pair = backend.where(gabor_mask[:, None, :], sg_pair, zero)

    # Zero-copy view: row 2*u is sg_sin[u], row 2*u + 1 is sg_cos[u].
    return bbox, sg_pair.reshape(2 * n_spatial, n_box_pixels)


def _apply_quadrature_and_nonlinearity(channel_sin, channel_cos,
                                       quadrature_combination,
                                       output_nonlinearity,
                                       per_filter_callbacks,
                                       backend):
    """Combine quadrature pairs and optionally apply output nonlinearity."""
    use_columnwise = (
        per_filter_callbacks
        and (
            quadrature_combination is not sqrt_sum_squares
            or (output_nonlinearity is not None and output_nonlinearity is not log_compress)
        )
    )
    if use_columnwise:
        cols = []
        for col_idx in range(channel_sin.shape[1]):
            col_resp = quadrature_combination(channel_sin[:, col_idx], channel_cos[:, col_idx])
            if output_nonlinearity is not None:
                col_resp = output_nonlinearity(col_resp)
            cols.append(col_resp)
        return backend.column_stack(cols)

    channel_response = quadrature_combination(channel_sin, channel_cos)
    if output_nonlinearity is not None:
        channel_response = output_nonlinearity(channel_response)
    return channel_response


def _project_stimulus_engine(stimulus,
                             filters,
                             quadrature_combination=sqrt_sum_squares,
                             output_nonlinearity=log_compress,
                             vhsize=(),
                             dtype='float32',
                             batch_size=None,
                             stimulus_batch_size=None,
                             masklimit=0.001,
                             frames_in_cpu=False,
                             responses_in_cpu=False,
                             return_raw=False,
                             per_filter_callbacks=False,
                             show_progress=False,
                             progress_desc='project_stimulus'):
    """Unified motion-energy projection engine for low-memory and batched APIs."""
    if batch_size is not None and batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if stimulus_batch_size is not None and stimulus_batch_size <= 0:
        raise ValueError(
            f"stimulus_batch_size must be positive or None, got {stimulus_batch_size}"
        )

    backend = get_backend()
    compute_dtype = _resolve_compute_dtype(stimulus, dtype, backend)
    effective_out_dtype = (
        'float32'
        if (backend.name == 'torch_mps' and not responses_in_cpu
            and _dtype_to_str(dtype) == 'float64')
        else dtype
    )

    eager_cast = (not frames_in_cpu) and (stimulus_batch_size is None)
    convert_chunk = frames_in_cpu or (not eager_cast)
    stim_source, (nimages, vdim, hdim), target_device = _prepare_stimulus_source(
        stimulus, vhsize, backend, compute_dtype=compute_dtype,
        move_to_backend=not frames_in_cpu, eager_cast=eager_cast,
    )
    vhsize = (vdim, hdim)
    nfilters = len(filters)

    outputs = _allocate_outputs(
        nimages, nfilters, effective_out_dtype, return_raw, backend,
        responses_in_cpu=responses_in_cpu, device=target_device,
    )
    if nimages == 0 or nfilters == 0:
        return outputs

    chunk_step = max(nimages, 1) if stimulus_batch_size is None else stimulus_batch_size
    groups = _group_filters(filters, vhsize)
    if batch_size is None:
        max_elements = _LOW_MEM_GABOR_ELEMENTS
        max_batch_cap = 8
    elif backend.name in ('numpy', 'torch'):
        max_elements = _CPU_BATCH_GABOR_ELEMENTS
        max_batch_cap = None
    else:
        max_elements = _GPU_BATCH_GABOR_ELEMENTS
        max_batch_cap = None

    spatial_batches = _iter_spatial_batches(
        groups, vhsize, masklimit, batch_size, max_elements, max_batch_cap=max_batch_cap
    )
    iterator = (
        iterator_func(spatial_batches, progress_desc, total=len(spatial_batches))
        if show_progress
        else spatial_batches
    )

    dv = backend.linspace(0, 1, vdim, endpoint=True, dtype=compute_dtype, device=target_device)
    dh_cache = {}
    group_temporal = {}
    for group in groups:
        aspect_ratio = group['aspect_ratio']
        if aspect_ratio not in dh_cache:
            dh_cache[aspect_ratio] = backend.linspace(
                0, aspect_ratio, hdim, endpoint=True, dtype=compute_dtype, device=target_device
            )
        filter_temporal_width = group['filter_temporal_width']
        dt = backend.linspace(
            0, 1, filter_temporal_width, endpoint=False,
            dtype=compute_dtype, device=target_device,
        )
        tg_sin, tg_cos = _make_temporal_gabors(
            dt, group['temporal_params'], filter_temporal_width,
            group['stimulus_fps'], backend, compute_dtype, device=target_device,
        )
        if filter_temporal_width == 0:
            group_temporal[id(group)] = (tg_sin, tg_cos, 0, 0, 0)
        else:
            tdxc = int(math.ceil(filter_temporal_width / 2.0))
            group_temporal[id(group)] = (
                backend.flip(tg_sin, axis=-1),
                backend.flip(tg_cos, axis=-1),
                filter_temporal_width - tdxc,  # pad_before
                tdxc - 1,                      # pad_after
                filter_temporal_width,
            )

    # Iterate over spatial sub-batches first so each Gabor bank and index plan
    # is constructed once and reused across all temporal stimulus chunks.
    for group, tile_indices in iterator:
        aspect_ratio = group['aspect_ratio']
        tg_sin_rev, tg_cos_rev, pad_before, pad_after, ftw = group_temporal[id(group)]
        batch_spatial = [group['spatial_params'][idx] for idx in tile_indices]

        targets = []
        for u_local, u_idx in enumerate(tile_indices):
            for t_idx, out_idx in group['spatial_targets'][u_idx]:
                targets.append((u_local, t_idx, out_idx))
        out_indices = [t[2] for t in targets]
        out_selector = _make_index_selector(
            out_indices, backend, target_device, for_cpu_numpy=responses_in_cpu
        )
        temporal_plan = _prepare_temporal_plan(
            targets, len(batch_spatial), tg_sin_rev, tg_cos_rev, backend, target_device
        )

        bbox, sg_both = _build_masked_spatial_bank(
            dh_cache[aspect_ratio], dv, batch_spatial, vhsize, aspect_ratio,
            masklimit, backend, compute_dtype, device=target_device,
        )
        sg_both_t = sg_both.T if sg_both is not None else None

        for t_start in range(0, nimages, chunk_step):
            t_end = min(t_start + chunk_step, nimages)
            n_valid = t_end - t_start

            if sg_both_t is None or ftw == 0:
                channel_sin = backend.zeros(
                    (n_valid, len(targets)), dtype=compute_dtype, device=target_device
                )
                channel_cos = backend.zeros_like(channel_sin)
            else:
                chunk_start = max(t_start - pad_before, 0)
                chunk_end = min(t_end + pad_after, nimages)
                zero_top = pad_before - (t_start - chunk_start)
                zero_bot = pad_after - (chunk_end - t_end)

                stim_box_2d = _extract_stimulus_box(
                    stim_source, vhsize, bbox, chunk_start, chunk_end,
                    backend, compute_dtype, target_device, convert_chunk,
                )
                # Single batched GEMM: (chunk_len, n_box_pixels) @ (n_box_pixels, 2*U_b)
                spatial_sc = stim_box_2d @ sg_both_t
                padded_sc = _pad_temporal_chunk(spatial_sc, zero_top, zero_bot, backend)
                channel_sin, channel_cos = _apply_temporal_plan(
                    padded_sc, temporal_plan, backend
                )

            if return_raw:
                sin_out = _cast_output(channel_sin, effective_out_dtype, backend)
                cos_out = _cast_output(channel_cos, effective_out_dtype, backend)
                if responses_in_cpu:
                    outputs[0][t_start:t_end, out_selector] = backend.to_numpy(sin_out)
                    outputs[1][t_start:t_end, out_selector] = backend.to_numpy(cos_out)
                else:
                    outputs[0][t_start:t_end, out_selector] = sin_out
                    outputs[1][t_start:t_end, out_selector] = cos_out
            else:
                channel_response = _apply_quadrature_and_nonlinearity(
                    channel_sin, channel_cos,
                    quadrature_combination, output_nonlinearity,
                    per_filter_callbacks, backend,
                )
                batch_out = _cast_output(channel_response, effective_out_dtype, backend)
                if responses_in_cpu:
                    outputs[t_start:t_end, out_selector] = backend.to_numpy(batch_out)
                else:
                    outputs[t_start:t_end, out_selector] = batch_out

    return outputs


##############################
# public projection API
##############################

def raw_project_stimulus(stimulus,
                         filters,
                         vhsize=(),
                         dtype='float32'):
    '''Obtain responses to the stimuli from all filter quadrature-pairs.

    Parameters
    ----------
    stimulus : np.ndarray, (nimages, vdim, hdim) or (nimages, npixels)
        The movie frames.
        If `stimulus` is two-dimensional with shape (nimages, npixels), then
        `vhsize=(vdim,hdim)` is required and `npixels == vdim*hdim`.

    Returns
    -------
    output_sin : np.ndarray, (nimages, nfilters)
    output_cos : np.ndarray, (nimages, nfilters)
    '''
    return _project_stimulus_engine(
        stimulus,
        filters,
        vhsize=vhsize,
        dtype=dtype,
        batch_size=None,
        return_raw=True,
        show_progress=True,
        progress_desc='project_stimulus',
    )


def project_stimulus(stimulus,
                     filters,
                     quadrature_combination=sqrt_sum_squares,
                     output_nonlinearity=log_compress,
                     vhsize=(),
                     dtype='float32'):
    '''Compute the motion energy filter responses to the stimuli.

    Parameters
    ----------
    stimulus : np.ndarray, (nimages, vdim, hdim) or (nimages, npixels)
        The movie frames.
        If `stimulus` is two-dimensional with shape (nimages, npixels), then
        `vhsize=(vdim,hdim)` is required and `npixels == vdim*hdim`.

    Returns
    -------
    filter_responses : np.ndarray, (nimages, nfilters)
    '''
    return _project_stimulus_engine(
        stimulus,
        filters,
        quadrature_combination=quadrature_combination,
        output_nonlinearity=output_nonlinearity,
        vhsize=vhsize,
        dtype=dtype,
        batch_size=None,
        return_raw=False,
        per_filter_callbacks=True,
        show_progress=True,
        progress_desc='project_stimulus',
    )


##############################
# core functionality
##############################

def mk_3d_gabor(vhsize,
                stimulus_fps,
                aspect_ratio='auto',
                filter_temporal_width='auto',
                centerh=0.5,
                centerv=0.5,
                direction=45.0,
                spatial_freq=16.0,
                spatial_env=0.3,
                temporal_freq=2.0,
                temporal_env=0.3,
                spatial_phase_offset=0.0,
                dtype=None,
                ):
    '''Make a motion energy filter.

    A motion energy filter is a 3D gabor with
    two spatial and one temporal dimension.
    Each dimension is defined by two sine waves which
    differ in phase by 90 degrees. The sine waves are
    then multiplied by a gaussian.

    Parameters
    ----------
    vhsize : tuple of ints,  (vdim, hdim)
        Size of the stimulus in pixels (vdim, hdim)
        `vdim` : vertical dimension
        `hdim` : horizontal dimension
    stimulus_fps : scalar, [Hz]
        Stimulus playback speed in frames per second.
    centerv : scalar
        Vertical filter position from top of frame (min=0, max=1.0).
    centerh : scalar
        Horizontal filter position from left of frame (min=0, max=aspect_ratio).
    direction : scalar, [degrees]
        Direction of filter motion. Degree position corresponds
        to standard unit-circle coordinates (i.e. 0=right, 180=left).
    spatial_freq : float, [cycles-per-image]
        Spatial frequency of the filter.
    temporal_freq : float, [Hz]
        Temporal frequency of the filter
    filter_temporal_width : int
        Temporal window of the motion energy filter (e.g. 10).
        Defaults to approximately 0.666[secs] (`floor(stimulus_fps*(2/3))`).
    aspect_ratio : optional, 'auto' or float-like,
        Defaults to stimulus aspect ratio: hdim/vdim
        Useful for preserving the spatial gabors circular even
        when images have non-square aspect ratios. For example,
        a 16:9 image would have `aspect_ratio`=16/9.

    spatial_env : float
        Spatial envelope (s.d. of the gaussian)
    temporal_env : float
        Temporal envelope (s.d. of gaussian)
    spatial_phase_offset : float, [degrees]
        Phase offset for the spatial sinusoid
    dtype : str or dtype, optional
        Floating-point precision of the generated filter arrays. Defaults to
        ``'float32'`` on ``torch_mps`` and ``'float64'`` on all other backends.

    Returns
    -------
    spatial_gabor_sin : 2D np.ndarray, (vdim, hdim)
    spatial_gabor_cos : 2D np.ndarray, (vdim, hdim)
        Spatial gabor quadrature pair. ``spatial_gabor_cos`` has
        a 90 degree phase offset relative to ``spatial_gabor_sin``

    temporal_gabor_sin : 1D np.ndarray, (`filter_temporal_width`,)
    temporal_gabor_cos : 1D np.ndarray, (`filter_temporal_width`,)
        Temporal gabor quadrature pair. ``temporal_gabor_cos`` has
        a 90 degree phase offset relative to ``temporal_gabor_sin``

    Notes
    -----
    Same method as Nishimoto, et al., 2011.
    '''
    backend = get_backend()
    if dtype is None:
        compute_dtype = 'float32' if backend.name == 'torch_mps' else 'float64'
    else:
        compute_dtype = 'float32' if backend.name == 'torch_mps' else _dtype_to_str(dtype)

    vdim, hdim = vhsize
    norm = _normalize_filter_params(vhsize, dict(
        stimulus_fps=stimulus_fps,
        aspect_ratio=aspect_ratio,
        filter_temporal_width=filter_temporal_width,
        centerh=centerh,
        centerv=centerv,
        direction=direction,
        spatial_freq=spatial_freq,
        spatial_env=spatial_env,
        temporal_freq=temporal_freq,
        temporal_env=temporal_env,
        spatial_phase_offset=spatial_phase_offset,
    ))

    dh = backend.linspace(0, norm['aspect_ratio'], hdim, endpoint=True, dtype=compute_dtype)
    dv = backend.linspace(0, 1, vdim, endpoint=True, dtype=compute_dtype)
    # AN: Actually, `dt` should include endpoint.
    # Currently, the center of the filter width is +(1./fps)/2.
    # However, this would break backwards compatibility.
    # TODO: Allow for `dt_endpoint` as an argument
    # and set default to False.
    dt = backend.linspace(
        0, 1, norm['filter_temporal_width'], endpoint=False, dtype=compute_dtype
    )

    sg_sin, sg_cos = _make_separable_spatial_gabors(dh, dv, [norm], backend, compute_dtype)
    tg_sin, tg_cos = _make_temporal_gabors(
        dt, [norm], norm['filter_temporal_width'], norm['stimulus_fps'],
        backend, compute_dtype,
    )
    return sg_sin[0], sg_cos[0], tg_sin[0], tg_cos[0]


def generate_3dgabor_array(vhsize=(576,1024),
                           stimulus_fps=24,
                           aspect_ratio='auto',
                           filter_temporal_width='auto',
                           centerh=0.5,
                           centerv=0.5,
                           direction=45.0,
                           spatial_freq=16.0,
                           spatial_env=0.3,
                           temporal_freq=2.0,
                           temporal_env=0.3,
                           phase_offset=0.0):
    '''
    '''
    vdim, hdim = vhsize
    if aspect_ratio == 'auto':
        aspect_ratio = hdim/float(vdim)

    if filter_temporal_width == 'auto':
        filter_temporal_width = int(stimulus_fps*(2/3.))

    gabor_components = mk_3d_gabor(vhsize,
                                   stimulus_fps=stimulus_fps,
                                   aspect_ratio=aspect_ratio,
                                   filter_temporal_width=filter_temporal_width,
                                   centerh=centerh,
                                   centerv=centerv,
                                   direction=direction,
                                   spatial_freq=spatial_freq,
                                   spatial_env=spatial_env,
                                   temporal_freq=temporal_freq,
                                   temporal_env=temporal_env,
                                   spatial_phase_offset=phase_offset,
                                   )

    gabor_video = mk_spatiotemporal_gabor(*gabor_components)
    return gabor_video


def dotspatial_frames(spatial_gabor_sin, spatial_gabor_cos,
                      stimulus,
                      masklimit=0.001):
    '''Dot the spatial gabor filters filter with the stimulus

    Parameters
    ----------
    spatial_gabor_sin : np.array, (vdim,hdim)
    spatial_gabor_cos : np.array, (vdim,hdim)
        Spatial gabor quadrature pair
    stimulus : 2D np.array (nimages, vdim*hdim)
        The movie frames with the spatial dimension collapsed.
    masklimit : float-like
        Threshold to find the non-zero filter region

    Returns
    -------
    channel_sin : np.ndarray, (nimages, )
    channel_cos : np.ndarray, (nimages, )
        The filter response to each stimulus
        The quadrature pair can be combined: (x^2 + y^2)^0.5
    '''
    backend = get_backend()
    compute_dtype = _resolve_compute_dtype(
        (stimulus, spatial_gabor_sin, spatial_gabor_cos),
        spatial_gabor_sin.dtype,
        backend,
    )
    stimulus = backend.asarray(stimulus, dtype=compute_dtype)
    target_device = _infer_device(stimulus, backend)
    gabors = backend.stack([
        backend.asarray(spatial_gabor_sin, dtype=compute_dtype, device=target_device).reshape(-1),
        backend.asarray(spatial_gabor_cos, dtype=compute_dtype, device=target_device).reshape(-1),
    ])

    nimages = stimulus.shape[0]
    if nimages == 0:
        empty = backend.zeros((0,), dtype=compute_dtype, device=target_device)
        return empty, backend.zeros_like(empty)

    # dot the gabors with the stimulus on active pixels only
    mask = backend.abs(gabors).sum(0) > masklimit
    masked_gabors = gabors[:, mask]
    if masked_gabors.shape[1] == 0:
        zeros = backend.zeros((nimages,), dtype=compute_dtype, device=target_device)
        return zeros, backend.zeros_like(zeros)

    gabor_prod = stimulus[:, mask] @ masked_gabors.T
    gabor_sin, gabor_cos = gabor_prod[:, 0], gabor_prod[:, 1]
    return gabor_sin, gabor_cos


def dotdelay_frames(spatial_gabor_sin, spatial_gabor_cos,
                    temporal_gabor_sin, temporal_gabor_cos,
                    stimulus,
                    masklimit=0.001):
    '''Convolve the motion energy filter with a stimulus

    Parameters
    ----------
    spatial_gabor_sin : np.array, (vdim,hdim)
    spatial_gabor_cos : np.array, (vdim,hdim)
        Spatial gabor quadrature pair

    temporal_gabor_sin : np.array, (temporal_filter_width,)
    temporal_gabor_cos : np.array, (temporal_filter_width,)
        Temporal gabor quadrature pair

    stimulus : 2D np.array (nimages, vdim*hdim)
        The movie frames with the spatial dimension collapsed.

    Returns
    -------
    channel_sin : np.ndarray, (nimages, )
    channel_cos : np.ndarray, (nimages, )
        The filter response to the stimulus at each time point
        The quadrature pair can be combined: (x^2 + y^2)^0.5
    '''
    backend = get_backend()
    gabor_sin, gabor_cos = dotspatial_frames(
        spatial_gabor_sin, spatial_gabor_cos, stimulus, masklimit=masklimit
    )
    nimages = gabor_sin.shape[0]
    if nimages == 0:
        return gabor_sin, gabor_cos

    target_device = _infer_device(gabor_sin, backend)
    tg_sin = backend.asarray(
        temporal_gabor_sin, dtype=gabor_sin.dtype, device=target_device
    ).reshape(1, -1)
    tg_cos = backend.asarray(
        temporal_gabor_cos, dtype=gabor_sin.dtype, device=target_device
    ).reshape(1, -1)
    filter_temporal_width = tg_sin.shape[1]
    if filter_temporal_width == 0:
        zeros = backend.zeros((nimages,), dtype=gabor_sin.dtype, device=target_device)
        return zeros, backend.zeros_like(zeros)

    tg_sin_rev = backend.flip(tg_sin, axis=-1)
    tg_cos_rev = backend.flip(tg_cos, axis=-1)

    tdxc = int(math.ceil(filter_temporal_width / 2.0))
    pad_before = filter_temporal_width - tdxc
    pad_after = tdxc - 1

    spatial_sc = backend.column_stack([gabor_sin, gabor_cos])
    padded_sc = _pad_temporal_chunk(spatial_sc, pad_before, pad_after, backend)
    temporal_plan = _prepare_temporal_plan(
        [(0, 0, 0)], 1, tg_sin_rev, tg_cos_rev, backend, target_device
    )
    channel_sin, channel_cos = _apply_temporal_plan(padded_sc, temporal_plan, backend)
    return channel_sin[:, 0], channel_cos[:, 0]


def mk_spatiotemporal_gabor(spatial_gabor_sin, spatial_gabor_cos,
                            temporal_gabor_sin, temporal_gabor_cos):
    '''Make 3D motion energy filter defined by the spatial and temporal gabors.

    Takes the output of :func:`mk_3d_gabor` and constructs the 3D filter.
    This is useful for visualization.

    Parameters
    ----------
    spatial_gabor_sin : np.array, (vdim,hdim)
    spatial_gabor_cos : np.array, (vdim,hdim)
        Spatial gabor quadrature pair
    temporal_gabor_sin : np.array, (filter_temporal_width,)
    temporal_gabor_cos : np.array, (filter_temporal_width,)
        Temporal gabor quadrature pair

    Returns
    -------
    motion_energy_filter : np.array, (vdim, hdim, filter_temporal_width)
        The motion energy filter
    '''
    a = -spatial_gabor_sin.ravel()[...,None] @ temporal_gabor_sin[...,None].T
    b =  spatial_gabor_cos.ravel()[...,None] @ temporal_gabor_cos[...,None].T
    x,y = spatial_gabor_sin.shape
    t = temporal_gabor_sin.shape[0]
    return (a+b).reshape(x,y,t)


def compute_spatial_gabor_responses(stimulus,
                                    aspect_ratio='auto',
                                    spatial_frequencies=[0,2,4,8,16,32],
                                    quadrature_combination=sqrt_sum_squares,
                                    output_nonlinearity=log_compress,
                                    dtype='float64',
                                    dozscore=True):
    """Compute the spatial gabor filters' response to each stimulus.

    Parameters
    ----------
    stimulus : 3D np.array (n, vdim, hdim)
        The stimulus frames.
    spatial_frequencies : array-like
        The spatial frequencies to compute. The spatial envelope is determined by this.
    quadrature_combination : function, optional
        Specifies how to combine the channel reponses quadratures.
        The function must take the sin and cos as arguments in order.
        Defaults to: (sin^2 + cos^2)^1/2
    output_nonlinearity : function, optional
        Passes the channels (after `quadrature_combination`) through a
        non-linearity. The function input is the (`n`,`nfilters`) array.
        Defaults to: ln(x + 1e-05)
    dozscore : bool, optional
        Whether to z-score the channel responses in time

    dtype : str or dtype
        Defaults to 'float64'

    Returns
    -------
    filter_responses : np.array, (n, nfilters)
    """
    backend = get_backend()
    compute_dtype = _resolve_compute_dtype(stimulus, dtype, backend)
    stim_source, (nimages, vdim, hdim), target_device = _prepare_stimulus_source(
        stimulus, (), backend, compute_dtype=compute_dtype,
        move_to_backend=True, eager_cast=True,
    )
    vhsize = (vdim, hdim)

    if aspect_ratio == 'auto':
        aspect_ratio = hdim / float(vdim)

    parameter_names, gabor_parameters = mk_moten_pyramid_params(
        1.,                     # fps
        filter_temporal_width=1.,
        aspect_ratio=aspect_ratio,
        temporal_frequencies=[0.],
        spatial_directions=[0.],
        spatial_frequencies=spatial_frequencies,
    )

    ngabors = gabor_parameters.shape[0]
    filters = [
        {name: gabor_parameters[idx, pdx] for pdx, name in enumerate(parameter_names)}
        for idx in range(ngabors)
    ]

    info = 'Computing responses for #%i filters across #%i images (aspect_ratio=%0.03f)'
    print(info % (len(gabor_parameters), nimages, aspect_ratio))

    effective_out_dtype = (
        'float32'
        if (backend.name == 'torch_mps' and _dtype_to_str(dtype) == 'float64')
        else dtype
    )
    channels = backend.zeros((nimages, ngabors), dtype=effective_out_dtype, device=target_device)
    if nimages > 0 and ngabors > 0:
        groups = _group_filters(filters, vhsize)
        spatial_batches = _iter_spatial_batches(
            groups, vhsize, 0.001, None, _LOW_MEM_GABOR_ELEMENTS, max_batch_cap=8
        )
        dh = backend.linspace(
            0, aspect_ratio, hdim, endpoint=True, dtype=compute_dtype, device=target_device
        )
        dv = backend.linspace(0, 1, vdim, endpoint=True, dtype=compute_dtype, device=target_device)

        for group, tile_indices in iterator_func(
            spatial_batches,
            '%s.compute_spatial_gabor_responses' % __name__,
            total=len(spatial_batches),
        ):
            batch_spatial = [group['spatial_params'][idx] for idx in tile_indices]
            out_indices = [
                out_idx
                for u_idx in tile_indices
                for _, out_idx in group['spatial_targets'][u_idx]
            ]
            out_selector = _make_index_selector(
                out_indices, backend, target_device, for_cpu_numpy=False
            )
            bbox, sg_both = _build_masked_spatial_bank(
                dh, dv, batch_spatial, vhsize, aspect_ratio,
                0.001, backend, compute_dtype, device=target_device,
            )
            if sg_both is None:
                channel_sin = backend.zeros(
                    (nimages, len(out_indices)), dtype=compute_dtype, device=target_device
                )
                channel_cos = backend.zeros_like(channel_sin)
            else:
                stim_box = _extract_stimulus_box(
                    stim_source, vhsize, bbox, 0, nimages,
                    backend, compute_dtype, target_device, convert_chunk=False,
                )
                spatial_sc = stim_box @ sg_both.T  # (nimages, 2 * U_b)
                channel_sin = spatial_sc[:, 0::2]
                channel_cos = spatial_sc[:, 1::2]
            channel = _apply_quadrature_and_nonlinearity(
                channel_sin, channel_cos, quadrature_combination, None, True, backend
            )
            channels[:, out_selector] = _cast_output(channel, effective_out_dtype, backend)

    if output_nonlinearity is not None:
        channels = output_nonlinearity(channels)
    if dozscore:
        from scipy.stats import zscore
        channels = backend.to_numpy(channels)
        channels = zscore(channels)
    return channels


def compute_filter_responses(stimulus,
                             stimulus_fps,
                             aspect_ratio='auto',
                             filter_temporal_width='auto',
                             quadrature_combination=sqrt_sum_squares,
                             output_nonlinearity=log_compress,
                             dozscore=True,
                             dtype='float64',
                             pyramid_parameters={}):
    """Compute the motion energy filters' response to the stimuli.

    Parameters
    ----------
    stimulus : 3D np.array (n, vdim, hdim)
        The movie frames.
    stimulus_fps : scalar
        The temporal frequency of the stimulus
    aspect_ratio : bool, or scalar
        Defaults to hdim/vdim. Otherwise, pass as scalar
    filter_temporal_width : int, None
        The number of frames in one filter.
        Defaults to approximately 0.666[secs] (floor(stimulus_fps*(2/3))).
    quadrature_combination : function, optional
        Specifies how to combine the channel reponses quadratures.
        The function must take the sin and cos as arguments in order.
        Defaults to: (sin^2 + cos^2)^1/2
    output_nonlinearity : function, optional
        Passes the channels (after `quadrature_combination`) through a
        non-linearity. The function input is the (`n`,`nfilters`) array.
        Defaults to: ln(x + 1e-05)
    dozscore : bool, optional
        Whether to z-score the channel responses in time

    dtype : str or dtype
        Defaults to 'float64'

    pyramid_parameters: dict
        See :func:`mk_moten_pyramid_params` for details on parameters
        specifiying a motion energy pyramid.

    Returns
    -------
    filter_responses : np.array, (n, nfilters)
    """
    backend = get_backend()
    nimages, vdim, hdim = stimulus.shape
    vhsize = (vdim, hdim)

    if aspect_ratio == 'auto':
        aspect_ratio = hdim/float(vdim)

    if filter_temporal_width == 'auto':
        filter_temporal_width = int(stimulus_fps*(2./3.))

    # pass parameters
    pkwargs = dict(aspect_ratio=aspect_ratio,
                   filter_temporal_width=filter_temporal_width)
    pkwargs.update(**pyramid_parameters)
    parameter_names, gabor_parameters = mk_moten_pyramid_params(stimulus_fps,
                                                                **pkwargs)

    ngabors = gabor_parameters.shape[0]
    filters = [{name : gabor_parameters[idx, pdx] for pdx, name \
                in enumerate(parameter_names)} \
               for idx in range(ngabors)]

    info = 'Computing responses for #%i filters across #%i images (aspect_ratio=%0.03f)'
    print(info%(len(gabor_parameters), nimages, aspect_ratio))

    channels = _project_stimulus_engine(
        stimulus,
        filters,
        quadrature_combination=quadrature_combination,
        output_nonlinearity=None,
        vhsize=vhsize,
        dtype=dtype,
        batch_size=None,
        return_raw=False,
        per_filter_callbacks=True,
        show_progress=True,
        progress_desc='%s.compute_filter_responses' % __name__,
    )
    if output_nonlinearity is not None:
        channels = output_nonlinearity(channels)
    if dozscore:
        from scipy.stats import zscore
        channels = backend.to_numpy(channels)
        channels = zscore(channels)
    return channels


##############################
# batched computation
##############################

def mk_3d_gabor_batched(vhsize, filters_batch, dtype=None):
    '''Build spatial and temporal gabor filter banks for a batch of filters.

    Vectorizes :func:`mk_3d_gabor` across multiple filters using separable
    1-D construction instead of a Python for-loop over full 2-D grids.

    Parameters
    ----------
    vhsize : tuple of ints, (vdim, hdim)
    filters_batch : list of dicts
        Each dict has the same keys accepted by :func:`mk_3d_gabor`.
    dtype : str or dtype, optional
        Floating-point precision of the generated filter arrays. Defaults to
        ``'float32'`` on ``torch_mps`` and ``'float64'`` on all other backends.

    Returns
    -------
    spatial_gabors_sin : array, (B, npixels)
    spatial_gabors_cos : array, (B, npixels)
    temporal_gabors_sin : array, (B, T)
    temporal_gabors_cos : array, (B, T)
    '''
    backend = get_backend()
    if dtype is None:
        compute_dtype = 'float32' if backend.name == 'torch_mps' else 'float64'
    else:
        compute_dtype = 'float32' if backend.name == 'torch_mps' else _dtype_to_str(dtype)

    vdim, hdim = vhsize
    npixels = vdim * hdim
    if len(filters_batch) == 0:
        empty_s = backend.zeros((0, npixels), dtype=compute_dtype)
        empty_t = backend.zeros((0, 0), dtype=compute_dtype)
        return empty_s, backend.zeros_like(empty_s), empty_t, backend.zeros_like(empty_t)

    norm_filters = [_normalize_filter_params(vhsize, f) for f in filters_batch]
    f0 = norm_filters[0]
    stimulus_fps = f0['stimulus_fps']
    filter_temporal_width = f0['filter_temporal_width']

    # Validate that shared temporal parameters are consistent across the batch
    for f in norm_filters[1:]:
        if f['filter_temporal_width'] != filter_temporal_width:
            raise ValueError(
                "All filters in a batch must share the same filter_temporal_width"
            )
        if f['stimulus_fps'] != stimulus_fps:
            raise ValueError(
                "All filters in a batch must share the same stimulus_fps"
            )

    dv = backend.linspace(0, 1, vdim, endpoint=True, dtype=compute_dtype)
    dt = backend.linspace(0, 1, filter_temporal_width, endpoint=False, dtype=compute_dtype)

    n_batch = len(norm_filters)
    ar_groups = {}
    for idx, f in enumerate(norm_filters):
        ar_groups.setdefault(f['aspect_ratio'], []).append(idx)

    if len(ar_groups) == 1:
        aspect_ratio = f0['aspect_ratio']
        dh = backend.linspace(0, aspect_ratio, hdim, endpoint=True, dtype=compute_dtype)
        sg_sin, sg_cos = _make_separable_spatial_gabors(dh, dv, norm_filters, backend, compute_dtype)
        sg_sin = sg_sin.reshape(n_batch, npixels)
        sg_cos = sg_cos.reshape(n_batch, npixels)
    else:
        sg_sin = backend.zeros((n_batch, npixels), dtype=compute_dtype)
        sg_cos = backend.zeros_like(sg_sin)
        for aspect_ratio, idxs in ar_groups.items():
            dh = backend.linspace(0, aspect_ratio, hdim, endpoint=True, dtype=compute_dtype)
            sub_filters = [norm_filters[i] for i in idxs]
            sub_sin, sub_cos = _make_separable_spatial_gabors(
                dh, dv, sub_filters, backend, compute_dtype
            )
            sel = _make_index_selector(idxs, backend, None, for_cpu_numpy=False)
            sg_sin[sel] = sub_sin.reshape(len(idxs), npixels)
            sg_cos[sel] = sub_cos.reshape(len(idxs), npixels)

    tg_sin, tg_cos = _make_temporal_gabors(
        dt, norm_filters, filter_temporal_width, stimulus_fps, backend, compute_dtype
    )

    return sg_sin, sg_cos, tg_sin, tg_cos


def raw_project_stimulus_batched(stimulus,
                                 filters,
                                 vhsize=(),
                                 dtype='float32',
                                 batch_size=128,
                                 stimulus_batch_size=None,
                                 masklimit=0.001,
                                 frames_in_cpu=False,
                                 responses_in_cpu=False):
    '''Obtain quadrature-pair responses using batched operations.

    Functionally equivalent to :func:`raw_project_stimulus` but groups unique
    spatial and temporal filters, crops each tile-bounded batch to its active
    bounding box, and executes batched matrix multiplications and 1-D
    cross-correlations.

    Parameters
    ----------
    stimulus : array, (nimages, vdim, hdim) or (nimages, npixels)
        The movie frames.
    filters : list of dicts
        Filter parameter dictionaries (as produced by a pyramid).
    vhsize : tuple of ints
        ``(vdim, hdim)`` required when stimulus is 2-D.
    dtype : str
        Output dtype.
    batch_size : int
        Maximum number of unique spatial filters to process simultaneously
        (further capped by spatial tile boundaries and cache/VRAM budgets).
    stimulus_batch_size : int or None
        Number of stimulus frames to process at a time. When ``None``
        (default), all frames are processed together.
    masklimit : float
        Threshold for zeroing near-zero gabor pixels. Matches the
        ``masklimit`` parameter of :func:`dotspatial_frames`.
    frames_in_cpu : bool, optional
        Keep full stimulus on CPU and transfer only each temporal chunk to the
        active backend device.
    responses_in_cpu : bool, optional
        Allocate output arrays in CPU NumPy memory and copy each chunk back.

    Returns
    -------
    output_sin : array, (nimages, nfilters)
    output_cos : array, (nimages, nfilters)
    '''
    return _project_stimulus_engine(
        stimulus,
        filters,
        vhsize=vhsize,
        dtype=dtype,
        batch_size=batch_size,
        stimulus_batch_size=stimulus_batch_size,
        masklimit=masklimit,
        frames_in_cpu=frames_in_cpu,
        responses_in_cpu=responses_in_cpu,
        return_raw=True,
        show_progress=False,
    )


def project_stimulus_batched(stimulus,
                             filters,
                             quadrature_combination=sqrt_sum_squares,
                             output_nonlinearity=log_compress,
                             vhsize=(),
                             dtype='float32',
                             batch_size=128,
                             stimulus_batch_size=None,
                             masklimit=0.001,
                             frames_in_cpu=False,
                             responses_in_cpu=False):
    '''Compute motion energy responses using batched operations.

    Functionally equivalent to :func:`project_stimulus` but constructs
    spatial and temporal gabor filter banks in batches and uses a single
    large matrix multiply per batch instead of per-filter dot products.
    This is significantly faster on GPU backends and can also be faster
    on CPU for large filter sets.

    Parameters
    ----------
    stimulus : array, (nimages, vdim, hdim) or (nimages, npixels)
        The movie frames.
    filters : list of dicts
        Filter parameter dictionaries (as produced by a pyramid).
    quadrature_combination : callable, optional
        Defaults to ``sqrt_sum_squares``.
    output_nonlinearity : callable, optional
        Defaults to ``log_compress``.
    vhsize : tuple of ints
        ``(vdim, hdim)`` required when stimulus is 2-D.
    dtype : str
        Output dtype.
    batch_size : int
        Maximum number of unique spatial filters to process simultaneously
        (further capped by spatial tile boundaries and cache/VRAM budgets).
    stimulus_batch_size : int or None
        Number of stimulus frames to process at a time. When ``None``
        (default), all frames are processed together. Otherwise, the
        stimulus is processed in frame batches with this size.
    masklimit : float
        Threshold for zeroing near-zero gabor pixels. Matches the
        ``masklimit`` parameter of :func:`dotspatial_frames`.
    frames_in_cpu : bool, optional
        When ``False`` (default), the entire stimulus is moved to the
        active backend device before processing. When ``True``, only the
        frames in each batch are copied to reduce VRAM use.
    responses_in_cpu : bool, optional
        When ``False`` (default), the full ``(nimages, nfilters)`` output
        array is allocated on the active backend device. When ``True``,
        the output array is a numpy array on CPU, and each batch's response
        is copied out of the GPU to reduce VRAM use.

    Returns
    -------
    filter_responses : array, (nimages, nfilters)
        When ``responses_in_cpu=True`` this is always a NumPy ndarray.
        Otherwise the array lives on the active backend device.
    '''
    return _project_stimulus_engine(
        stimulus,
        filters,
        quadrature_combination=quadrature_combination,
        output_nonlinearity=output_nonlinearity,
        vhsize=vhsize,
        dtype=dtype,
        batch_size=batch_size,
        stimulus_batch_size=stimulus_batch_size,
        masklimit=masklimit,
        frames_in_cpu=frames_in_cpu,
        responses_in_cpu=responses_in_cpu,
        return_raw=False,
        show_progress=False,
    )


def mk_moten_pyramid_params(stimulus_fps,
                            filter_temporal_width='auto',
                            aspect_ratio='auto',
                            temporal_frequencies=[0,2,4],
                            spatial_frequencies=[0,2,4,8,16,32],
                            spatial_directions=[0,45,90,135,180,225,270,315],
                            sf_gauss_ratio=0.6,
                            max_spatial_env=0.3,
                            gabor_spacing=3.5,
                            tf_gauss_ratio=10.,
                            max_temp_env=0.3,
                            spatial_phase_offset=0.0,
                            include_edges=False,
                            ):
    """Parametrize a motion energy pyramid that tiles the stimulus.

    Parameters
    ----------
    stimulus_fps : scalar, [Hz]
        Stimulus playback speed in frames per second.
    spatial_frequencies : array-like, [cycles-per-image]
        Spatial frequencies for the filters
    spatial_directions : array-like, [degrees]
        Direction of filter motion. Degree position corresponds
        to standard unit-circle coordinates (i.e. 0=right, 180=left).
    temporal_frequencies : array-like, [Hz]
        Temporal frequencies of the filters
    filter_temporal_width : int
        Temporal window of the motion energy filter (e.g. 10).
        Defaults to approximately 0.666[secs] (`floor(stimulus_fps*(2/3))`).
    aspect_ratio : optional, 'auto' or float-like,
        Defaults to stimulus aspect ratio: hdim/vdim
        Useful for preserving the spatial gabors circular even
        when images have non-square aspect ratios. For example,
        a 16:9 image would have `aspect_ratio`=16/9.

    sf_gauss_ratio : scalar
        The ratio of spatial frequency to gaussian s.d.
        This controls the number of cycles in a filter
    max_spatial_env : scalar
        Defines the maximum s.d. of the gaussian
    gabor_spacing : scalar
        Defines the spacing between spatial gabors
        (in s.d. units)
    tf_gauss_ratio : scalar
        The ratio of temporal frequency to gaussian s.d.
        This controls the number of temporal cycles
    max_temp_env : scalar
        Defines the maximum s.d. of the temporal gaussian
    include_edges : bool
        Determines whether to include filters at the edge
        of the image which might be partially outside the
        stimulus field-of-view

    Returns
    -------
    parameter_names : list of strings
        The name of the parameters
    gabor_parameters : 2D np.ndarray, (nfilters, 11)
        Parameters that define the motion energy filter
        Each of the `nfilters` has the following parameters:
            * centerv,centerh : y:vertical and x:horizontal position ('0,0' is top left)
            * direction       : direction of motion [degrees]
            * spatial_freq    : spatial frequency [cpi]
            * spatial_env     : spatial envelope (gaussian s.d.)
            * temporal_freq   : temporal frequency [Hz]
            * temporal_env    : temporal envelope (gaussian s.d.)
            * filter_temporal_width : temporal window of filter [frames]
            * aspect_ratio    : width/height
            * stimulus_fps    : stimulus playback speed in frames per second
            * spatial_phase_offset : filter phase offset in [degrees]

    Notes
    -----
    Same method as Nishimoto, et al., 2011.
    """
    assert isinstance(aspect_ratio, (int, float)) or (hasattr(aspect_ratio, 'ndim'))

    def compute_envelope(freq, ratio):
        return float('inf') if freq == 0 else (1.0/freq)*ratio

    # mk_moten_pyramid_params always uses numpy for parameter construction
    # since it produces metadata (filter parameters), not computed signals.
    spatial_frequencies = np.asarray(spatial_frequencies)
    spatial_directions = np.asarray(spatial_directions)
    temporal_frequencies = np.asarray(temporal_frequencies)
    include_edges = int(include_edges)

    # We have to deal with zero frequency spatial filters differently
    include_local_dc = True if 0 in spatial_frequencies else False
    spatial_frequencies = np.asarray([t for t in spatial_frequencies if t != 0])

    # add temporal envelope max
    params = list(itertools.product(spatial_frequencies, spatial_directions))

    gabor_parameters = []

    for spatial_freq, spatial_direction in params:
        spatial_env = min(compute_envelope(spatial_freq, sf_gauss_ratio), max_spatial_env)

        # compute the number of gaussians that will fit in the FOV
        vertical_space = np.floor(((1.0 - spatial_env*gabor_spacing)/(gabor_spacing*spatial_env))/2.0)
        horizontal_space = np.floor(((aspect_ratio - spatial_env*gabor_spacing)/(gabor_spacing*spatial_env))/2.0)

        # include the edges of screen?
        vertical_space = max(vertical_space, 0) + include_edges
        horizontal_space = max(horizontal_space, 0) + include_edges

        # get the spatial gabor locations
        ycenters = spatial_env*gabor_spacing*np.arange(-vertical_space, vertical_space+1) + 0.5
        xcenters = spatial_env*gabor_spacing*np.arange(-horizontal_space, horizontal_space+1) + aspect_ratio/2.

        for ii, (cx, cy) in enumerate(itertools.product(xcenters,ycenters)):
            for temp_freq in temporal_frequencies:
                temp_env = min(compute_envelope(temp_freq, tf_gauss_ratio), max_temp_env)

                if temp_freq == 0 and spatial_direction >= 180:
                    # 0Hz temporal filter doesn't have motion, so
                    # 0 and 180 degrees orientations are the same filters
                    continue

                gabor_parameters.append([cx,
                                         cy,
                                         spatial_direction,
                                         spatial_freq,
                                         spatial_env,
                                         temp_freq,
                                         temp_env,
                                         filter_temporal_width,
                                         aspect_ratio,
                                         stimulus_fps,
                                         spatial_phase_offset,
                                         ])

                if spatial_direction == 0 and include_local_dc:
                    # add local 0 spatial frequency non-directional temporal filter
                    gabor_parameters.append([cx,
                                             cy,
                                             spatial_direction,
                                             0., # zero spatial freq
                                             spatial_env,
                                             temp_freq,
                                             temp_env,
                                             filter_temporal_width,
                                             aspect_ratio,
                                             stimulus_fps,
                                             spatial_phase_offset,
                                             ])

    parameter_names = ('centerh',
                       'centerv',
                       'direction',
                       'spatial_freq',
                       'spatial_env',
                       'temporal_freq',
                       'temporal_env',
                       'filter_temporal_width',
                       'aspect_ratio',
                       'stimulus_fps',
                       'spatial_phase_offset',
                       )

    gabor_parameters = np.asarray(gabor_parameters)
    return parameter_names, gabor_parameters
