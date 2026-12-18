'''
'''
#
# Adapted from MATLAB code written by S. Nishimoto (see Nishimoto, et al., 2011).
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
_SQRT2 = math.sqrt(2.0)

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

def _resolve_compute_dtype(stimulus, output_dtype, backend):
    """Choose working floating-point precision for backend computation.

    Follows scikit-learn's precision-preservation convention:
    - ``torch_mps`` always operates in ``float32``.
    - If both input stimulus and requested output are ``float32``, stay in
      ``float32`` to avoid unnecessary upcasting and memory overhead.
    - Otherwise compute in ``float64`` so ``float64`` inputs (and integer
      inputs promoted to float) preserve full numerical accuracy and
      batch-size invariance.
    """
    if backend.name == 'torch_mps':
        return 'float32'

    out_dtype_str = _dtype_to_str(output_dtype)
    stim_dtype = getattr(stimulus, 'dtype', None)
    if stim_dtype is not None:
        try:
            stim_dtype_str = _dtype_to_str(stim_dtype)
        except NotImplementedError:
            stim_dtype_str = None
    else:
        stim_dtype_str = None

    if stim_dtype_str == 'float32' and out_dtype_str == 'float32':
        return 'float32'
    return 'float64'


def _prepare_stimulus(stimulus, vhsize, backend, compute_dtype=None,
                      move_to_backend=True):
    """Validate stimulus shape and return a contiguous 3-D view (T, V, H)."""
    if stimulus.ndim == 3:
        nimages, vdim, hdim = stimulus.shape
        vhsize = (vdim, hdim)
        stim_2d = stimulus.reshape(nimages, vdim * hdim)
    else:
        stim_2d = stimulus

    if move_to_backend:
        stim_2d = backend.asarray(stim_2d, dtype=compute_dtype)
    else:
        # Keep stimulus in CPU memory as a plain NumPy array so per-chunk
        # slices remain on CPU until explicitly transferred.
        stim_2d = np.asarray(backend.to_numpy(stim_2d))

    assert stim_2d.ndim == 2
    assert isinstance(vhsize, tuple) and len(vhsize) == 2
    assert vhsize[0] * vhsize[1] == stim_2d.shape[1]

    vdim, hdim = vhsize
    nimages = stim_2d.shape[0]
    if move_to_backend:
        stim_3d = backend.ascontiguousarray(stim_2d).reshape(nimages, vdim, hdim)
    else:
        stim_3d = np.ascontiguousarray(stim_2d).reshape(nimages, vdim, hdim)

    return stim_3d, vhsize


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
        assert math.isclose(ftw_float, int(ftw_float))
        filter_temporal_width = int(ftw_float)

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

    Because ``|sin(p)| + |cos(p)| <= sqrt(2)`` and each 1-D Gaussian factor is
    in ``(0, 1]``, any pixel with ``|sg_sin| + |sg_cos| > masklimit`` must lie
    within radius ``spatial_env * sqrt(2 * log(sqrt(2) / masklimit))`` along
    both vertical and horizontal axes.

    Returns
    -------
    bbox : tuple of ints (v_min, v_max, h_min, h_max)
        Half-open pixel slice bounds. Returns ``(0, 0, 0, 0)`` if no pixel can
        exceed ``masklimit``.
    """
    vdim, hdim = vhsize
    if not spatial_params_list or vdim == 0 or hdim == 0:
        return (0, 0, 0, 0)

    if masklimit <= 0.0 or vdim <= 1 or hdim <= 1 or aspect_ratio <= 0.0:
        return (0, vdim, 0, hdim)

    if masklimit >= _SQRT2:
        return (0, 0, 0, 0)

    envelope_factor = math.sqrt(2.0 * math.log(_SQRT2 / masklimit))
    v_lo_coord = math.inf
    v_hi_coord = -math.inf
    h_lo_coord = math.inf
    h_hi_coord = -math.inf

    for params in spatial_params_list:
        spatial_env = params['spatial_env']
        if not math.isfinite(spatial_env) or spatial_env <= 0.0:
            return (0, vdim, 0, hdim)
        radius = spatial_env * envelope_factor
        v_lo_coord = min(v_lo_coord, params['centerv'] - radius)
        v_hi_coord = max(v_hi_coord, params['centerv'] + radius)
        h_lo_coord = min(h_lo_coord, params['centerh'] - radius)
        h_hi_coord = max(h_hi_coord, params['centerh'] + radius)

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
                                 backend, compute_dtype):
    """Synthesize 2-D spatial Gabor quadrature pairs via a single batched matmul.

    Computes ``exp``, ``sin``, and ``cos`` only along the 1-D vertical and
    horizontal axes, then reconstructs ``[sin, cos]`` using the exact
    angle-addition identities as a batched ``(B, 2*v_box, 2) @ (B, 2, h_box)``
    product instead of multiple 3-D broadcast elementwise kernels.

    Returns
    -------
    sg_pair : array of shape (B, 2, v_box, h_box)
        ``sg_pair[:, 0]`` is the sine quadrature component and
        ``sg_pair[:, 1]`` is the cosine quadrature component.
    """
    n_filters = len(spatial_params_list)
    v_box = dv_sub.shape[0]
    h_box = dh_sub.shape[0]

    centerh = backend.asarray([p['centerh'] for p in spatial_params_list], dtype=compute_dtype)
    centerv = backend.asarray([p['centerv'] for p in spatial_params_list], dtype=compute_dtype)
    spatial_env = backend.asarray([p['spatial_env'] for p in spatial_params_list], dtype=compute_dtype)
    spatial_phase_offset = backend.asarray(
        [p['spatial_phase_offset'] for p in spatial_params_list], dtype=compute_dtype
    )

    fh_list = []
    fv_list = []
    for p in spatial_params_list:
        dir_rad = math.radians(p['direction'])
        sf_2pi = p['spatial_freq'] * 2.0 * math.pi
        fh_list.append(-sf_2pi * math.cos(dir_rad))
        fv_list.append(sf_2pi * math.sin(dir_rad))
    fh = backend.asarray(fh_list, dtype=compute_dtype)
    fv = backend.asarray(fv_list, dtype=compute_dtype)

    # Displacements along each 1-D axis: (B, h_box) and (B, v_box)
    dih = dh_sub.reshape(1, h_box) - centerh.reshape(n_filters, 1)
    div = dv_sub.reshape(1, v_box) - centerv.reshape(n_filters, 1)
    inv_two_var = 1.0 / (2.0 * spatial_env.reshape(n_filters, 1) ** 2)

    gauss_h = backend.exp(-(dih ** 2) * inv_two_var)
    gauss_v = backend.exp(-(div ** 2) * inv_two_var)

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
    return backend.matmul(v_mat, h_mat).reshape(n_filters, 2, v_box, h_box)


def _make_separable_spatial_gabors(dh_sub, dv_sub, spatial_params_list,
                                   backend, compute_dtype):
    """Synthesize 2-D spatial Gabor quadrature pairs using 1-D separability.

    Parameters
    ----------
    dh_sub : 1-D array of shape (h_box,)
        Horizontal coordinates for the active patch.
    dv_sub : 1-D array of shape (v_box,)
        Vertical coordinates for the active patch.
    spatial_params_list : list of dicts
        Normalized spatial filter parameter dicts (length ``B``).
    backend : module
        Active backend module.
    compute_dtype : str
        Working floating-point dtype.

    Returns
    -------
    sg_sin : array of shape (B, v_box, h_box)
    sg_cos : array of shape (B, v_box, h_box)
    """
    sg_pair = _make_separable_spatial_pair(
        dh_sub, dv_sub, spatial_params_list, backend, compute_dtype
    )
    return sg_pair[:, 0], sg_pair[:, 1]


def _make_temporal_gabors(dt, temporal_params_list, filter_temporal_width,
                          stimulus_fps, backend, compute_dtype):
    """Synthesize 1-D temporal Gabor quadrature pairs for a list of parameters.

    Returns
    -------
    tg_sin : array of shape (K, T)
    tg_cos : array of shape (K, T)
    """
    n_temp = len(temporal_params_list)
    temporal_env = backend.asarray(
        [p['temporal_env'] for p in temporal_params_list], dtype=compute_dtype
    ).reshape(n_temp, 1)

    ft_scale = (filter_temporal_width / float(stimulus_fps)) * 2.0 * math.pi
    ft = backend.asarray(
        [float(np.real(p['temporal_freq'] * ft_scale)) for p in temporal_params_list],
        dtype=compute_dtype,
    ).reshape(n_temp, 1)

    dt_centered = (dt - 0.5).reshape(1, filter_temporal_width)
    temporal_gaussian = backend.exp(-(dt_centered ** 2) / (2.0 * temporal_env ** 2))
    temporal_phase = dt_centered * ft
    tg_sin = temporal_gaussian * backend.sin(temporal_phase)
    tg_cos = temporal_gaussian * backend.cos(temporal_phase)
    return tg_sin, tg_cos


def _pad_temporal_chunk(signals, zero_top, zero_bot, backend):
    """Zero-pad a 2-D signal array along the time axis (axis=0)."""
    if zero_top == 0 and zero_bot == 0:
        return signals
    parts = []
    n_cols = signals.shape[1]
    if zero_top > 0:
        parts.append(backend.zeros_like(signals, shape=(zero_top, n_cols)))
    parts.append(signals)
    if zero_bot > 0:
        parts.append(backend.zeros_like(signals, shape=(zero_bot, n_cols)))
    return backend.concatenate(parts, axis=0)


def _convolve_temporal_quadrature(padded_sc, tg_sin_rev, tg_cos_rev,
                                  targets, backend):
    """Apply reversed temporal quadrature kernels to interleaved spatial responses.

    Parameters
    ----------
    padded_sc : array of shape (n_valid + T - 1, 2 * n_spatial)
        Interleaved ``[sin_0, cos_0, sin_1, cos_1, ...]`` spatial responses.
    tg_sin_rev, tg_cos_rev : arrays of shape (n_temp, T)
        Time-reversed temporal Gabor filters.
    targets : list of tuples ``(u_local, t_idx, out_idx)``
        Maps each requested output channel to its local spatial filter index
        and temporal kernel index.
    backend : module

    Returns
    -------
    channel_sin, channel_cos : arrays of shape (n_valid, len(targets))
    out_indices : list of int
        Output column index corresponding to each column of the returned arrays.
    """
    n_spatial = padded_sc.shape[1] // 2
    n_temp = tg_sin_rev.shape[0]
    n_pairs = len(targets)
    out_indices = [t[2] for t in targets]

    if n_temp * n_spatial <= 2 * n_pairs:
        # Shared temporal bank path: one correlate1d_valid call covers both
        # [tg_cos_rev; tg_sin_rev] and interleaved [sin, cos] spatial signals.
        tg_pair_rev = backend.concatenate([tg_cos_rev, tg_sin_rev], axis=0)  # (2K, T)
        corr_all = backend.correlate1d_valid(padded_sc, tg_pair_rev)  # (n_valid, 2K, 2U)
        n_valid = corr_all.shape[0]
        corr_view = corr_all.reshape(n_valid, 2, n_temp, n_spatial, 2)
        ch_sin_all = corr_view[:, 0, :, :, 0] + corr_view[:, 1, :, :, 1]  # (n_valid, K, U)
        ch_cos_all = corr_view[:, 0, :, :, 1] - corr_view[:, 1, :, :, 0]  # (n_valid, K, U)

        flat_indices = [t_idx * n_spatial + u_local for u_local, t_idx, _ in targets]
        channel_sin = ch_sin_all.reshape(n_valid, n_temp * n_spatial)[:, flat_indices]
        channel_cos = ch_cos_all.reshape(n_valid, n_temp * n_spatial)[:, flat_indices]
    else:
        # Sparse/unique temporal kernel fallback: compute only paired channels.
        padded_sin = padded_sc[:, 0::2]
        padded_cos = padded_sc[:, 1::2]
        u_indices = [t[0] for t in targets]
        t_indices = [t[1] for t in targets]
        pair_sin = padded_sin[:, u_indices]
        pair_cos = padded_cos[:, u_indices]
        pair_tcos = tg_cos_rev[t_indices]
        pair_tsin = tg_sin_rev[t_indices]

        channel_sin = (
            backend.correlate1d_paired_valid(pair_sin, pair_tcos)
            + backend.correlate1d_paired_valid(pair_cos, pair_tsin)
        )
        channel_cos = (
            backend.correlate1d_paired_valid(pair_cos, pair_tcos)
            - backend.correlate1d_paired_valid(pair_sin, pair_tsin)
        )

    return channel_sin, channel_cos, out_indices


def _spatial_sort_key(spatial_params):
    """Order spatial filters into compact 2-D tiles to tighten batch bounding boxes."""
    step = max(3.5 * spatial_params['spatial_env'], 1e-3)
    ix = int(math.floor(spatial_params['centerh'] / step))
    iy = int(math.floor(spatial_params['centerv'] / step))
    return (
        round(spatial_params['spatial_env'], 6),
        iy // 4,
        ix // 4,
        iy // 2,
        ix // 2,
        iy,
        ix,
        spatial_params['direction'],
        spatial_params['spatial_freq'],
    )


def _group_filters(filters, vhsize):
    """Group filters by temporal metadata and deduplicate spatial/temporal banks.

    Returns a list of dicts, one per ``(filter_temporal_width, stimulus_fps,
    aspect_ratio)`` group, each containing:
    - ``filter_temporal_width`` : int
    - ``stimulus_fps`` : float
    - ``aspect_ratio`` : float
    - ``spatial_params`` : list of unique spatial parameter dicts (spatially sorted)
    - ``temporal_params`` : list of unique temporal parameter dicts
    - ``spatial_targets`` : list of lists, mapping each unique spatial index
      to its ``(temporal_idx, output_filter_idx)`` tuples.
    """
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
        order = sorted(
            range(len(group['spatial_params'])),
            key=lambda idx: _spatial_sort_key(group['spatial_params'][idx]),
        )
        groups.append({
            'filter_temporal_width': group['filter_temporal_width'],
            'stimulus_fps': group['stimulus_fps'],
            'aspect_ratio': group['aspect_ratio'],
            'spatial_params': [group['spatial_params'][idx] for idx in order],
            'temporal_params': group['temporal_params'],
            'spatial_targets': [group['spatial_targets'][idx] for idx in order],
        })
    return groups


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
    return backend.asarray(array, dtype=target_str)


def _allocate_outputs(nimages, nfilters, dtype, return_raw, backend,
                      responses_in_cpu=False):
    """Allocate output buffer(s) on device or CPU NumPy memory."""
    if responses_in_cpu:
        out_dtype = _dtype_to_str(dtype)
        if return_raw:
            return (np.zeros((nimages, nfilters), dtype=out_dtype),
                    np.zeros((nimages, nfilters), dtype=out_dtype))
        return np.zeros((nimages, nfilters), dtype=out_dtype)

    if return_raw:
        return (backend.zeros((nimages, nfilters), dtype=dtype),
                backend.zeros((nimages, nfilters), dtype=dtype))
    return backend.zeros((nimages, nfilters), dtype=dtype)


# Cap low-memory micro-batch Gabor buffer to ~4 MB (512K float64 elements)
# so per-filter projection keeps small memory footprint while avoiding
# per-filter slice copies and tiny 2-column GEMMs.
_LOW_MEM_GABOR_ELEMENTS = 512 * 1024


def _build_masked_spatial_bank(dh, dv, spatial_params, vhsize, aspect_ratio,
                               masklimit, backend, compute_dtype):
    """Build flattened interleaved masked ``[sin_0, cos_0, ...]`` filter bank."""
    bbox = _compute_spatial_bounding_box(spatial_params, vhsize, aspect_ratio, masklimit)
    v_min, v_max, h_min, h_max = bbox
    if v_min >= v_max or h_min >= h_max:
        return bbox, None

    n_spatial = len(spatial_params)
    n_box_pixels = (v_max - v_min) * (h_max - h_min)
    sg_pair = _make_separable_spatial_pair(
        dh[h_min:h_max], dv[v_min:v_max], spatial_params, backend, compute_dtype
    ).reshape(n_spatial, 2, n_box_pixels)

    # Match dotspatial_frames masking exactly inside the bounding box.
    gabor_mask = (backend.abs(sg_pair[:, 0]) + backend.abs(sg_pair[:, 1])) > masklimit
    sg_pair = sg_pair * gabor_mask[:, None, :]
    # Zero-copy view: row 2*u is sg_sin[u], row 2*u + 1 is sg_cos[u].
    return bbox, sg_pair.reshape(2 * n_spatial, n_box_pixels)


def _extract_stimulus_box(stim_3d, stim_2d, bbox, t_start, t_end, n_box_pixels):
    """Slice a stimulus window cropped to ``bbox`` without copying full frames."""
    _, vdim, hdim = stim_3d.shape
    v_min, v_max, h_min, h_max = bbox
    if v_min == 0 and v_max == vdim and h_min == 0 and h_max == hdim:
        return stim_2d[t_start:t_end]
    return stim_3d[t_start:t_end, v_min:v_max, h_min:h_max].reshape(
        t_end - t_start, n_box_pixels
    )


def _project_stimulus_per_spatial(stimulus,
                                  filters,
                                  quadrature_combination=sqrt_sum_squares,
                                  output_nonlinearity=log_compress,
                                  vhsize=(),
                                  dtype='float32',
                                  masklimit=0.001,
                                  return_raw=False,
                                  show_progress=True):
    """Low-memory projection over cache-sized micro-batches of unique spatial filters."""
    backend = get_backend()
    compute_dtype = _resolve_compute_dtype(stimulus, dtype, backend)
    stim_3d, vhsize = _prepare_stimulus(stimulus, vhsize, backend, compute_dtype=compute_dtype)
    nimages, vdim, hdim = stim_3d.shape
    stim_2d = stim_3d.reshape(nimages, vdim * hdim)
    nfilters = len(filters)

    outputs = _allocate_outputs(nimages, nfilters, dtype, return_raw, backend)
    if nimages == 0 or nfilters == 0:
        return outputs

    groups = _group_filters(filters, vhsize)
    micro_batch = max(1, min(16, _LOW_MEM_GABOR_ELEMENTS // max(2 * vdim * hdim, 1)))
    dv = backend.linspace(0, 1, vdim, endpoint=True, dtype=compute_dtype)
    dh_cache = {}
    batch_iter = []
    for group in groups:
        n_unique_spatial = len(group['spatial_params'])
        for batch_start in range(0, n_unique_spatial, micro_batch):
            batch_end = min(batch_start + micro_batch, n_unique_spatial)
            batch_iter.append((group, batch_start, batch_end))

    if show_progress:
        iterator = iterator_func(batch_iter, 'project_stimulus', total=len(batch_iter))
    else:
        iterator = batch_iter

    # Precompute temporal banks per group once.
    group_temporal = {}
    for group in groups:
        group_id = id(group)
        filter_temporal_width = group['filter_temporal_width']
        aspect_ratio = group['aspect_ratio']
        if aspect_ratio not in dh_cache:
            dh_cache[aspect_ratio] = backend.linspace(
                0, aspect_ratio, hdim, endpoint=True, dtype=compute_dtype
            )

        dt = backend.linspace(0, 1, filter_temporal_width, endpoint=False, dtype=compute_dtype)
        tg_sin, tg_cos = _make_temporal_gabors(
            dt, group['temporal_params'], filter_temporal_width,
            group['stimulus_fps'], backend, compute_dtype,
        )
        tdxc = int(math.ceil(filter_temporal_width / 2.0))
        group_temporal[group_id] = (
            backend.flip(tg_sin, axis=-1),
            backend.flip(tg_cos, axis=-1),
            filter_temporal_width - tdxc,  # pad_before
            tdxc - 1,                      # pad_after
        )

    for group, batch_start, batch_end in iterator:
        aspect_ratio = group['aspect_ratio']
        tg_sin_rev, tg_cos_rev, pad_before, pad_after = group_temporal[id(group)]
        batch_spatial = group['spatial_params'][batch_start:batch_end]
        targets = []
        for u_local, u_idx in enumerate(range(batch_start, batch_end)):
            for t_idx, out_idx in group['spatial_targets'][u_idx]:
                targets.append((u_local, t_idx, out_idx))

        bbox, sg_both = _build_masked_spatial_bank(
            dh_cache[aspect_ratio], dv, batch_spatial,
            vhsize, aspect_ratio, masklimit, backend, compute_dtype,
        )
        if sg_both is None:
            channel_sin = backend.zeros((nimages, len(targets)), dtype=compute_dtype)
            channel_cos = backend.zeros((nimages, len(targets)), dtype=compute_dtype)
            out_indices = [t[2] for t in targets]
        else:
            v_min, v_max, h_min, h_max = bbox
            n_box_pixels = (v_max - v_min) * (h_max - h_min)
            stim_box = _extract_stimulus_box(stim_3d, stim_2d, bbox, 0, nimages, n_box_pixels)
            spatial_sc = stim_box @ sg_both.T  # (nimages, 2 * U_b)
            padded_sc = _pad_temporal_chunk(spatial_sc, pad_before, pad_after, backend)
            channel_sin, channel_cos, out_indices = _convolve_temporal_quadrature(
                padded_sc, tg_sin_rev, tg_cos_rev, targets, backend
            )

        if return_raw:
            outputs[0][:, out_indices] = _cast_output(channel_sin, dtype, backend)
            outputs[1][:, out_indices] = _cast_output(channel_cos, dtype, backend)
        else:
            channel_response = quadrature_combination(channel_sin, channel_cos)
            if output_nonlinearity is not None:
                channel_response = output_nonlinearity(channel_response)
            outputs[:, out_indices] = _cast_output(channel_response, dtype, backend)

    return outputs


def _project_stimulus_batched_impl(stimulus,
                                   filters,
                                   quadrature_combination=sqrt_sum_squares,
                                   output_nonlinearity=log_compress,
                                   vhsize=(),
                                   dtype='float32',
                                   batch_size=128,
                                   stimulus_batch_size=None,
                                   masklimit=0.001,
                                   frames_in_cpu=False,
                                   responses_in_cpu=False,
                                   return_raw=False):
    """Shared batched projection engine for energy and raw quadrature outputs."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if stimulus_batch_size is not None and stimulus_batch_size <= 0:
        raise ValueError(
            f"stimulus_batch_size must be positive or None, got {stimulus_batch_size}")

    backend = get_backend()
    compute_dtype = _resolve_compute_dtype(stimulus, dtype, backend)
    stim_3d, vhsize = _prepare_stimulus(
        stimulus, vhsize, backend, compute_dtype=compute_dtype,
        move_to_backend=not frames_in_cpu,
    )
    nimages, vdim, hdim = stim_3d.shape
    stim_2d = stim_3d.reshape(nimages, vdim * hdim)
    nfilters = len(filters)

    outputs = _allocate_outputs(
        nimages, nfilters, dtype, return_raw, backend,
        responses_in_cpu=responses_in_cpu,
    )
    if nimages == 0 or nfilters == 0:
        return outputs

    chunk_step = max(nimages, 1) if stimulus_batch_size is None else stimulus_batch_size
    groups = _group_filters(filters, vhsize)
    dv = backend.linspace(0, 1, vdim, endpoint=True, dtype=compute_dtype)
    dh_cache = {}

    for group in groups:
        aspect_ratio = group['aspect_ratio']
        filter_temporal_width = group['filter_temporal_width']
        if aspect_ratio not in dh_cache:
            dh_cache[aspect_ratio] = backend.linspace(
                0, aspect_ratio, hdim, endpoint=True, dtype=compute_dtype
            )
        dh = dh_cache[aspect_ratio]

        dt = backend.linspace(0, 1, filter_temporal_width, endpoint=False, dtype=compute_dtype)
        tg_sin, tg_cos = _make_temporal_gabors(
            dt, group['temporal_params'], filter_temporal_width,
            group['stimulus_fps'], backend, compute_dtype,
        )
        tg_sin_rev = backend.flip(tg_sin, axis=-1)
        tg_cos_rev = backend.flip(tg_cos, axis=-1)

        tdxc = int(math.ceil(filter_temporal_width / 2.0))
        pad_before = filter_temporal_width - tdxc
        pad_after = tdxc - 1

        spatial_params = group['spatial_params']
        spatial_targets = group['spatial_targets']
        n_unique_spatial = len(spatial_params)

        # Iterate over spatial filter batches first so each Gabor bank is built
        # once and reused across all temporal stimulus chunks.
        for batch_start in range(0, n_unique_spatial, batch_size):
            batch_end = min(batch_start + batch_size, n_unique_spatial)
            batch_spatial = spatial_params[batch_start:batch_end]

            targets = []
            for u_local, u_idx in enumerate(range(batch_start, batch_end)):
                for t_idx, out_idx in spatial_targets[u_idx]:
                    targets.append((u_local, t_idx, out_idx))
            out_indices = [t[2] for t in targets]

            bbox, sg_both = _build_masked_spatial_bank(
                dh, dv, batch_spatial, vhsize, aspect_ratio,
                masklimit, backend, compute_dtype,
            )
            sg_both_t = sg_both.T if sg_both is not None else None
            v_min, v_max, h_min, h_max = bbox
            n_box_pixels = (v_max - v_min) * (h_max - h_min)

            for t_start in range(0, nimages, chunk_step):
                t_end = min(t_start + chunk_step, nimages)
                n_valid = t_end - t_start

                if sg_both_t is None:
                    channel_sin = backend.zeros((n_valid, len(targets)), dtype=compute_dtype)
                    channel_cos = backend.zeros((n_valid, len(targets)), dtype=compute_dtype)
                else:
                    chunk_start = max(t_start - pad_before, 0)
                    chunk_end = min(t_end + pad_after, nimages)
                    zero_top = pad_before - (t_start - chunk_start)
                    zero_bot = pad_after - (chunk_end - t_end)

                    stim_box_2d = _extract_stimulus_box(
                        stim_3d, stim_2d, bbox, chunk_start, chunk_end, n_box_pixels
                    )
                    if frames_in_cpu:
                        stim_box_2d = backend.asarray(stim_box_2d, dtype=compute_dtype)

                    # Single batched GEMM: (chunk_len, n_box_pixels) @ (n_box_pixels, 2*U_b)
                    spatial_sc = stim_box_2d @ sg_both_t
                    padded_sc = _pad_temporal_chunk(spatial_sc, zero_top, zero_bot, backend)
                    channel_sin, channel_cos, out_indices = _convolve_temporal_quadrature(
                        padded_sc, tg_sin_rev, tg_cos_rev, targets, backend
                    )

                if return_raw:
                    sin_out = _cast_output(channel_sin, dtype, backend)
                    cos_out = _cast_output(channel_cos, dtype, backend)
                    if responses_in_cpu:
                        outputs[0][t_start:t_end, out_indices] = backend.to_numpy(sin_out)
                        outputs[1][t_start:t_end, out_indices] = backend.to_numpy(cos_out)
                    else:
                        outputs[0][t_start:t_end, out_indices] = sin_out
                        outputs[1][t_start:t_end, out_indices] = cos_out
                else:
                    channel_response = quadrature_combination(channel_sin, channel_cos)
                    channel_response = output_nonlinearity(channel_response)
                    batch_out = _cast_output(channel_response, dtype, backend)
                    if responses_in_cpu:
                        outputs[t_start:t_end, out_indices] = backend.to_numpy(batch_out)
                    else:
                        outputs[t_start:t_end, out_indices] = batch_out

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
    return _project_stimulus_per_spatial(
        stimulus,
        filters,
        vhsize=vhsize,
        dtype=dtype,
        return_raw=True,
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
    return _project_stimulus_per_spatial(
        stimulus,
        filters,
        quadrature_combination=quadrature_combination,
        output_nonlinearity=output_nonlinearity,
        vhsize=vhsize,
        dtype=dtype,
        return_raw=False,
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
                                   phase_offset=phase_offset,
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
    compute_dtype = _resolve_compute_dtype(stimulus, spatial_gabor_sin.dtype, backend)
    stimulus = backend.asarray(stimulus, dtype=compute_dtype)
    gabors = backend.stack([
        backend.asarray(spatial_gabor_sin, dtype=compute_dtype).reshape(-1),
        backend.asarray(spatial_gabor_cos, dtype=compute_dtype).reshape(-1),
    ])

    nimages = stimulus.shape[0]
    if nimages == 0:
        empty = backend.zeros((0,), dtype=compute_dtype)
        return empty, backend.zeros_like(empty)

    # dot the gabors with the stimulus on active pixels only
    mask = backend.abs(gabors).sum(0) > masklimit
    masked_gabors = gabors[:, mask]
    if masked_gabors.shape[1] == 0:
        zeros = backend.zeros((nimages,), dtype=compute_dtype)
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

    tg_sin = backend.asarray(temporal_gabor_sin, dtype=gabor_sin.dtype).reshape(1, -1)
    tg_cos = backend.asarray(temporal_gabor_cos, dtype=gabor_sin.dtype).reshape(1, -1)
    tg_sin_rev = backend.flip(tg_sin, axis=-1)
    tg_cos_rev = backend.flip(tg_cos, axis=-1)

    filter_temporal_width = tg_sin.shape[1]
    tdxc = int(math.ceil(filter_temporal_width / 2.0))
    pad_before = filter_temporal_width - tdxc
    pad_after = tdxc - 1

    spatial_sc = backend.column_stack([gabor_sin, gabor_cos])
    padded_sc = _pad_temporal_chunk(spatial_sc, pad_before, pad_after, backend)
    channel_sin, channel_cos, _ = _convolve_temporal_quadrature(
        padded_sc, tg_sin_rev, tg_cos_rev, [(0, 0, 0)], backend
    )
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
    stim_3d, vhsize = _prepare_stimulus(stimulus, (), backend, compute_dtype=compute_dtype)
    nimages, vdim, hdim = stim_3d.shape

    if aspect_ratio == 'auto':
        aspect_ratio = hdim/float(vdim)

    parameter_names, gabor_parameters = mk_moten_pyramid_params(
        1.,                     # fps
        filter_temporal_width=1.,
        aspect_ratio=aspect_ratio,
        temporal_frequencies=[0.],
        spatial_directions=[0.],
        spatial_frequencies=spatial_frequencies,
        )

    ngabors = gabor_parameters.shape[0]
    filters = [{name : gabor_parameters[idx, pdx] for pdx, name \
                in enumerate(parameter_names)} \
               for idx in range(ngabors)]

    info = 'Computing responses for #%i filters across #%i images (aspect_ratio=%0.03f)'
    print(info%(len(gabor_parameters), nimages, aspect_ratio))

    channels = backend.zeros((nimages, ngabors), dtype=dtype)
    if nimages > 0 and ngabors > 0:
        dh = backend.linspace(0, aspect_ratio, hdim, endpoint=True, dtype=compute_dtype)
        dv = backend.linspace(0, 1, vdim, endpoint=True, dtype=compute_dtype)
        for idx, gabor_param_dict in iterator_func(enumerate(filters),
                                              '%s.compute_spatial_gabor_responses'%__name__,
                                              total=ngabors):
            norm = _normalize_filter_params(vhsize, gabor_param_dict)
            bbox, sg_both = _build_masked_spatial_bank(
                dh, dv, [norm], vhsize, aspect_ratio, 0.001, backend, compute_dtype
            )
            if sg_both is None:
                channel_sin = backend.zeros((nimages,), dtype=compute_dtype)
                channel_cos = backend.zeros_like(channel_sin)
            else:
                v_min, v_max, h_min, h_max = bbox
                stim_box = stim_3d[:, v_min:v_max, h_min:h_max].reshape(
                    nimages, (v_max - v_min) * (h_max - h_min)
                )
                spatial_sc = stim_box @ sg_both.T  # (nimages, 2)
                channel_sin, channel_cos = spatial_sc[:, 0], spatial_sc[:, 1]
            channel = quadrature_combination(channel_sin, channel_cos)
            channels[:, idx] = _cast_output(channel, dtype, backend)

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

    channels = _project_stimulus_per_spatial(
        stimulus,
        filters,
        quadrature_combination=quadrature_combination,
        output_nonlinearity=None,
        vhsize=vhsize,
        dtype=dtype,
        return_raw=False,
    )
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
    aspect_ratio = f0['aspect_ratio']
    stimulus_fps = f0['stimulus_fps']
    filter_temporal_width = f0['filter_temporal_width']

    # Validate that shared parameters are consistent across the batch
    for f in norm_filters[1:]:
        assert f['filter_temporal_width'] == filter_temporal_width, \
            "All filters in a batch must share the same filter_temporal_width"
        assert f['stimulus_fps'] == stimulus_fps, \
            "All filters in a batch must share the same stimulus_fps"

    dh = backend.linspace(0, aspect_ratio, hdim, endpoint=True, dtype=compute_dtype)
    dv = backend.linspace(0, 1, vdim, endpoint=True, dtype=compute_dtype)
    dt = backend.linspace(0, 1, filter_temporal_width, endpoint=False, dtype=compute_dtype)

    n_batch = len(norm_filters)
    sg_sin, sg_cos = _make_separable_spatial_gabors(dh, dv, norm_filters, backend, compute_dtype)
    tg_sin, tg_cos = _make_temporal_gabors(
        dt, norm_filters, filter_temporal_width, stimulus_fps, backend, compute_dtype
    )

    return (
        sg_sin.reshape(n_batch, npixels),
        sg_cos.reshape(n_batch, npixels),
        tg_sin,
        tg_cos,
    )


def _compute_temporal_pad(filters):
    '''Compute the number of padding frames needed for temporal batching.

    The temporal convolution shifts frames by up to
    ``filter_temporal_width // 2`` positions in either direction.  To
    avoid edge artifacts when processing temporal batches, each batch is
    conservatively padded by ``filter_temporal_width - 1`` frames on
    each side.  The filter width is negligible compared to typical
    stimulus durations, so the extra overlap imposes little overhead.

    Parameters
    ----------
    filters : list of dicts
        Filter parameter dictionaries.

    Returns
    -------
    pad : int
        Number of frames to pad on each side of a temporal batch.
    '''
    max_filter_temporal_width = 0
    for f in filters:
        filter_temporal_width = f.get('filter_temporal_width', 'auto')
        if filter_temporal_width == 'auto':
            filter_temporal_width = int(f['stimulus_fps'] * (2 / 3.))
        max_filter_temporal_width = max(max_filter_temporal_width,
                                        int(filter_temporal_width))
    return max_filter_temporal_width - 1 if max_filter_temporal_width > 0 else 0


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
    spatial and temporal filters, crops each batch to its active bounding box,
    and executes batched matrix multiplications and 1-D cross-correlations.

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
        Number of unique spatial filters to process simultaneously.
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
    return _project_stimulus_batched_impl(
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
        Number of unique spatial filters to process simultaneously. Larger
        values use more memory but reduce Python-loop overhead.
    stimulus_batch_size : int or None
        Number of stimulus frames to process at a time.  When ``None``
        (default), all frames are processed together. Otherwise, the
        stimulus is processed in frame batchs with this size.
    masklimit : float
        Threshold for zeroing near-zero gabor pixels. Matches the
        ``masklimit`` parameter of :func:`dotspatial_frames`.
    frames_in_cpu : bool, optional
        When ``False`` (default), the entire stimulus is moved to the
        active backend device before processing. When ``True``, only the
        frames in each batch are copied to reduce VRAM use.
    responses_in_cpu : bool, optional
        When ``False`` (default), the full ``(nimages, nfilters)`` output
        array is allocated on the active backend device.  When ``True``,
        the output array is a numpy array on CPU, and each batch's response
        is copied out of the GPU at to reduce VRAM use.

    Returns
    -------
    filter_responses : array, (nimages, nfilters)
        When ``responses_in_cpu=True`` this is always a NumPy ndarray.
        Otherwise the array lives on the active backend device.
    '''
    return _project_stimulus_batched_impl(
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
