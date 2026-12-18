"""Comprehensive equivalence tests for optimized motion-energy computation.

Verifies that all optimized code paths and backend primitives match an
unoptimized textbook NumPy reference oracle, preserve parameter and dtype
invariance, and agree across all available backends (numpy, torch,
torch_cuda, torch_mps).
"""
import math

import numpy as np
import pytest

import moten
from moten import core, utils
from moten.backend import get_backend, set_backend
from moten.tests.conftest import (
    SMALL_PYRAMID_KWARGS,
    has_torch,
    make_test_stimulus,
)


# ---------------------------------------------------------------------------
# Backend availability helpers and tolerances
# ---------------------------------------------------------------------------

def _has_torch_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _has_torch_mps():
    try:
        import torch
        return torch.backends.mps.is_available()
    except ImportError:
        return False


AVAILABLE_BACKENDS = ["numpy"]
if has_torch():
    AVAILABLE_BACKENDS.append("torch")
if _has_torch_cuda():
    AVAILABLE_BACKENDS.append("torch_cuda")
if _has_torch_mps():
    AVAILABLE_BACKENDS.append("torch_mps")

_NONDEFAULT_BACKENDS = ["torch", "torch_cuda", "torch_mps"]

_SKIP_REASONS = {
    "torch": "PyTorch not installed",
    "torch_cuda": "PyTorch CUDA not available",
    "torch_mps": "PyTorch MPS not available",
}

_AVAILABILITY_CHECKS = {
    "torch": has_torch,
    "torch_cuda": _has_torch_cuda,
    "torch_mps": _has_torch_mps,
}


def _skip_if_unavailable(backend_name):
    check = _AVAILABILITY_CHECKS.get(backend_name)
    if check is not None and not check():
        pytest.skip(_SKIP_REASONS[backend_name])


def _tol_for_backend(backend_name, dtype="float64"):
    if backend_name == "torch_mps":
        return 5e-3, 1e-2
    if dtype == "float32":
        return 1e-4, 1e-4
    return 1e-10, 1e-10


def _tol_cross_backend(backend_name, dtype="float64"):
    if backend_name == "torch_mps":
        return 5e-3, 1e-2
    if dtype == "float32":
        return 1e-4, 1e-4
    return 1e-5, 1e-5


# ---------------------------------------------------------------------------
# Unoptimized textbook NumPy reference oracle
# ---------------------------------------------------------------------------

def _reference_mk_3d_gabor(
    vhsize,
    stimulus_fps,
    aspect_ratio="auto",
    filter_temporal_width="auto",
    centerh=0.5,
    centerv=0.5,
    direction=45.0,
    spatial_freq=16.0,
    spatial_env=0.3,
    temporal_freq=2.0,
    temporal_env=0.3,
    spatial_phase_offset=0.0,
):
    """Direct 2-D meshgrid reference matching the original mk_3d_gabor."""
    vdim, hdim = vhsize
    if aspect_ratio == "auto":
        aspect_ratio = hdim / float(vdim)
    if filter_temporal_width == "auto":
        filter_temporal_width = int(stimulus_fps * (2 / 3.0))
    filter_temporal_width = int(filter_temporal_width)

    dh = np.linspace(0, aspect_ratio, hdim, endpoint=True)
    dv = np.linspace(0, 1, vdim, endpoint=True)
    dt = np.linspace(0, 1, filter_temporal_width, endpoint=False)
    ihs, ivs = np.meshgrid(dh, dv)

    fh = -spatial_freq * np.cos(np.asarray(direction / 180.0 * np.pi)) * 2 * np.pi
    fv = spatial_freq * np.sin(np.asarray(direction / 180.0 * np.pi)) * 2 * np.pi
    ft = np.real(
        np.asarray(temporal_freq * (filter_temporal_width / float(stimulus_fps)))
    ) * 2 * np.pi

    spatial_gaussian = np.exp(
        -((ihs - centerh) ** 2 + (ivs - centerv) ** 2) / (2 * spatial_env ** 2)
    )
    phase = (ihs - centerh) * fh + (ivs - centerv) * fv + spatial_phase_offset
    sg_sin = spatial_gaussian * np.sin(phase)
    sg_cos = spatial_gaussian * np.cos(phase)

    temporal_gaussian = np.exp(-(dt - 0.5) ** 2 / (2 * temporal_env ** 2))
    tg_sin = temporal_gaussian * np.sin((dt - 0.5) * ft)
    tg_cos = temporal_gaussian * np.cos((dt - 0.5) * ft)
    return sg_sin, sg_cos, tg_sin, tg_cos


def _reference_dotspatial_frames(sg_sin, sg_cos, stimulus_2d, masklimit=0.001):
    """Direct per-filter masked dot-product reference."""
    gabors = np.stack([sg_sin.reshape(-1), sg_cos.reshape(-1)])
    mask = np.abs(gabors).sum(0) > masklimit
    gabor_prod = (gabors[:, mask] @ stimulus_2d.T[mask]).T
    return gabor_prod[:, 0], gabor_prod[:, 1]


def _reference_dotdelay_frames(
    sg_sin, sg_cos, tg_sin, tg_cos, stimulus_2d, masklimit=0.001
):
    """Direct delay-shift loop reference matching the original dotdelay_frames."""
    gabor_sin, gabor_cos = _reference_dotspatial_frames(
        sg_sin, sg_cos, stimulus_2d, masklimit=masklimit
    )
    gabor_prod = np.column_stack([gabor_sin, gabor_cos])
    temporal_gabors = np.stack([tg_sin, tg_cos])

    outs = gabor_prod[:, [0]] @ temporal_gabors[[1]] + gabor_prod[:, [1]] @ temporal_gabors[[0]]
    outc = -gabor_prod[:, [0]] @ temporal_gabors[[0]] + gabor_prod[:, [1]] @ temporal_gabors[[1]]

    nouts = np.zeros_like(outs)
    noutc = np.zeros_like(outc)
    tdxc = int(math.ceil(outs.shape[1] / 2.0))
    for ddx in range(outs.shape[1]):
        num = ddx - tdxc + 1
        if num == 0:
            nouts[:, ddx] = outs[:, ddx]
            noutc[:, ddx] = outc[:, ddx]
        elif num > 0:
            nouts[num:, ddx] = outs[:-num, ddx]
            noutc[num:, ddx] = outc[:-num, ddx]
        else:
            nouts[:num, ddx] = outs[abs(num):, ddx]
            noutc[:num, ddx] = outc[abs(num):, ddx]

    return nouts.sum(-1), noutc.sum(-1)


def _reference_raw_project_stimulus(stimulus, filters, vhsize=(), dtype="float64", masklimit=0.001):
    """Direct per-filter raw projection reference."""
    if stimulus.ndim == 3:
        nimages, vdim, hdim = stimulus.shape
        stim_2d = np.asarray(stimulus, dtype=np.float64).reshape(nimages, -1)
        vhsize = (vdim, hdim)
    else:
        nimages = stimulus.shape[0]
        stim_2d = np.asarray(stimulus, dtype=np.float64)

    nfilters = len(filters)
    sin_resp = np.zeros((nimages, nfilters), dtype=dtype)
    cos_resp = np.zeros((nimages, nfilters), dtype=dtype)
    for idx, params in enumerate(filters):
        sg0, sg90, tg0, tg90 = _reference_mk_3d_gabor(vhsize, **params)
        ch_sin, ch_cos = _reference_dotdelay_frames(
            sg0, sg90, tg0, tg90, stim_2d, masklimit=masklimit
        )
        sin_resp[:, idx] = ch_sin
        cos_resp[:, idx] = ch_cos
    return sin_resp, cos_resp


def _reference_project_stimulus(
    stimulus,
    filters,
    vhsize=(),
    quadrature_combination=None,
    output_nonlinearity=None,
    dtype="float64",
    masklimit=0.001,
):
    """Direct per-filter motion-energy projection reference."""
    if quadrature_combination is None:
        quadrature_combination = lambda s, c: np.sqrt(s ** 2 + c ** 2)
    if output_nonlinearity is None:
        output_nonlinearity = lambda x: np.log(x + 1e-05)

    sin_resp, cos_resp = _reference_raw_project_stimulus(
        stimulus, filters, vhsize=vhsize, dtype="float64", masklimit=masklimit
    )
    out = np.zeros_like(sin_resp, dtype=dtype)
    for idx in range(len(filters)):
        out[:, idx] = output_nonlinearity(
            quadrature_combination(sin_resp[:, idx], cos_resp[:, idx])
        )
    return out


# ---------------------------------------------------------------------------
# 1. Ground-truth reference oracle equivalence
# ---------------------------------------------------------------------------

class TestReferenceOracleEquivalence:
    """Verify optimized functions match the unoptimized textbook oracle."""

    @pytest.mark.parametrize(
        "params",
        [
            dict(stimulus_fps=15, spatial_freq=4.0, temporal_freq=2.0, direction=45.0),
            dict(stimulus_fps=15, spatial_freq=0.0, temporal_freq=2.0, direction=0.0),
            dict(stimulus_fps=15, spatial_freq=4.0, temporal_freq=0.0, direction=90.0),
            dict(
                stimulus_fps=15,
                spatial_freq=4.0,
                temporal_freq=2.0,
                spatial_env=float("inf"),
                temporal_env=float("inf"),
            ),
            dict(
                stimulus_fps=24,
                spatial_freq=16.0,
                temporal_freq=4.0,
                direction=135.0,
                spatial_phase_offset=0.75,
                aspect_ratio=1.25,
                filter_temporal_width=9,
            ),
            dict(
                stimulus_fps=1,
                spatial_freq=2.0,
                temporal_freq=0.0,
                filter_temporal_width=1,
                temporal_env=float("inf"),
            ),
        ],
    )
    def test_mk_3d_gabor_matches_oracle(self, params):
        set_backend("numpy")
        vhsize = (24, 32)
        ref = _reference_mk_3d_gabor(vhsize, **params)
        actual = core.mk_3d_gabor(vhsize, **params)

        for comp_idx, (exp_arr, act_arr) in enumerate(zip(ref, actual)):
            np.testing.assert_allclose(
                act_arr,
                exp_arr,
                atol=1e-12,
                rtol=1e-12,
                err_msg=f"mk_3d_gabor component {comp_idx} mismatch for {params}",
            )

    def test_mk_3d_gabor_batched_matches_oracle(self):
        set_backend("numpy")
        vhsize = (20, 30)
        filters = [
            dict(
                stimulus_fps=24,
                filter_temporal_width=10,
                aspect_ratio=1.5,
                centerh=0.3,
                centerv=0.4,
                direction=30.0,
                spatial_freq=8.0,
                spatial_env=0.1,
                temporal_freq=0.0,
                temporal_env=float("inf"),
                spatial_phase_offset=0.5,
            ),
            dict(
                stimulus_fps=24,
                filter_temporal_width=10,
                aspect_ratio=1.5,
                centerh=0.75,
                centerv=0.5,
                direction=210.0,
                spatial_freq=0.0,
                spatial_env=float("inf"),
                temporal_freq=4.0,
                temporal_env=0.3,
                spatial_phase_offset=0.0,
            ),
        ]
        sg_sin, sg_cos, tg_sin, tg_cos = core.mk_3d_gabor_batched(vhsize, filters)
        for idx, params in enumerate(filters):
            r_sg0, r_sg90, r_tg0, r_tg90 = _reference_mk_3d_gabor(vhsize, **params)
            np.testing.assert_allclose(sg_sin[idx], r_sg0.ravel(), atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(sg_cos[idx], r_sg90.ravel(), atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(tg_sin[idx], r_tg0, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(tg_cos[idx], r_tg90, atol=1e-12, rtol=1e-12)

    def test_dotspatial_and_dotdelay_match_oracle(self):
        set_backend("numpy")
        stim = make_test_stimulus(nimages=35, vdim=24, hdim=32, seed=7)
        stim_2d = stim.reshape(35, -1)
        sg0, sg90, tg0, tg90 = _reference_mk_3d_gabor(
            (24, 32), stimulus_fps=15, spatial_freq=8.0, temporal_freq=2.0
        )

        ref_s, ref_c = _reference_dotspatial_frames(sg0, sg90, stim_2d)
        act_s, act_c = core.dotspatial_frames(sg0, sg90, stim_2d)
        np.testing.assert_allclose(act_s, ref_s, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(act_c, ref_c, atol=1e-12, rtol=1e-12)

        ref_ds, ref_dc = _reference_dotdelay_frames(sg0, sg90, tg0, tg90, stim_2d)
        act_ds, act_dc = core.dotdelay_frames(sg0, sg90, tg0, tg90, stim_2d)
        np.testing.assert_allclose(act_ds, ref_ds, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(act_dc, ref_dc, atol=1e-11, rtol=1e-11)

    def test_high_frequency_localized_filters_match_oracle(self):
        """High-sf filters where bbox cropping discards >90% of pixels."""
        set_backend("numpy")
        stim = make_test_stimulus(nimages=25, vdim=48, hdim=64, seed=11)
        pyramid = moten.pyramids.MotionEnergyPyramid(
            stimulus_vhsize=(48, 64),
            stimulus_fps=24,
            temporal_frequencies=[0, 2, 4],
            spatial_frequencies=[8, 16, 32],
            spatial_directions=[0, 90, 180],
        )
        # Take a diverse slice including the smallest spatial envelopes.
        filters = pyramid.filters[::7]

        ref_sin, ref_cos = _reference_raw_project_stimulus(stim, filters, dtype="float64")
        ref_energy = _reference_project_stimulus(stim, filters, dtype="float64")

        pf_sin, pf_cos = core.raw_project_stimulus(stim, filters, dtype="float64")
        pf_energy = core.project_stimulus(stim, filters, dtype="float64")
        b_sin, b_cos = core.raw_project_stimulus_batched(
            stim, filters, dtype="float64", batch_size=13, stimulus_batch_size=9
        )
        b_energy = core.project_stimulus_batched(
            stim, filters, dtype="float64", batch_size=13, stimulus_batch_size=9
        )

        np.testing.assert_allclose(pf_sin, ref_sin, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(pf_cos, ref_cos, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(pf_energy, ref_energy, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(b_sin, ref_sin, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(b_cos, ref_cos, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(b_energy, ref_energy, atol=1e-11, rtol=1e-11)

    @pytest.mark.parametrize("filter_temporal_width", [1, 9, 10, 16])
    @pytest.mark.parametrize("nimages", [1, 3, 5, 22])
    def test_temporal_widths_and_short_stimuli_match_oracle(
        self, filter_temporal_width, nimages
    ):
        set_backend("numpy")
        stim = make_test_stimulus(nimages=nimages, vdim=16, hdim=24, seed=5)
        pyramid = moten.pyramids.MotionEnergyPyramid(
            stimulus_vhsize=(16, 24),
            stimulus_fps=24,
            filter_temporal_width=filter_temporal_width,
            temporal_frequencies=[0, 2],
            spatial_frequencies=[0, 4],
            spatial_directions=[0, 90],
        )
        filters = pyramid.filters
        ref = _reference_project_stimulus(stim, filters, dtype="float64")
        pf = core.project_stimulus(stim, filters, dtype="float64")
        batched = core.project_stimulus_batched(
            stim, filters, dtype="float64", batch_size=4, stimulus_batch_size=2
        )

        np.testing.assert_allclose(pf, ref, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(batched, ref, atol=1e-11, rtol=1e-11)

    def test_offscreen_and_high_masklimit_match_oracle(self):
        set_backend("numpy")
        stim = make_test_stimulus(nimages=20, vdim=16, hdim=24, seed=3)
        offscreen = [
            dict(
                stimulus_fps=15,
                filter_temporal_width=10,
                aspect_ratio=1.5,
                centerh=0.5,
                centerv=5.0,
                direction=0.0,
                spatial_freq=8.0,
                spatial_env=0.05,
                temporal_freq=2.0,
                temporal_env=0.3,
                spatial_phase_offset=0.0,
            ),
            dict(
                stimulus_fps=15,
                filter_temporal_width=10,
                aspect_ratio=1.5,
                centerh=-4.0,
                centerv=-4.0,
                direction=45.0,
                spatial_freq=4.0,
                spatial_env=0.05,
                temporal_freq=0.0,
                temporal_env=float("inf"),
                spatial_phase_offset=0.0,
            ),
        ]

        ref_sin, ref_cos = _reference_raw_project_stimulus(stim, offscreen, dtype="float64")
        ref_energy = _reference_project_stimulus(stim, offscreen, dtype="float64")

        pf_sin, pf_cos = core.raw_project_stimulus(stim, offscreen, dtype="float64")
        b_sin, b_cos = core.raw_project_stimulus_batched(stim, offscreen, dtype="float64")
        b_energy = core.project_stimulus_batched(stim, offscreen, dtype="float64")

        np.testing.assert_allclose(pf_sin, ref_sin, atol=1e-12)
        np.testing.assert_allclose(pf_cos, ref_cos, atol=1e-12)
        np.testing.assert_allclose(b_sin, ref_sin, atol=1e-12)
        np.testing.assert_allclose(b_cos, ref_cos, atol=1e-12)
        np.testing.assert_allclose(b_energy, ref_energy, atol=1e-12)

        # High masklimit (> sqrt(2)) empties every filter mask.
        pyramid = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)
        filters = pyramid.filters[:6]
        ref_hi = _reference_project_stimulus(stim, filters, dtype="float64", masklimit=2.0)
        b_hi = core.project_stimulus_batched(stim, filters, dtype="float64", masklimit=2.0)
        np.testing.assert_allclose(b_hi, ref_hi, atol=1e-12)

    def test_edge_filter_params_match_oracle(self):
        """Test sf=0, tf=0, inf envelopes, non-zero phase, custom aspect_ratio."""
        set_backend("numpy")
        stim = make_test_stimulus(nimages=24, vdim=16, hdim=24, seed=9)
        filters = [
            dict(
                stimulus_fps=20,
                filter_temporal_width=10,
                aspect_ratio=1.0,  # differs from hdim/vdim = 1.5
                centerh=0.5,
                centerv=0.5,
                direction=0.0,
                spatial_freq=0.0,
                spatial_env=float("inf"),
                temporal_freq=0.0,
                temporal_env=float("inf"),
                spatial_phase_offset=0.4,
            ),
            dict(
                stimulus_fps=20,
                filter_temporal_width=10,
                aspect_ratio=1.0,
                centerh=0.25,
                centerv=0.75,
                direction=270.0,
                spatial_freq=6.0,
                spatial_env=0.2,
                temporal_freq=3.0,
                temporal_env=0.25,
                spatial_phase_offset=1.1,
            ),
        ]
        ref = _reference_project_stimulus(stim, filters, dtype="float64")
        pf = core.project_stimulus(stim, filters, dtype="float64")
        batched = core.project_stimulus_batched(stim, filters, dtype="float64", batch_size=1)
        np.testing.assert_allclose(pf, ref, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(batched, ref, atol=1e-11, rtol=1e-11)

    def test_compute_filter_and_spatial_responses_match_oracle(self):
        set_backend("numpy")
        stim = make_test_stimulus(nimages=30, vdim=16, hdim=24, seed=13)
        pkwargs = dict(
            temporal_frequencies=[0, 2],
            spatial_frequencies=[0, 2, 4],
            spatial_directions=[0, 90],
        )
        names, params_mat = core.mk_moten_pyramid_params(
            15, aspect_ratio=24 / 16.0, filter_temporal_width=10, **pkwargs
        )
        filters = [
            {name: params_mat[i, j] for j, name in enumerate(names)}
            for i in range(params_mat.shape[0])
        ]
        ref = _reference_project_stimulus(stim, filters, dtype="float64")
        act = core.compute_filter_responses(
            stim, 15, dozscore=False, dtype="float64", pyramid_parameters=pkwargs
        )
        np.testing.assert_allclose(act, ref, atol=1e-11, rtol=1e-11)

        # Verify compute_spatial_gabor_responses matches dotspatial_frames oracle.
        sp_names, sp_mat = core.mk_moten_pyramid_params(
            1.0,
            filter_temporal_width=1.0,
            aspect_ratio=24 / 16.0,
            temporal_frequencies=[0.0],
            spatial_directions=[0.0],
            spatial_frequencies=[0, 2, 4],
        )
        stim_2d = stim.reshape(30, -1)
        ref_sp = np.zeros((30, sp_mat.shape[0]), dtype=np.float64)
        for i in range(sp_mat.shape[0]):
            pdict = {name: sp_mat[i, j] for j, name in enumerate(sp_names)}
            sg0, sg90, _, _ = _reference_mk_3d_gabor((16, 24), **pdict)
            s, c = _reference_dotspatial_frames(sg0, sg90, stim_2d)
            ref_sp[:, i] = np.sqrt(s ** 2 + c ** 2)
        ref_sp = np.log(ref_sp + 1e-05)

        act_sp = core.compute_spatial_gabor_responses(
            stim, spatial_frequencies=[0, 2, 4], dozscore=False, dtype="float64"
        )
        np.testing.assert_allclose(act_sp, ref_sp, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# 2. Cross-method and parameter invariance
# ---------------------------------------------------------------------------

class TestCrossMethodEquivalence:
    """Test invariance across methods, batch sizes, memory flags, and filter layouts."""

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    def test_per_filter_vs_batched_energy_and_raw(self, backend_name):
        backend = set_backend(backend_name)
        atol, rtol = _tol_for_backend(backend_name, dtype="float64")
        stim = backend.asarray(make_test_stimulus(nimages=40, vdim=16, hdim=24, seed=21))
        pyramid = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)

        pf = backend.to_numpy(pyramid.project_stimulus(stim, dtype="float64"))
        b = backend.to_numpy(pyramid.project_stimulus_batched(stim, dtype="float64"))
        np.testing.assert_allclose(b, pf, atol=atol, rtol=rtol)

        pf_s, pf_c = pyramid.raw_project_stimulus(stim, dtype="float64")
        b_s, b_c = pyramid.raw_project_stimulus_batched(stim, dtype="float64")
        np.testing.assert_allclose(backend.to_numpy(b_s), backend.to_numpy(pf_s), atol=atol, rtol=rtol)
        np.testing.assert_allclose(backend.to_numpy(b_c), backend.to_numpy(pf_c), atol=atol, rtol=rtol)

    @pytest.mark.parametrize("batch_size", [1, 3, 9, 32, 128, 1000])
    @pytest.mark.parametrize("stimulus_batch_size", [None, 1, 4, 11, 25, 100])
    def test_batch_and_stimulus_chunk_invariance(self, batch_size, stimulus_batch_size):
        set_backend("numpy")
        stim = make_test_stimulus(nimages=30, vdim=16, hdim=24, seed=19)
        pyramid = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)

        ref = pyramid.project_stimulus_batched(stim, dtype="float64")
        res = pyramid.project_stimulus_batched(
            stim,
            dtype="float64",
            batch_size=batch_size,
            stimulus_batch_size=stimulus_batch_size,
        )
        np.testing.assert_allclose(res, ref, atol=1e-10, rtol=1e-10)

    @pytest.mark.parametrize("frames_in_cpu", [False, True])
    @pytest.mark.parametrize("responses_in_cpu", [False, True])
    def test_raw_batched_memory_flags(self, frames_in_cpu, responses_in_cpu):
        set_backend("numpy")
        stim = make_test_stimulus(nimages=30, vdim=16, hdim=24, seed=23)
        pyramid = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)

        ref_s, ref_c = pyramid.raw_project_stimulus_batched(stim, dtype="float64")
        res_s, res_c = pyramid.raw_project_stimulus_batched(
            stim,
            dtype="float64",
            batch_size=7,
            stimulus_batch_size=10,
            frames_in_cpu=frames_in_cpu,
            responses_in_cpu=responses_in_cpu,
        )
        if responses_in_cpu:
            assert isinstance(res_s, np.ndarray)
            assert isinstance(res_c, np.ndarray)
        np.testing.assert_allclose(res_s, ref_s, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(res_c, ref_c, atol=1e-10, rtol=1e-10)

    def test_shuffled_duplicate_and_mixed_temporal_width_filters(self):
        set_backend("numpy")
        stim = make_test_stimulus(nimages=30, vdim=16, hdim=24, seed=31)
        pyramid = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)

        rng = np.random.RandomState(0)
        chosen = list(pyramid.filters[:12]) + list(pyramid.filters[:4])  # duplicates
        # Add filters with a different filter_temporal_width and aspect_ratio.
        for f in pyramid.filters[:3]:
            alt = f.copy()
            alt["filter_temporal_width"] = 7
            chosen.append(alt)
            alt_ar = f.copy()
            alt_ar["aspect_ratio"] = 1.1
            chosen.append(alt_ar)
        rng.shuffle(chosen)

        ref = _reference_project_stimulus(stim, chosen, dtype="float64")
        pf = core.project_stimulus(stim, chosen, dtype="float64")
        batched = core.project_stimulus_batched(
            stim, chosen, dtype="float64", batch_size=5, stimulus_batch_size=8
        )
        np.testing.assert_allclose(pf, ref, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(batched, ref, atol=1e-11, rtol=1e-11)

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    def test_unique_temporal_kernels_paired_fallback(self, backend_name):
        """Force n_temp * n_spatial > 2 * n_pairs to exercise correlate1d_paired_valid."""
        backend = set_backend(backend_name)
        atol, rtol = _tol_for_backend(backend_name, dtype="float64")
        stim_np = make_test_stimulus(nimages=32, vdim=16, hdim=24, seed=37)
        stim = backend.asarray(stim_np)

        filters = []
        for idx in range(10):
            filters.append(
                dict(
                    stimulus_fps=24,
                    filter_temporal_width=10,
                    aspect_ratio=1.5,
                    centerh=0.25 + 0.1 * idx,
                    centerv=0.3 + 0.04 * idx,
                    direction=float(idx * 36),
                    spatial_freq=4.0,
                    spatial_env=0.25,
                    temporal_freq=0.5 + 0.37 * idx,  # all unique
                    temporal_env=0.2 + 0.03 * idx,
                    spatial_phase_offset=0.0,
                )
            )

        ref = _reference_project_stimulus(stim_np, filters, dtype="float64")
        pf = backend.to_numpy(core.project_stimulus(stim, filters, dtype="float64"))
        batched = backend.to_numpy(
            core.project_stimulus_batched(
                stim, filters, dtype="float64", batch_size=5, stimulus_batch_size=12
            )
        )
        ref_s, ref_c = _reference_raw_project_stimulus(stim_np, filters, dtype="float64")
        b_s, b_c = core.raw_project_stimulus_batched(
            stim, filters, dtype="float64", batch_size=5, stimulus_batch_size=12
        )

        cross_atol, cross_rtol = _tol_cross_backend(backend_name, dtype="float64")
        tol_a = atol if backend_name == "numpy" else cross_atol
        tol_r = rtol if backend_name == "numpy" else cross_rtol
        np.testing.assert_allclose(pf, ref, atol=tol_a, rtol=tol_r)
        np.testing.assert_allclose(batched, ref, atol=tol_a, rtol=tol_r)
        np.testing.assert_allclose(backend.to_numpy(b_s), ref_s, atol=tol_a, rtol=tol_r)
        np.testing.assert_allclose(backend.to_numpy(b_c), ref_c, atol=tol_a, rtol=tol_r)

    def test_empty_stimulus_empty_filters_and_2d_input(self):
        set_backend("numpy")
        pyramid = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)
        stim_empty = make_test_stimulus(nimages=0, vdim=16, hdim=24)
        stim = make_test_stimulus(nimages=20, vdim=16, hdim=24, seed=41)
        stim_2d = stim.reshape(20, -1)

        assert core.project_stimulus(stim_empty, pyramid.filters).shape == (0, pyramid.nfilters)
        assert core.project_stimulus_batched(stim_empty, pyramid.filters).shape == (0, pyramid.nfilters)
        s0, c0 = core.raw_project_stimulus(stim_empty, pyramid.filters)
        bs0, bc0 = core.raw_project_stimulus_batched(stim_empty, pyramid.filters)
        assert s0.shape == c0.shape == bs0.shape == bc0.shape == (0, pyramid.nfilters)

        assert core.project_stimulus(stim, []).shape == (20, 0)
        assert core.project_stimulus_batched(stim, []).shape == (20, 0)
        s1, c1 = core.raw_project_stimulus(stim, [])
        bs1, bc1 = core.raw_project_stimulus_batched(stim, [])
        assert s1.shape == c1.shape == bs1.shape == bc1.shape == (20, 0)

        res_3d = core.project_stimulus_batched(stim, pyramid.filters, dtype="float64")
        res_2d = core.project_stimulus_batched(
            stim_2d, pyramid.filters, vhsize=(16, 24), dtype="float64"
        )
        np.testing.assert_allclose(res_2d, res_3d, atol=1e-12, rtol=1e-12)

        # Custom quadrature_combination and output_nonlinearity
        custom_quad = lambda s, c: s ** 2 + c ** 2
        custom_nl = lambda x: np.sqrt(x)
        ref_custom = _reference_project_stimulus(
            stim,
            pyramid.filters,
            quadrature_combination=custom_quad,
            output_nonlinearity=custom_nl,
            dtype="float64",
        )
        act_custom = core.project_stimulus_batched(
            stim,
            pyramid.filters,
            quadrature_combination=custom_quad,
            output_nonlinearity=custom_nl,
            dtype="float64",
        )
        np.testing.assert_allclose(act_custom, ref_custom, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# 3. Dtype and precision equivalence
# ---------------------------------------------------------------------------

class TestDtypeEquivalence:
    """Verify float32, float64, and uint8 stimuli work cleanly across backends."""

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    @pytest.mark.parametrize("out_dtype", ["float32", "float64"])
    def test_float32_stimulus(self, backend_name, out_dtype):
        if backend_name == "torch_mps" and out_dtype == "float64":
            pytest.skip("torch_mps does not support float64")

        backend = set_backend(backend_name)
        stim_f64 = make_test_stimulus(nimages=25, vdim=16, hdim=24, seed=55)
        stim_f32_np = stim_f64.astype(np.float32)
        stim_f32 = backend.asarray(stim_f32_np)
        pyramid = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)

        ref = _reference_project_stimulus(stim_f32_np, pyramid.filters, dtype=out_dtype)
        ref_s, ref_c = _reference_raw_project_stimulus(stim_f32_np, pyramid.filters, dtype=out_dtype)

        atol, rtol = _tol_cross_backend(backend_name, dtype="float32" if out_dtype == "float32" else "float64")
        # float32 inputs projected with float32 compute accumulate ~1e-4 rounding vs float64 oracle
        atol = max(atol, 1e-4)
        rtol = max(rtol, 1e-4)

        pf = backend.to_numpy(pyramid.project_stimulus(stim_f32, dtype=out_dtype))
        b = backend.to_numpy(pyramid.project_stimulus_batched(stim_f32, dtype=out_dtype))
        pf_s, pf_c = pyramid.raw_project_stimulus(stim_f32, dtype=out_dtype)
        b_s, b_c = pyramid.raw_project_stimulus_batched(stim_f32, dtype=out_dtype)

        assert str(pf.dtype) == out_dtype
        assert str(b.dtype) == out_dtype
        np.testing.assert_allclose(pf, ref, atol=atol, rtol=rtol)
        np.testing.assert_allclose(b, ref, atol=atol, rtol=rtol)
        np.testing.assert_allclose(backend.to_numpy(pf_s), ref_s, atol=atol, rtol=rtol)
        np.testing.assert_allclose(backend.to_numpy(pf_c), ref_c, atol=atol, rtol=rtol)
        np.testing.assert_allclose(backend.to_numpy(b_s), ref_s, atol=atol, rtol=rtol)
        np.testing.assert_allclose(backend.to_numpy(b_c), ref_c, atol=atol, rtol=rtol)

        # Also check dotspatial_frames and dotdelay_frames with float32 stimulus
        sg0, sg90, tg0, tg90 = core.mk_3d_gabor((16, 24), stimulus_fps=15, spatial_freq=4.0)
        stim_2d_f32 = stim_f32.reshape(25, -1)
        rs, rc = _reference_dotspatial_frames(
            backend.to_numpy(sg0), backend.to_numpy(sg90), stim_f32_np.reshape(25, -1)
        )
        as_, ac_ = core.dotspatial_frames(sg0, sg90, stim_2d_f32)
        np.testing.assert_allclose(backend.to_numpy(as_), rs, atol=atol, rtol=rtol)
        np.testing.assert_allclose(backend.to_numpy(ac_), rc, atol=atol, rtol=rtol)

        rds, rdc = _reference_dotdelay_frames(
            backend.to_numpy(sg0),
            backend.to_numpy(sg90),
            backend.to_numpy(tg0),
            backend.to_numpy(tg90),
            stim_f32_np.reshape(25, -1),
        )
        ads, adc = core.dotdelay_frames(sg0, sg90, tg0, tg90, stim_2d_f32)
        np.testing.assert_allclose(backend.to_numpy(ads), rds, atol=atol, rtol=rtol)
        np.testing.assert_allclose(backend.to_numpy(adc), rdc, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    def test_uint8_stimulus_promoted_safely(self, backend_name):
        backend = set_backend(backend_name)
        rng = np.random.RandomState(77)
        stim_u8_np = rng.randint(0, 255, size=(20, 16, 24), dtype=np.uint8)
        stim_u8 = backend.asarray(stim_u8_np)
        pyramid = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)

        ref = _reference_project_stimulus(stim_u8_np.astype(np.float64), pyramid.filters, dtype="float32")
        res = backend.to_numpy(pyramid.project_stimulus_batched(stim_u8, dtype="float32"))
        atol, rtol = _tol_cross_backend(backend_name, dtype="float32")
        np.testing.assert_allclose(res, ref, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# 4. Cross-backend equivalence (including new primitives)
# ---------------------------------------------------------------------------

class TestCrossBackendEquivalence:
    """Verify new backend primitives and high-level APIs agree across backends."""

    @pytest.mark.parametrize("backend_name", _NONDEFAULT_BACKENDS)
    def test_new_primitives_equivalence(self, backend_name):
        _skip_if_unavailable(backend_name)
        atol, rtol = _tol_cross_backend(backend_name, dtype="float64")

        rng = np.random.RandomState(99)
        sig_np = rng.randn(25, 12)
        ker_np = rng.randn(4, 7)
        pair_ker_np = rng.randn(12, 7)

        set_backend("numpy")
        np_backend = get_backend()
        ref_flip = np_backend.flip(sig_np, axis=-1)
        ref_corr = np_backend.correlate1d_valid(sig_np, ker_np)
        ref_paired = np_backend.correlate1d_paired_valid(sig_np, pair_ker_np)
        ref_lin = np_backend.linspace(0.0, 1.5, 9, endpoint=True, dtype="float32")
        ref_k1 = np_backend.correlate1d_valid(sig_np, ker_np[:, :1])
        ref_pk1 = np_backend.correlate1d_paired_valid(sig_np, pair_ker_np[:, :1])
        ref_hypot = np_backend.hypot(sig_np[:, :4], sig_np[:, 4:8])

        backend = set_backend(backend_name)
        sig_t = backend.ascontiguousarray(sig_np)
        ker_t = backend.ascontiguousarray(ker_np)
        pair_ker_t = backend.ascontiguousarray(pair_ker_np)
        backend.synchronize()

        np.testing.assert_allclose(
            backend.to_numpy(backend.hypot(sig_t[:, :4], sig_t[:, 4:8])),
            ref_hypot,
            atol=atol,
            rtol=rtol,
        )

        np.testing.assert_allclose(
            backend.to_numpy(backend.flip(sig_t, axis=-1)), ref_flip, atol=atol, rtol=rtol
        )
        np.testing.assert_allclose(
            backend.to_numpy(backend.correlate1d_valid(sig_t, ker_t)),
            ref_corr,
            atol=atol,
            rtol=rtol,
        )
        np.testing.assert_allclose(
            backend.to_numpy(backend.correlate1d_paired_valid(sig_t, pair_ker_t)),
            ref_paired,
            atol=atol,
            rtol=rtol,
        )
        np.testing.assert_allclose(
            backend.to_numpy(backend.correlate1d_valid(sig_t, ker_t[:, :1])),
            ref_k1,
            atol=atol,
            rtol=rtol,
        )
        np.testing.assert_allclose(
            backend.to_numpy(backend.correlate1d_paired_valid(sig_t, pair_ker_t[:, :1])),
            ref_pk1,
            atol=atol,
            rtol=rtol,
        )
        lin_t = backend.linspace(0.0, 1.5, 9, endpoint=True, dtype="float32")
        np.testing.assert_allclose(backend.to_numpy(lin_t), ref_lin, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("backend_name", _NONDEFAULT_BACKENDS)
    def test_high_level_pyramids_equivalence(self, backend_name):
        _skip_if_unavailable(backend_name)
        atol, rtol = _tol_cross_backend(backend_name, dtype="float32")
        stim_np = make_test_stimulus(nimages=30, vdim=16, hdim=24, seed=61)

        set_backend("numpy")
        sme_ref = moten.pyramids.StimulusMotionEnergy(
            stim_np,
            stimulus_fps=15,
            temporal_frequencies=[0, 2],
            spatial_frequencies=[0, 2, 4],
            spatial_directions=[0, 90],
        )
        ref_sme = sme_ref.project(dtype="float32")
        ref_sin, ref_cos = sme_ref.view.raw_project_stimulus_batched(stim_np, dtype="float32")
        static_ref = moten.pyramids.StimulusStaticGaborPyramid(
            stim_np, spatial_frequencies=[0, 2, 4], spatial_orientations=(0, 90)
        )
        ref_static = static_ref.project(dtype="float32")

        backend = set_backend(backend_name)
        stim_t = backend.asarray(stim_np)
        sme_t = moten.pyramids.StimulusMotionEnergy(
            stim_t,
            stimulus_fps=15,
            temporal_frequencies=[0, 2],
            spatial_frequencies=[0, 2, 4],
            spatial_directions=[0, 90],
        )
        act_sme = backend.to_numpy(sme_t.project(dtype="float32"))
        act_sin, act_cos = sme_t.view.raw_project_stimulus_batched(stim_t, dtype="float32")
        static_t = moten.pyramids.StimulusStaticGaborPyramid(
            stim_t, spatial_frequencies=[0, 2, 4], spatial_orientations=(0, 90)
        )
        act_static = backend.to_numpy(static_t.project(dtype="float32"))

        np.testing.assert_allclose(act_sme, ref_sme, atol=atol, rtol=rtol)
        np.testing.assert_allclose(backend.to_numpy(act_sin), ref_sin, atol=atol, rtol=rtol)
        np.testing.assert_allclose(backend.to_numpy(act_cos), ref_cos, atol=atol, rtol=rtol)
        np.testing.assert_allclose(act_static, ref_static, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("backend_name", _NONDEFAULT_BACKENDS)
    def test_batched_cross_backend_with_chunking(self, backend_name):
        _skip_if_unavailable(backend_name)
        atol, rtol = _tol_cross_backend(backend_name, dtype="float32")
        stim_np = make_test_stimulus(nimages=40, vdim=24, hdim=32, seed=71)

        set_backend("numpy")
        pyr_np = moten.pyramids.MotionEnergyPyramid(
            stimulus_vhsize=(24, 32),
            stimulus_fps=24,
            temporal_frequencies=[0, 2, 4],
            spatial_frequencies=[0, 4, 8],
            spatial_directions=[0, 45, 90, 180],
        )
        ref = pyr_np.project_stimulus_batched(
            stim_np, batch_size=16, stimulus_batch_size=11, dtype="float32"
        )

        backend = set_backend(backend_name)
        stim_t = backend.asarray(stim_np)
        pyr_t = moten.pyramids.MotionEnergyPyramid(
            stimulus_vhsize=(24, 32),
            stimulus_fps=24,
            temporal_frequencies=[0, 2, 4],
            spatial_frequencies=[0, 4, 8],
            spatial_directions=[0, 45, 90, 180],
        )
        act = backend.to_numpy(
            pyr_t.project_stimulus_batched(
                stim_t, batch_size=16, stimulus_batch_size=11, dtype="float32"
            )
        )
        np.testing.assert_allclose(act, ref, atol=atol, rtol=rtol)
