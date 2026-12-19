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
    return 1e-10, 1e-10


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

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    @pytest.mark.parametrize("frames_in_cpu", [False, True])
    @pytest.mark.parametrize("responses_in_cpu", [False, True])
    def test_raw_batched_memory_flags(self, backend_name, frames_in_cpu, responses_in_cpu):
        backend = set_backend(backend_name)
        atol, rtol = _tol_for_backend(backend_name, dtype="float64")
        stim_np = make_test_stimulus(nimages=30, vdim=16, hdim=24, seed=23)
        stim = stim_np if frames_in_cpu else backend.asarray(stim_np)
        pyramid = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)

        ref_s, ref_c = pyramid.raw_project_stimulus_batched(
            backend.asarray(stim_np), dtype="float64"
        )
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
        np.testing.assert_allclose(
            backend.to_numpy(res_s), backend.to_numpy(ref_s), atol=atol, rtol=rtol
        )
        np.testing.assert_allclose(
            backend.to_numpy(res_c), backend.to_numpy(ref_c), atol=atol, rtol=rtol
        )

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


# ---------------------------------------------------------------------------
# 5. Adversarial regression tests & previous blind spots
# ---------------------------------------------------------------------------

class TestAdversarialRegressions:
    """Regression tests covering edge cases surfaced by adversarial review."""

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    @pytest.mark.parametrize("spatial_env", [0.0, 1e-20, 1e-160])
    def test_zero_and_tiny_spatial_env_no_nan(self, backend_name, spatial_env):
        """[C1] Zero or subnormal spatial_env must not poison output with NaNs."""
        if backend_name == "torch_mps" and spatial_env == 1e-160:
            pytest.skip("torch_mps operates in float32 only")
        backend = set_backend(backend_name)
        stim_dtype = np.float32 if spatial_env == 1e-20 else np.float64
        out_dtype = "float32" if stim_dtype == np.float32 else "float64"
        stim_np = np.ones((10, 5, 5), dtype=stim_dtype)
        stim = backend.asarray(stim_np)
        filters = [
            dict(
                stimulus_fps=15,
                filter_temporal_width=5,
                centerv=0.5,
                centerh=0.5,
                spatial_env=spatial_env,
                spatial_freq=2.0,
                temporal_freq=2.0,
            )
        ]

        ref = _reference_project_stimulus(stim_np, filters, dtype=out_dtype)
        pf = backend.to_numpy(core.project_stimulus(stim, filters, dtype=out_dtype))
        batched = backend.to_numpy(
            core.project_stimulus_batched(stim, filters, dtype=out_dtype)
        )
        assert not np.isnan(pf).any()
        assert not np.isnan(batched).any()
        atol, rtol = _tol_cross_backend(backend_name, dtype=out_dtype)
        np.testing.assert_allclose(pf, ref, atol=atol, rtol=rtol)
        np.testing.assert_allclose(batched, ref, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    @pytest.mark.parametrize("temporal_env", [0.0, 1e-20])
    def test_zero_and_tiny_temporal_env_matches_oracle(self, backend_name, temporal_env):
        """[C1] Zero or tiny temporal_env matches the reference oracle."""
        backend = set_backend(backend_name)
        stim_dtype = np.float32 if temporal_env == 1e-20 else np.float64
        out_dtype = "float32" if stim_dtype == np.float32 else "float64"
        stim_np = np.ones((10, 8, 8), dtype=stim_dtype)
        stim = backend.asarray(stim_np)
        # T=10 places dt[5] == 0.5 exactly so dt_centered == 0.0 hits 0/0 if unguarded.
        filters = [
            dict(
                stimulus_fps=15,
                filter_temporal_width=10,
                spatial_freq=2.0,
                spatial_env=0.3,
                temporal_freq=2.0,
                temporal_env=temporal_env,
            )
        ]
        ref = _reference_project_stimulus(stim_np, filters, dtype=out_dtype)
        act = backend.to_numpy(core.project_stimulus_batched(stim, filters, dtype=out_dtype))
        if temporal_env == 0.0:
            # Frames 1..9 touch dt == 0.5 (NaN in both oracle and GEMM); frame 0
            # also sees NaN in padded GEMM convolution because 0.0 * NaN == NaN.
            assert np.isnan(act).all()
            np.testing.assert_array_equal(np.isnan(act[1:]), np.isnan(ref[1:]))
        else:
            assert not np.isnan(act).any()
            atol, rtol = _tol_cross_backend(backend_name, dtype=out_dtype)
            np.testing.assert_allclose(act, ref, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    @pytest.mark.parametrize("ftw", ["auto", 0])
    def test_zero_temporal_width_and_empty_linspace(self, backend_name, ftw):
        """[C2] stimulus_fps=1 with auto/zero filter_temporal_width returns zeros."""
        backend = set_backend(backend_name)
        empty_lin = backend.linspace(0, 1, 0, endpoint=False)
        assert empty_lin.shape == (0,)

        stim_np = np.ones((10, 8, 8), dtype=np.float64)
        stim = backend.asarray(stim_np)
        filters = [
            dict(
                stimulus_fps=1,
                filter_temporal_width=ftw,
                spatial_freq=2.0,
                temporal_freq=0.0,
            )
        ]
        expected_energy = np.full((10, 1), np.log(1e-05))
        pf = backend.to_numpy(core.project_stimulus(stim, filters, dtype="float64"))
        batched = backend.to_numpy(
            core.project_stimulus_batched(stim, filters, dtype="float64")
        )
        pf_s, pf_c = core.raw_project_stimulus(stim, filters, dtype="float64")
        b_s, b_c = core.raw_project_stimulus_batched(stim, filters, dtype="float64")
        sg0, sg90, tg0, tg90 = core.mk_3d_gabor((8, 8), stimulus_fps=1, filter_temporal_width=ftw)
        ds, dc = core.dotdelay_frames(sg0, sg90, tg0, tg90, stim.reshape(10, -1))

        atol, rtol = _tol_cross_backend(backend_name, dtype="float64")
        np.testing.assert_allclose(pf, expected_energy, atol=atol, rtol=rtol)
        np.testing.assert_allclose(batched, expected_energy, atol=atol, rtol=rtol)
        np.testing.assert_allclose(backend.to_numpy(pf_s), 0.0, atol=atol)
        np.testing.assert_allclose(backend.to_numpy(pf_c), 0.0, atol=atol)
        np.testing.assert_allclose(backend.to_numpy(b_s), 0.0, atol=atol)
        np.testing.assert_allclose(backend.to_numpy(b_c), 0.0, atol=atol)
        np.testing.assert_allclose(backend.to_numpy(ds), 0.0, atol=atol)
        np.testing.assert_allclose(backend.to_numpy(dc), 0.0, atol=atol)

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    def test_negative_stride_fortran_readonly_and_memmap_stimuli(self, backend_name, tmp_path):
        """[C4] & [M4] Non-standard NumPy layouts and disk-backed memmaps work cleanly."""
        backend = set_backend(backend_name)
        atol, rtol = _tol_cross_backend(backend_name, dtype="float32")
        big = make_test_stimulus(nimages=40, vdim=20, hdim=30, seed=101)
        pyramid = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)

        variants = [
            big[:20][::-1, :16, :24],                # negative time stride
            big[:20, :16, :24][:, ::-1, :],          # negative vertical stride
            big[:20, :16, :24][:, :, ::-1],          # negative horizontal stride
            np.asfortranarray(big[:20, :16, :24]),   # Fortran order
            big[::2, 2:18, 3:27],                    # strided crop
        ]
        ro = big[:20, :16, :24].copy()
        ro.flags.writeable = False
        variants.append(ro)

        mm_path = tmp_path / "stim.dat"
        mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(20, 16, 24))
        mm[:] = big[:20, :16, :24].astype(np.float32)
        mm.flush()
        mm_ro = np.memmap(mm_path, dtype=np.float32, mode="r", shape=(20, 16, 24))

        for arr in variants:
            ref = _reference_project_stimulus(arr, pyramid.filters, dtype="float32")
            act = backend.to_numpy(
                pyramid.project_stimulus_batched(arr, dtype="float32", batch_size=8, stimulus_batch_size=7)
            )
            np.testing.assert_allclose(act, ref, atol=atol, rtol=rtol)

        ref_mm = _reference_project_stimulus(np.asarray(mm_ro), pyramid.filters, dtype="float32")
        act_mm = backend.to_numpy(
            pyramid.project_stimulus_batched(
                mm_ro, dtype="float32", batch_size=8, stimulus_batch_size=7, frames_in_cpu=True
            )
        )
        np.testing.assert_allclose(act_mm, ref_mm, atol=max(atol, 1e-4), rtol=max(rtol, 1e-4))

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    def test_nonfinite_params_and_masklimit_do_not_crash(self, backend_name):
        """[M1] Non-finite center/envelope/masklimit values never raise floor/round errors."""
        backend = set_backend(backend_name)
        stim = backend.asarray(make_test_stimulus(nimages=10, vdim=8, hdim=12, seed=17))
        nonfinite_filters = [
            dict(stimulus_fps=15, filter_temporal_width=5, centerh=float("inf")),
            dict(stimulus_fps=15, filter_temporal_width=5, centerh=float("nan")),
            dict(stimulus_fps=15, filter_temporal_width=5, spatial_env=float("nan")),
            dict(
                stimulus_fps=15,
                filter_temporal_width=5,
                spatial_env=float("inf"),
                centerh=float("inf"),
            ),
        ]
        res = backend.to_numpy(core.project_stimulus_batched(stim, nonfinite_filters))
        assert res.shape == (10, 4)

        valid_filter = [dict(stimulus_fps=15, filter_temporal_width=5, spatial_freq=4.0)]
        for ml in [float("nan"), float("inf"), float("-inf")]:
            out = backend.to_numpy(
                core.project_stimulus_batched(stim, valid_filter, masklimit=ml)
            )
            assert out.shape == (10, 1)

    def test_masklimit_sqrt2_float32_matches_dotspatial(self):
        """[M2] float32 rounding near pi/4 must not be dropped at masklimit=sqrt(2)."""
        set_backend("numpy")
        # Construct a 1-D grid whose phase hits near pi/4 in float32.
        stim = np.ones((6, 17, 17), dtype=np.float32)
        pdict = dict(
            stimulus_fps=15,
            filter_temporal_width=5,
            aspect_ratio=1.0,
            centerh=0.5,
            centerv=0.5,
            direction=0.0,
            spatial_freq=1.0,
            spatial_env=10.0,
            temporal_freq=0.0,
            temporal_env=float("inf"),
            spatial_phase_offset=0.78516185,
        )
        sg0, sg90, tg0, tg90 = core.mk_3d_gabor((17, 17), **pdict, dtype="float32")
        ml = math.sqrt(2.0)
        ref_s, ref_c = core.dotdelay_frames(
            sg0, sg90, tg0, tg90, stim.reshape(6, -1), masklimit=ml
        )
        b_s, b_c = core.raw_project_stimulus_batched(
            stim, [pdict], dtype="float32", masklimit=ml
        )
        np.testing.assert_allclose(b_s[:, 0], ref_s, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(b_c[:, 0], ref_c, atol=1e-5, rtol=1e-5)

    def test_mk_3d_gabor_batched_mixed_aspect_and_validation(self):
        """[M3] Mixed aspect_ratio matches per-filter; mismatches raise ValueError."""
        set_backend("numpy")
        f_a = dict(stimulus_fps=24, filter_temporal_width=10, aspect_ratio=1.0, spatial_freq=4.0)
        f_b = dict(stimulus_fps=24, filter_temporal_width=10, aspect_ratio=2.0, spatial_freq=4.0)
        sg_s, sg_c, tg_s, tg_c = core.mk_3d_gabor_batched((16, 24), [f_a, f_b])
        for i, f in enumerate([f_a, f_b]):
            rs, rc, rts, rtc = core.mk_3d_gabor((16, 24), **f)
            np.testing.assert_allclose(sg_s[i], rs.ravel(), atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(sg_c[i], rc.ravel(), atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(tg_s[i], rts, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(tg_c[i], rtc, atol=1e-12, rtol=1e-12)

        es, ec, ets, etc = core.mk_3d_gabor_batched((16, 24), [])
        assert es.shape == ec.shape == (0, 16 * 24)
        assert ets.shape == etc.shape == (0, 0)

        with pytest.raises(ValueError, match="filter_temporal_width"):
            f_bad = dict(f_a, filter_temporal_width=8)
            core.mk_3d_gabor_batched((16, 24), [f_a, f_bad])
        with pytest.raises(ValueError, match="stimulus_fps"):
            f_bad = dict(f_a, stimulus_fps=12)
            core.mk_3d_gabor_batched((16, 24), [f_a, f_bad])

    def test_custom_1d_nonlinearity_and_none_nonlinearity(self):
        """[M3] 1-D callables work in project_stimulus; None works in batched too."""
        set_backend("numpy")
        stim = make_test_stimulus(nimages=20, vdim=16, hdim=24, seed=11)
        pyr = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)
        filters = pyr.filters[:6]

        conv_nl = lambda x: np.convolve(x, [0.5, 0.5], mode="same")
        ref_conv = _reference_project_stimulus(
            stim, filters, output_nonlinearity=conv_nl, dtype="float64"
        )
        act_conv = pyr.project_stimulus(
            stim, filters=filters, output_nonlinearity=conv_nl, dtype="float64"
        )
        np.testing.assert_allclose(act_conv, ref_conv, atol=1e-11, rtol=1e-11)

        norm_nl = lambda x: x / np.linalg.norm(x)
        ref_norm = _reference_project_stimulus(
            stim, filters, output_nonlinearity=norm_nl, dtype="float64"
        )
        act_norm = pyr.project_stimulus(
            stim, filters=filters, output_nonlinearity=norm_nl, dtype="float64"
        )
        np.testing.assert_allclose(act_norm, ref_norm, atol=1e-11, rtol=1e-11)

        # output_nonlinearity=None must work identically in both APIs.
        pf_none = pyr.project_stimulus(
            stim, filters=filters, output_nonlinearity=None, dtype="float64"
        )
        b_none = pyr.project_stimulus_batched(
            stim, filters=filters, output_nonlinearity=None, dtype="float64"
        )
        np.testing.assert_allclose(b_none, pf_none, atol=1e-11, rtol=1e-11)

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    @pytest.mark.parametrize("dtype_arg,expected", [(float, "float64"), ("f4", "float32"), ("f8", "float64")])
    def test_builtin_and_shorthand_dtypes(self, backend_name, dtype_arg, expected):
        """[M3] Python builtin float and NumPy shorthand dtypes ('f4', 'f8') work."""
        if backend_name == "torch_mps" and expected == "float64":
            pytest.skip("torch_mps does not support float64")
        backend = set_backend(backend_name)
        stim = backend.asarray(make_test_stimulus(nimages=12, vdim=16, hdim=24, seed=29))
        pyr = moten.pyramids.MotionEnergyPyramid(**SMALL_PYRAMID_KWARGS)
        out = backend.to_numpy(pyr.project_stimulus_batched(stim, dtype=dtype_arg))
        assert str(out.dtype) == expected

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    def test_mixed_gabor_dtypes_and_backend_helpers(self, backend_name):
        """[M3] & [M5] Mixed float32/float64 gabors, zeros_like(np_arr), and where()."""
        backend = set_backend(backend_name)
        stim_np = make_test_stimulus(nimages=10, vdim=16, hdim=24, seed=43)
        stim32 = backend.asarray(stim_np.astype(np.float32))
        sg_s32, sg_c32, _, _ = core.mk_3d_gabor((16, 24), 15, dtype="float32")
        sg_s64, sg_c64, _, _ = core.mk_3d_gabor((16, 24), 15, dtype="float64")
        s_out, c_out = core.dotspatial_frames(sg_s32, sg_c64, stim32.reshape(10, -1))
        if backend_name != "torch_mps":
            assert str(s_out.dtype).endswith("float64")
            assert str(c_out.dtype).endswith("float64")

        # NumPy 2.x arrays have .device == 'cpu'; zeros_like must still work on torch*.
        np_arr = np.ones((2, 3), dtype=np.float32)
        z = backend.zeros_like(np_arr, shape=(3, 2))
        assert z.shape == (3, 2)
        np.testing.assert_array_equal(backend.to_numpy(z), 0.0)

        cond = backend.asarray([[True, False], [False, True]])
        assert backend.to_numpy(cond).dtype == np.bool_
        ints = backend.asarray([1, 2, 3])
        assert backend.to_numpy(ints).dtype.kind in ("i", "u")
        a = backend.asarray([[1.0, 2.0], [3.0, 4.0]])
        b = backend.asarray([[0.0, 0.0], [0.0, 0.0]])
        w = backend.to_numpy(backend.where(cond, a, b))
        np.testing.assert_array_equal(w, [[1.0, 0.0], [0.0, 4.0]])

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    def test_correlate1d_multi_chunk_paths(self, backend_name):
        """[L3] Exercise chunked loops (n_valid > _CORR_CHUNK_ELEMENTS // (n_sig*T))."""
        rng = np.random.RandomState(123)
        n_valid, n_sig, n_k, T = 200, 256, 3, 16
        # n_valid=200 > chunk_frames = 524288 // (256 * 16) = 128 -> forces 2 chunks.
        sig_np = rng.randn(n_valid + T - 1, n_sig)
        ker_np = rng.randn(n_k, T)
        pair_ker_np = rng.randn(n_sig, T)

        ref_corr = np.empty((n_valid, n_k, n_sig), dtype=np.float64)
        ref_paired = np.empty((n_valid, n_sig), dtype=np.float64)
        for t in range(n_valid):
            window = sig_np[t:t + T]  # (T, n_sig)
            ref_corr[t] = ker_np @ window
            ref_paired[t] = (window.T * pair_ker_np).sum(axis=1)

        backend = set_backend(backend_name)
        atol, rtol = _tol_cross_backend(backend_name, dtype="float64")
        sig_b = backend.ascontiguousarray(sig_np)
        ker_b = backend.ascontiguousarray(ker_np)
        pair_ker_b = backend.ascontiguousarray(pair_ker_np)

        act_corr = backend.to_numpy(backend.correlate1d_valid(sig_b, ker_b))
        act_paired = backend.to_numpy(backend.correlate1d_paired_valid(sig_b, pair_ker_b))
        np.testing.assert_allclose(act_corr, ref_corr, atol=atol, rtol=rtol)
        np.testing.assert_allclose(act_paired, ref_paired, atol=atol, rtol=rtol)

    def test_generate_3dgabor_array_and_dozscore(self):
        """[L1] & [L3] generate_3dgabor_array works; dozscore=True runs on both APIs."""
        set_backend("numpy")
        arr = core.generate_3dgabor_array(vhsize=(12, 16), stimulus_fps=15, phase_offset=0.5)
        assert arr.shape == (12, 16, 10)

        stim = make_test_stimulus(nimages=20, vdim=16, hdim=24, seed=88)
        z_sp = core.compute_spatial_gabor_responses(
            stim, spatial_frequencies=[0, 2], dozscore=True, dtype="float64"
        )
        z_f = core.compute_filter_responses(
            stim,
            15,
            dozscore=True,
            dtype="float64",
            pyramid_parameters=dict(
                temporal_frequencies=[0, 2],
                spatial_frequencies=[0, 2],
                spatial_directions=[0, 90],
            ),
        )
        np.testing.assert_allclose(z_sp.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(z_f.mean(axis=0), 0.0, atol=1e-10)

    @pytest.mark.parametrize("backend_name", AVAILABLE_BACKENDS)
    def test_high_res_cielab_micro_batch_below_cap(self, backend_name):
        """[L3] Exercise 144x256 CIE-LAB [0, 100] range where low-memory batch < 8."""
        backend = set_backend(backend_name)
        rng = np.random.RandomState(202)
        stim_np = rng.uniform(0.0, 100.0, size=(12, 144, 256)).astype(np.float64)
        stim = backend.asarray(stim_np)
        pyr = moten.pyramids.MotionEnergyPyramid(
            stimulus_vhsize=(144, 256),
            stimulus_fps=24,
            temporal_frequencies=[0, 2],
            spatial_frequencies=[0, 4, 8],
            spatial_directions=[0, 90],
        )
        # Verify against a small representative subset including high and low scales.
        subset = pyr.filters[::15]
        ref = _reference_project_stimulus(stim_np, subset, dtype="float64")
        pf = backend.to_numpy(pyr.project_stimulus(stim, filters=subset, dtype="float64"))
        batched = backend.to_numpy(
            pyr.project_stimulus_batched(stim, filters=subset, dtype="float64", batch_size=64)
        )
        atol, rtol = _tol_cross_backend(backend_name, dtype="float64")
        np.testing.assert_allclose(pf, ref, atol=atol, rtol=rtol)
        np.testing.assert_allclose(batched, ref, atol=atol, rtol=rtol)

