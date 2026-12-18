"""Unit tests for moten.viz lineplot and movie visualizations."""
import matplotlib
matplotlib.use('Agg')

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PathCollection
import numpy as np
import pytest

import moten
from moten.viz import plot_moten_values, plot_moten_value_movie


@pytest.fixture
def small_3tf_pyramid():
    """Small 3-temporal-frequency pyramid matching default structure."""
    return moten.pyramids.MotionEnergyPyramid(
        stimulus_vhsize=(18, 32),
        stimulus_fps=24,
        temporal_frequencies=[0, 2, 4],
        spatial_frequencies=[0, 2, 4],
        spatial_directions=[0, 90, 180, 270],
    )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def test_plot_moten_values_default(small_3tf_pyramid):
    rng = np.random.RandomState(0)
    vals = rng.randn(small_3tf_pyramid.nfilters)
    groups = plot_moten_values(vals, small_3tf_pyramid.parameters)

    # 3 unique spatial frequencies: 0 (PathCollection), 2 and 4 (LineCollection)
    assert len(groups) == 3
    assert isinstance(groups[0], PathCollection)
    assert isinstance(groups[1], LineCollection)
    assert isinstance(groups[2], LineCollection)


def test_plot_moten_values_third_tf_alpha(small_3tf_pyramid):
    """Ensure the 3rd temporal frequency (blue channel) contributes to alpha."""
    params = small_3tf_pyramid.parameters
    # Set all values to 0 (normalized to 0.5 with symmetric vmin/vmax)
    # except the 3rd temporal frequency (4 Hz), set to +3.0 (normalized to 1.0).
    vals = np.zeros(small_3tf_pyramid.nfilters)
    vals[np.isclose(params['temporal_freq'], 4)] = 3.0

    groups = plot_moten_values(vals, params, vmin=-3, vmax=3)
    # Check alpha of the LineCollection for sf=2 (index 1)
    colors = groups[1].get_colors()
    assert colors.shape[1] == 4
    # Blue channel should be 1.0 and alpha should be 1.0 (not 0.0)
    assert np.allclose(colors[:, 2], 1.0)
    assert np.allclose(colors[:, 3], 1.0)


@pytest.mark.parametrize('tf_to_show', [0, 2, 4])
@pytest.mark.parametrize('cmap', [None, 'viridis', plt.get_cmap('coolwarm')])
def test_plot_moten_values_single_tf(small_3tf_pyramid, tf_to_show, cmap):
    rng = np.random.RandomState(1)
    vals = rng.randn(small_3tf_pyramid.nfilters)
    groups = plot_moten_values(
        vals, small_3tf_pyramid.parameters, tf_to_show=tf_to_show, cmap=cmap
    )
    assert len(groups) == 3


@pytest.mark.parametrize('sf_to_show,expected_type', [
    (0, PathCollection),
    (2, LineCollection),
    (4, LineCollection),
])
def test_plot_moten_values_single_sf(small_3tf_pyramid, sf_to_show, expected_type):
    rng = np.random.RandomState(2)
    vals = rng.randn(small_3tf_pyramid.nfilters)
    groups = plot_moten_values(
        vals, small_3tf_pyramid.parameters, sf_to_show=sf_to_show
    )
    assert len(groups) == 1
    assert isinstance(groups[0], expected_type)


def test_plot_moten_values_sf_and_tf_selection(small_3tf_pyramid):
    rng = np.random.RandomState(3)
    vals = rng.randn(small_3tf_pyramid.nfilters)
    groups = plot_moten_values(
        vals, small_3tf_pyramid.parameters,
        sf_to_show=2, tf_to_show=4, cmap='plasma',
    )
    assert len(groups) == 1
    assert isinstance(groups[0], LineCollection)


def test_plot_moten_values_custom_options_and_update(small_3tf_pyramid):
    rng = np.random.RandomState(4)
    vals1 = rng.randn(small_3tf_pyramid.nfilters)
    vals2 = rng.randn(small_3tf_pyramid.nfilters)

    fig, ax = plt.subplots(figsize=(4, 3))
    lw_dict = {0: 1, 2: 6, 4: 3}
    groups = plot_moten_values(
        vals1, small_3tf_pyramid.parameters,
        vmin=-2, vmax=2, lw_dict=lw_dict,
        line_scale=0.8, marker_scale=1500,
        ax=ax, is_overlay=True, combine_ori_fn=np.mean,
    )
    colors_before = groups[1].get_colors().copy()

    updated = plot_moten_values(
        vals2, small_3tf_pyramid.parameters,
        vmin=-2, vmax=2, lw_dict=lw_dict,
        ax=ax, is_overlay=True, groups=groups, combine_ori_fn=np.mean,
    )
    assert updated is groups
    colors_after = updated[1].get_colors()
    assert not np.allclose(colors_before, colors_after)
    assert np.isclose(fig.patch.get_alpha(), 0.0)


def test_plot_moten_values_nonzero_tfs_only():
    pyramid = moten.pyramids.MotionEnergyPyramid(
        stimulus_vhsize=(18, 32),
        stimulus_fps=24,
        temporal_frequencies=[2, 4],
        spatial_frequencies=[2, 4],
        spatial_directions=[0, 90, 180, 270],
    )
    rng = np.random.RandomState(5)
    vals = rng.randn(pyramid.nfilters)
    groups = plot_moten_values(vals, pyramid.parameters, vmin=-2, vmax=2)
    assert len(groups) == 2


def test_plot_moten_values_errors(small_3tf_pyramid):
    vals = np.zeros(small_3tf_pyramid.nfilters)

    # Wrong length / shape
    with pytest.raises(ValueError, match='1D array'):
        plot_moten_values(vals[:-1], small_3tf_pyramid.parameters)
    with pytest.raises(ValueError, match='1D array'):
        plot_moten_values(vals[None, :], small_3tf_pyramid.parameters)

    # No matching filters
    with pytest.raises(ValueError, match='No filters match'):
        plot_moten_values(vals, small_3tf_pyramid.parameters, sf_to_show=999)
    with pytest.raises(ValueError, match='No filters match'):
        plot_moten_values(vals, small_3tf_pyramid.parameters, tf_to_show=999)

    # More than 3 temporal frequencies
    pyramid_4tf = moten.pyramids.MotionEnergyPyramid(
        stimulus_vhsize=(18, 32),
        stimulus_fps=24,
        temporal_frequencies=[0, 1, 2, 4],
        spatial_frequencies=[2],
        spatial_directions=[0, 90, 180, 270],
    )
    with pytest.raises(ValueError, match='more than 3 temporal frequencies'):
        plot_moten_values(np.zeros(pyramid_4tf.nfilters), pyramid_4tf.parameters)

    # Asymmetric orientations (>180 not matching <180)
    pyramid_asym = moten.pyramids.MotionEnergyPyramid(
        stimulus_vhsize=(18, 32),
        stimulus_fps=24,
        temporal_frequencies=[2],
        spatial_frequencies=[2],
        spatial_directions=[0, 90, 180],
    )
    with pytest.raises(ValueError, match='Assumptions not met'):
        plot_moten_values(np.zeros(pyramid_asym.nfilters), pyramid_asym.parameters)


def test_plot_moten_value_movie_grayscale(small_3tf_pyramid, tmp_path):
    rng = np.random.RandomState(6)
    n_frames = 4
    images = rng.rand(n_frames, 18, 32) * 100.0
    feats = rng.randn(n_frames, small_3tf_pyramid.nfilters)

    anim = plot_moten_value_movie(
        images, feats, small_3tf_pyramid.parameters, vmin=-3, vmax=3
    )
    assert isinstance(anim, animation.FuncAnimation)

    # Render frames into a real video file using ffmpeg or pillow
    out_gif = tmp_path / 'test_movie.gif'
    anim.save(str(out_gif), writer='pillow')
    assert out_gif.exists() and out_gif.stat().st_size > 0


def test_plot_moten_value_movie_rgb_and_default_vlim(small_3tf_pyramid, tmp_path):
    rng = np.random.RandomState(7)
    n_frames = 3
    images = rng.rand(n_frames, 18, 32, 3)
    feats = rng.randn(n_frames, small_3tf_pyramid.nfilters)

    anim = plot_moten_value_movie(
        images, feats, small_3tf_pyramid.parameters,
        tf_to_show=2, cmap='viridis',
    )
    assert isinstance(anim, animation.FuncAnimation)
    out_gif = tmp_path / 'test_movie_rgb.gif'
    anim.save(str(out_gif), writer='pillow')
    assert out_gif.exists() and out_gif.stat().st_size > 0


def test_plot_moten_value_movie_frame_mismatch(small_3tf_pyramid):
    images = np.zeros((4, 18, 32))
    feats = np.zeros((5, small_3tf_pyramid.nfilters))
    with pytest.raises(ValueError, match='Number of frames'):
        plot_moten_value_movie(images, feats, small_3tf_pyramid.parameters)
