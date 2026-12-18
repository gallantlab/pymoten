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
    # Non-zero SFs use full range [max_lw=16, min_lw=2]
    assert np.allclose(groups[1].get_linewidths(), 16.0)
    assert np.allclose(groups[2].get_linewidths(), 2.0)


def test_plot_moten_values_all_zeros_and_equal_vlim(small_3tf_pyramid):
    """All-zero features or vmin==vmax should render transparent (alpha=0), not opaque black."""
    zeros = np.zeros(small_3tf_pyramid.nfilters)
    groups = plot_moten_values(zeros, small_3tf_pyramid.parameters)
    for grp in groups:
        cols = grp.get_facecolors() if isinstance(grp, PathCollection) else grp.get_colors()
        assert np.allclose(cols[:, 3], 0.0)

    ones = np.ones(small_3tf_pyramid.nfilters)
    groups_eq = plot_moten_values(ones, small_3tf_pyramid.parameters, vmin=1.0, vmax=1.0)
    for grp in groups_eq:
        cols = grp.get_facecolors() if isinstance(grp, PathCollection) else grp.get_colors()
        assert np.allclose(cols[:, 3], 0.0)


def test_plot_moten_values_third_tf_alpha(small_3tf_pyramid):
    """Ensure the 3rd temporal frequency (blue channel) contributes to alpha."""
    params = small_3tf_pyramid.parameters
    vals = np.zeros(small_3tf_pyramid.nfilters)
    vals[np.isclose(params['temporal_freq'], 4)] = 3.0

    groups = plot_moten_values(vals, params, vmin=-3, vmax=3)
    colors = groups[1].get_colors()
    assert colors.shape[1] == 4
    assert np.allclose(colors[:, 2], 1.0)
    assert np.allclose(colors[:, 3], 1.0)


def test_plot_moten_values_combine_ori_before_normalization(small_3tf_pyramid):
    """combine_ori_fn operates on raw values before clipping/normalization."""
    params = small_3tf_pyramid.parameters
    vals = np.ones(small_3tf_pyramid.nfilters) * 2.0
    # np.sum doubles opposite directions to 4.0; normalizing after combining keeps RGBA in [0, 1]
    groups = plot_moten_values(
        vals, params, vmin=-3, vmax=3, combine_ori_fn=np.sum
    )
    cols = groups[1].get_colors()
    assert np.all((cols >= 0.0) & (cols <= 1.0))

    # For np.mean: opposite directions of +10 and 0 average to +5 (normalized > 0.5),
    # whereas clipping first to [-2, 2] would give mean(1.0, 0.5) = 0.75 instead of clip(5)->1.0.
    vals_mean = np.zeros(small_3tf_pyramid.nfilters)
    tf2_pos = np.isclose(params['temporal_freq'], 2) & (params['direction'] < 180)
    vals_mean[tf2_pos] = 10.0
    groups_mean = plot_moten_values(
        vals_mean, params, vmin=-2, vmax=2, combine_ori_fn=np.mean
    )
    # Raw mean is 5.0, which clips to 1.0 in green channel (index 1)
    assert np.allclose(groups_mean[1].get_colors()[:, 1], 1.0)


@pytest.mark.parametrize('tf_to_show', [0, 2, 4])
@pytest.mark.parametrize('cmap', [None, 'viridis', plt.get_cmap('coolwarm')])
def test_plot_moten_values_single_tf(small_3tf_pyramid, tf_to_show, cmap):
    rng = np.random.RandomState(1)
    vals = rng.randn(small_3tf_pyramid.nfilters)
    groups = plot_moten_values(
        vals, small_3tf_pyramid.parameters,
        vmin=-3, vmax=3, tf_to_show=tf_to_show, cmap=cmap,
    )
    assert len(groups) == 3
    if cmap is not None:
        cm_obj = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
        # Colormap outputs opaque RGBA matching the colormap range
        cols = groups[1].get_colors()
        assert np.allclose(cols[:, 3], 1.0)
        assert not np.allclose(cols[:, :3], 0.0) or np.allclose(cm_obj(0.5)[:3], 0.0)


def test_plot_moten_values_cmap_ignored_warning(small_3tf_pyramid):
    vals = np.zeros(small_3tf_pyramid.nfilters)
    with pytest.warns(UserWarning, match='ignored when plotting more than one'):
        plot_moten_values(vals, small_3tf_pyramid.parameters, cmap='coolwarm')


@pytest.mark.parametrize('sf_to_show,expected_type,expected_lw', [
    (0, PathCollection, None),
    (2, LineCollection, 16.0),
    (4, LineCollection, 2.0),
])
def test_plot_moten_values_single_sf(
    small_3tf_pyramid, sf_to_show, expected_type, expected_lw
):
    rng = np.random.RandomState(2)
    vals = rng.randn(small_3tf_pyramid.nfilters)
    groups = plot_moten_values(
        vals, small_3tf_pyramid.parameters, sf_to_show=sf_to_show
    )
    assert len(groups) == 1
    assert isinstance(groups[0], expected_type)
    if expected_lw is not None:
        assert np.allclose(groups[0].get_linewidths(), expected_lw)


def test_plot_moten_values_sf_and_tf_selection(small_3tf_pyramid):
    params = small_3tf_pyramid.parameters
    vals = np.full(small_3tf_pyramid.nfilters, 3.0)
    groups = plot_moten_values(
        vals, params, vmin=-3, vmax=3,
        sf_to_show=2, tf_to_show=4, cmap='plasma',
    )
    assert len(groups) == 1
    assert isinstance(groups[0], LineCollection)
    expected_rgba = plt.get_cmap('plasma')(1.0)
    assert np.allclose(groups[0].get_colors(), expected_rgba)


def test_plot_moten_values_custom_options_and_update(small_3tf_pyramid):
    rng = np.random.RandomState(4)
    vals1 = rng.randn(small_3tf_pyramid.nfilters)
    vals2 = rng.randn(small_3tf_pyramid.nfilters)

    fig, ax = plt.subplots(figsize=(4, 3))
    orig_fig_alpha = fig.patch.get_alpha()
    lw_dict = {2: 6.5, 4: 3.5}
    groups = plot_moten_values(
        vals1, small_3tf_pyramid.parameters,
        vmin=-2, vmax=2, lw_dict=lw_dict,
        line_scale=0.8, marker_scale=1500,
        ax=ax, is_overlay=True, combine_ori_fn=np.mean,
    )
    # User-supplied figure patch alpha must not be overwritten
    assert fig.patch.get_alpha() == orig_fig_alpha
    assert np.allclose(groups[1].get_linewidths(), 6.5)
    assert np.allclose(groups[2].get_linewidths(), 3.5)

    dots_before = groups[0].get_facecolors().copy()
    lines_before = groups[1].get_colors().copy()

    updated = plot_moten_values(
        vals2, small_3tf_pyramid.parameters,
        vmin=-2, vmax=2, lw_dict=lw_dict,
        ax=ax, is_overlay=True, groups=groups, combine_ori_fn=np.mean,
    )
    assert updated is groups
    assert not np.allclose(dots_before, updated[0].get_facecolors())
    assert not np.allclose(lines_before, updated[1].get_colors())

    # Standalone overlay (ax=None) should make the newly created figure patch transparent
    standalone = plot_moten_values(
        vals1, small_3tf_pyramid.parameters, is_overlay=True
    )
    assert np.isclose(standalone[0].axes.get_figure().patch.get_alpha(), 0.0)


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

    # Missing key in custom lw_dict
    with pytest.raises(KeyError, match='not found in `lw_dict`'):
        plot_moten_values(vals, small_3tf_pyramid.parameters, lw_dict={2: 5.0})

    # Wrong groups length on update
    with pytest.raises(ValueError, match='Expected `groups` of length'):
        plot_moten_values(vals, small_3tf_pyramid.parameters, groups=[])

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

    # Asymmetric orientations (count mismatch)
    pyramid_asym = moten.pyramids.MotionEnergyPyramid(
        stimulus_vhsize=(18, 32),
        stimulus_fps=24,
        temporal_frequencies=[2],
        spatial_frequencies=[2],
        spatial_directions=[0, 90, 180],
    )
    with pytest.raises(ValueError, match='Half of orientations'):
        plot_moten_values(np.zeros(pyramid_asym.nfilters), pyramid_asym.parameters)

    # Mismatched opposite orientations (equal count, but not +180)
    pyramid_mismatch = moten.pyramids.MotionEnergyPyramid(
        stimulus_vhsize=(18, 32),
        stimulus_fps=24,
        temporal_frequencies=[2],
        spatial_frequencies=[2],
        spatial_directions=[0, 90, 225, 270],
    )
    with pytest.raises(ValueError, match='do not match orientations'):
        plot_moten_values(
            np.zeros(pyramid_mismatch.nfilters), pyramid_mismatch.parameters
        )


def test_plot_moten_value_movie_grayscale(small_3tf_pyramid, tmp_path):
    rng = np.random.RandomState(6)
    n_frames = 4
    images = rng.rand(n_frames, 18, 32) * 100.0
    feats = rng.randn(n_frames, small_3tf_pyramid.nfilters)

    anim = plot_moten_value_movie(
        images, feats, small_3tf_pyramid.parameters, vmin=-3, vmax=3
    )
    assert isinstance(anim, animation.FuncAnimation)

    # Verify consecutive frames update both image and line colors
    artists0 = anim._func(0)
    im0 = np.asarray(artists0[0].get_array()).copy()
    cols0 = artists0[2].get_colors().copy()
    artists1 = anim._func(1)
    im1 = np.asarray(artists1[0].get_array()).copy()
    cols1 = artists1[2].get_colors().copy()
    assert not np.allclose(im0, im1)
    assert not np.allclose(cols0, cols1)

    out_gif = tmp_path / 'test_movie.gif'
    anim.save(str(out_gif), writer='pillow')
    assert out_gif.exists() and out_gif.stat().st_size > 0


def test_plot_moten_value_movie_global_vlim_with_explicit_none(small_3tf_pyramid):
    """Explicit vmin=None / vmax=None should still use global scaling across all frames."""
    n_frames = 2
    images = np.zeros((n_frames, 18, 32), dtype=np.uint8)
    feats = np.zeros((n_frames, small_3tf_pyramid.nfilters))
    feats[0, :] = 1.0
    feats[1, :] = 10.0

    anim = plot_moten_value_movie(
        images, feats, small_3tf_pyramid.parameters, vmin=None, vmax=None
    )
    cols0 = anim._func(0)[2].get_colors().copy()
    cols1 = anim._func(1)[2].get_colors().copy()
    # Frame 0 (value 1 out of global max 10) should be weaker than frame 1 (value 10)
    assert np.all(cols0[:, 0] < cols1[:, 0])
    assert np.allclose(cols1[:, 0], 1.0)


def test_plot_moten_value_movie_rgb_and_4d_single_channel(small_3tf_pyramid, tmp_path):
    rng = np.random.RandomState(7)
    n_frames = 3
    images_rgb = rng.randint(0, 256, size=(n_frames, 18, 32, 3), dtype=np.uint8)
    feats = rng.randn(n_frames, small_3tf_pyramid.nfilters)

    anim = plot_moten_value_movie(
        images_rgb, feats, small_3tf_pyramid.parameters,
        tf_to_show=2, cmap='viridis', is_overlay=False,
    )
    assert isinstance(anim, animation.FuncAnimation)
    out_gif = tmp_path / 'test_movie_rgb.gif'
    anim.save(str(out_gif), writer='pillow')
    assert out_gif.exists() and out_gif.stat().st_size > 0

    # 4D single-channel grayscale (T, H, W, 1) should be squeezed to grayscale cleanly
    images_gray4d = rng.rand(n_frames, 18, 32, 1) * 100.0
    anim_gray4d = plot_moten_value_movie(
        images_gray4d, feats, small_3tf_pyramid.parameters
    )
    assert isinstance(anim_gray4d, animation.FuncAnimation)
    assert anim_gray4d._func(0)[0].get_array().ndim == 2


def test_plot_moten_value_movie_errors(small_3tf_pyramid):
    images = np.zeros((4, 18, 32))
    feats = np.zeros((4, small_3tf_pyramid.nfilters))

    with pytest.raises(ValueError, match='Number of frames'):
        plot_moten_value_movie(images, np.zeros((5, small_3tf_pyramid.nfilters)),
                               small_3tf_pyramid.parameters)
    with pytest.raises(ValueError, match='3D or 4D'):
        plot_moten_value_movie(np.zeros((18, 32)), feats, small_3tf_pyramid.parameters)
    with pytest.raises(ValueError, match='2D array'):
        plot_moten_value_movie(images, np.zeros(small_3tf_pyramid.nfilters),
                               small_3tf_pyramid.parameters)
    with pytest.raises(ValueError, match='at least one frame'):
        plot_moten_value_movie(np.zeros((0, 18, 32)),
                               np.zeros((0, small_3tf_pyramid.nfilters)),
                               small_3tf_pyramid.parameters)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='managed internally'):
        plot_moten_value_movie(images, feats, small_3tf_pyramid.parameters, ax=ax)
    with pytest.raises(ValueError, match='managed internally'):
        plot_moten_value_movie(images, feats, small_3tf_pyramid.parameters, groups=[])
