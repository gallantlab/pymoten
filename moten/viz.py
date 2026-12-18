'''
'''
# Anwar O. Nunez-Elizalde (Apr, 2020)
#
# Updates:
#
#
#
import numpy as np

from moten.core import (mk_spatiotemporal_gabor,
                        generate_3dgabor_array,
                        dotspatial_frames,
                        dotdelay_frames,
                        mk_3d_gabor,
                        )

def plot_3dgabor(vhsize=(576, 1024),
                 gabor_params_dict={},
                 background=None,
                 title=None,
                 speed=1.0, time_padding=False):
    '''Show an animation of the 3D Gabor

    Parameters
    ----------

    '''
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    # get the 3D gabor as an array
    spatiotemporal_gabor_components = mk_3d_gabor(vhsize,
                                                  **gabor_params_dict)

    gabor_video = mk_spatiotemporal_gabor(*spatiotemporal_gabor_components)
    assert gabor_video.min() >= -1 and gabor_video.max() <= 1

    ## TODO: wrap plot_3dgabor_array
    # generate individual frames
    fps = gabor_params_dict['stimulus_fps']
    nframes = gabor_video.shape[-1]
    fig, ax = plt.subplots()
    images = []
    for frameidx in range(nframes):
        if background is None:
            image_view = gabor_video[..., frameidx]

        else:
            gmask = np.abs(gabor_video[...,frameidx]) > 0.01
            image_view = background[frameidx].copy()
            image_view[gmask] *= gabor_video[...,frameidx][gmask]

        im = ax.imshow(image_view, vmin=-1, vmax=1,
                       cmap='coolwarm' if background is None else 'Greys')
        framenum = ax.text(0,0,'frame #%04i/%04i (fps=%i)'%(frameidx+1, nframes, fps))
        images.append([framenum, im])


    # create animation
    repeat_delay = 1000*(fps - np.mod(nframes, fps))/fps if time_padding else 0.0
    ani = animation.ArtistAnimation(fig, images,
                                    interval=(1000*(1./fps))*speed,
                                    blit=False,
                                    repeat=True,
                                    repeat_delay=repeat_delay)
    fig.suptitle(title)
    return ani


def plot_3dgabor_array(gabor_video,
                       fps=24, aspect_ratio=1.0, title=None,
                       background=False,
                       speed=1.0, time_padding=False):
    '''
    '''
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    # generate individual frames
    nframes = gabor_video.shape[-1]
    fig, ax = plt.subplots()
    images = []
    for frameidx in range(nframes):
        if background is None:
            gabor_view = gabor_video[..., frameidx]
        else:
            gabor_view = background[frameidx]*gabor_video[...,frameidx]

        im = ax.imshow(gabor_view, vmin=-1, vmax=1, cmap='coolwarm')
        framenum = ax.text(0,0,'frame #%04i/%04i (fps=%i)'%(frameidx+1, nframes, fps))
        images.append([framenum, im])


    # create animation
    repeat_delay = 1000*(fps - np.mod(nframes, fps))/fps if time_padding else 0.0
    ani = animation.ArtistAnimation(fig, images,
                                    interval=(1000*(1./fps))*speed,
                                    blit=False,
                                    repeat=True,
                                    repeat_delay=repeat_delay)
    fig.suptitle(title)
    return ani


def _combine_opposite_orientations(values, oris, oris_big, combine_ori_fn):
    '''Combine values for filters with opposite motion directions (180 deg apart).'''
    if np.any(oris_big):
        frac_gt_180 = np.mean(oris_big)
        if not np.isclose(frac_gt_180, 0.5):
            raise ValueError(
                'Assumptions not met! Half of orientations are not 180 + other half!'
            )
        o1 = oris[~oris_big]
        o2 = oris[oris_big]
        if not np.allclose(o1 + 180, o2):
            raise ValueError(
                'Assumptions not met! Orientations >= 180 do not match '
                'orientations < 180 + 180!'
            )
        combined_data = np.vstack([values[oris_big], values[~oris_big]])
        return combine_ori_fn(combined_data, axis=0)
    return values.copy()


def plot_moten_values(feature_values, params, vmin=None, vmax=None, cmap=None,
                      marker_scale=2000, line_scale=1, lw_dict=None,
                      ax=None, figsize=None, is_overlay=False,
                      bg_col=(.11, .11, .11), bg_alpha=0.1,
                      groups=None, combine_ori_fn=np.max,
                      tf_to_show=None, sf_to_show=None):
    '''Display short lines at location/orientation/scale of Gabor wavelet channels.

    A simplified visualization of Gabor motion energy features. Each color represents
    a different temporal frequency (originally, r = 0 hz, g = 2 hz, b = 4 hz). For
    other motion energy filters, different visualizations will be needed.

    Parameters
    ----------
    feature_values : 1D array
        One value for each Gabor wavelet channel to plot.
    params : dict
        Parameters used to compute the motion energy features;
        easiest to use ``pyramid.parameters`` used to compute features.
    vmin : scalar, optional
        Minimum value for color mapping. If None, defaults to
        ``-max(abs(feature_values))``. In multi-temporal-frequency RGB mode,
        line opacity is proportional to deviation from the midpoint ``0.5``
        after normalization, which assumes symmetric ``vmin`` / ``vmax``
        around zero.
    vmax : scalar, optional
        Maximum value for color mapping. If None, defaults to
        ``+max(abs(feature_values))``.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap (for plots of single temporal frequencies only).
    marker_scale : scalar, optional
        Scaling from spatial envelope for size of dots (sf=0 filters).
    line_scale : scalar, optional
        Scaling from spatial envelope for length of lines.
    lw_dict : dict, optional
        Dict mapping each non-zero spatial frequency to line width.
        Defaults to thicker lines for lower spatial frequencies,
        but results of defaults are not optimal for all plot sizes.
    ax : matplotlib.axes.Axes, optional
        Axis into which to plot. If None, new figure and axis are created.
    figsize : tuple, optional
        Figure size passed to matplotlib figure creation.
    is_overlay : bool, optional
        Whether plot is meant as an overlay for an image or movie frame.
        When True, the axes patch uses ``bg_alpha`` (and if a new figure
        was created, the figure patch is made transparent).
    bg_col : tuple, optional
        Axes background color.
    bg_alpha : scalar, optional
        Axes background alpha when ``is_overlay=True``.
    groups : list of matplotlib artists, optional
        Used for animations. If passed in, function updates colors
        in a list of matplotlib artists rather than creating new lines.
    combine_ori_fn : callable, optional
        Function to combine raw values that would occupy the same line
        (i.e. motion in opposite directions, 180 degrees apart) prior to
        color normalization.
    tf_to_show : scalar, optional
        Value for which temporal frequency to show, if only one temporal
        frequency is desired. Must match one of the temporal frequencies
        of the filters.
    sf_to_show : scalar, optional
        Same as ``tf_to_show``, but for spatial frequencies. Both of these
        selection criteria can be applied simultaneously to show
        e.g. only values of high spatial and temporal frequency Gabors.

    Returns
    -------
    groups : list of matplotlib artists
        List of matplotlib ``PathCollection`` and ``LineCollection`` artists
        created (or updated) for each spatial frequency.

    Notes
    -----
    As they are currently computed, Gabor wavelets are not normalized across
    different scales and spatial frequencies. This means that large /
    low-frequency Gabor wavelets computed from an image generally have much
    larger values than small / high-frequency Gabor wavelets. Thus, for
    purposes of visualizing Gabor wavelets of different scales computed for
    the same image, it is currently a good idea to normalize the values in
    different channels in some way. For example, you can take the Z score
    across time and clip outliers (say, > 4.5).
    '''
    import warnings
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from matplotlib.collections import LineCollection

    # Handle inputs
    feature_values = np.asarray(feature_values, dtype=float)
    if feature_values.ndim != 1 or len(feature_values) != len(params['centerh']):
        raise ValueError(
            f'feature_values must be a 1D array of length {len(params["centerh"])}, '
            f'got shape {feature_values.shape}.'
        )

    update = groups is not None
    if not update:
        groups = []

    if vmin is None or vmax is None:
        finite_abs = np.abs(feature_values[np.isfinite(feature_values)])
        gmax = float(np.max(finite_abs)) if finite_abs.size > 0 else 0.0
        if vmin is None:
            vmin = -gmax
        if vmax is None:
            vmax = gmax

    if vmin == vmax:
        def _normalize(vals):
            return np.full(np.shape(vals), 0.5, dtype=float)
    else:
        cnorm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)

        def _normalize(vals):
            return np.asarray(cnorm(vals), dtype=float)

    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)

    # Simpler parameters
    xs = params['centerh']
    ys = params['centerv']
    tfs = params['temporal_freq']
    sfs = params['spatial_freq']
    oris = params['direction']
    all_nonzero_sfs = np.unique(sfs[~np.isclose(sfs, 0)])

    # Optionally cull some values
    to_keep = np.ones(xs.shape, dtype=bool)
    if sf_to_show is not None:
        to_keep = to_keep & np.isclose(sfs, sf_to_show)
    if tf_to_show is not None:
        to_keep = to_keep & np.isclose(tfs, tf_to_show)
    if not np.any(to_keep):
        raise ValueError(
            f'No filters match selection (sf_to_show={sf_to_show}, '
            f'tf_to_show={tf_to_show}).'
        )
    vals = feature_values[to_keep]
    tfs = tfs[to_keep]
    sfs = sfs[to_keep]
    oris = oris[to_keep]

    # Get indices to select specific temporal or spatial frequency Gabors
    u_tfs = np.unique(tfs)
    if len(u_tfs) > 3:
        raise ValueError(
            'Cannot plot more than 3 temporal frequencies in the same plot.\n'
            'You can use `tf_to_show` to plot each individually.'
        )
    if len(u_tfs) > 1 and cmap is not None:
        warnings.warn(
            '`cmap` is ignored when plotting more than one temporal frequency '
            '(RGB mapping is used instead).',
            UserWarning,
            stacklevel=2,
        )
    u_sfs = np.unique(sfs)

    if update:
        if len(groups) != len(u_sfs):
            raise ValueError(
                f'Expected `groups` of length {len(u_sfs)} (one per spatial '
                f'frequency), got {len(groups)}.'
            )
    else:
        xs = xs[to_keep]
        ys = ys[to_keep]
        # `spatial_env` parameter is the std. dev. of the Gabor;
        # thus, a good radius for the lines to be drawn here.
        radii = params['spatial_env'][to_keep] * line_scale
        # Define marker size for sf=0 (Gaussians)
        mksz = params['spatial_env'][to_keep] * marker_scale
        height = 1.0
        width = params['aspect_ratio'][0]

        # Define locations for lines
        xa = radii * np.sin(np.radians(oris))
        ya = radii * np.cos(np.radians(oris))
        # Define line segments of shape (n_filters, 2, 2)
        X = np.array([xs + xa, xs - xa])
        Y = 1 - np.array([ys + ya, ys - ya])
        edges = np.stack(
            [np.stack([X[0], Y[0]], axis=-1), np.stack([X[1], Y[1]], axis=-1)],
            axis=1,
        )

        # Prep plot
        created_fig = ax is None
        if created_fig:
            fig = plt.figure(figsize=figsize)
            ax = plt.gca()
            ax.set_position((0, 0, 1, 1))
        else:
            fig = ax.get_figure()

        # Get linewidths for non-zero spatial frequencies (computed across full
        # pyramid so sf_to_show preserves consistent visual scale)
        if lw_dict is None:
            max_lw = 16
            min_lw = 2
            lw_ = np.linspace(max_lw, min_lw, len(all_nonzero_sfs))
            lw_dict = dict(zip(all_nonzero_sfs, lw_))
        lws = np.zeros(xs.shape)
        for sf in u_sfs:
            if np.isclose(sf, 0):
                continue
            if sf not in lw_dict:
                raise KeyError(
                    f'Spatial frequency {sf} not found in `lw_dict` '
                    f'(available keys: {list(lw_dict.keys())}).'
                )
            jj = np.isclose(sfs, sf)
            lws[jj] = lw_dict[sf]

    oris_big = oris >= (180.0 - 1e-6)

    for j, sf in enumerate(u_sfs):
        sfi = np.isclose(sfs, sf)
        tfis = [np.isclose(tfs, tf) for tf in u_tfs]
        # Unique line/dot locations (orientations < 180 deg) for this spatial frequency
        jj = sfi & tfis[0] & (~oris_big)
        n = int(np.sum(jj))
        if (len(u_tfs) == 1) and (cmap is not None):
            # Only one temporal frequency, color map it
            mask = sfi & tfis[0]
            combined = _combine_opposite_orientations(
                vals[mask], oris[mask], oris_big[mask], combine_ori_fn
            )
            cols = cmap(_normalize(combined))
        else:
            # Map temporal frequencies to R, G, B colors
            cols = np.zeros((n, 4))
            for itf, tfi in enumerate(tfis):
                mask = sfi & tfi
                combined = _combine_opposite_orientations(
                    vals[mask], oris[mask], oris_big[mask], combine_ori_fn
                )
                cols[:, itf] = _normalize(combined)
            # Alpha channel based on deviation from 0.5 across active TF channels
            cols[:, 3] = np.abs(cols[:, :len(u_tfs)] - 0.5).max(axis=1) * 2
        if np.isclose(sf, 0):
            if update:
                groups[j].set_color(cols)
            else:
                DOTS = ax.scatter(xs[jj], (1 - ys[jj]), color=cols, s=mksz[jj])
                groups.append(DOTS)
        else:
            if update:
                groups[j].set_color(cols)
            else:
                LC = LineCollection(edges[jj], colors=cols, linewidth=lws[jj])
                groups.append(LC)
                ax.add_collection(LC)

    if not update:
        # Final Setup
        plt.setp(ax, aspect='equal', xlim=(0, width), ylim=(0, height),
                 xticks=(), yticks=())
        pdict = dict(color=bg_col, alpha=1)
        if is_overlay:
            pdict.update(alpha=bg_alpha)
            if created_fig:
                plt.setp(fig.patch, alpha=0.)
        plt.setp(ax.patch, **pdict)
    return groups


def plot_moten_value_movie(images, feature_values, params, figsize=(5, 5), **kwargs):
    """Make a colorized animation of motion energy features overlaid on a stimulus.

    Parameters
    ----------
    images : array
        Stack of images, ``(time, vdim, hdim)`` or ``(time, vdim, hdim, c)``,
        in a format that can be displayed by ``plt.imshow()``.
    feature_values : array
        ``(time, features)`` array of motion energy feature values.
    params : dict
        Dictionary of parameters used to compute the motion energy features
        (e.g. ``pyramid.parameters``).
    figsize : tuple, optional
        Size of figure in inches.

    Other Parameters
    ----------------
    **kwargs
        Additional keyword arguments passed to :func:`plot_moten_values`.
        ``ax`` and ``groups`` are managed internally and cannot be passed.
        If ``vmin`` and/or ``vmax`` are omitted or ``None``, they default to
        ``±max(abs(feature_values))`` computed across all frames for
        consistent color scaling across time.

    Returns
    -------
    anim : matplotlib.animation.FuncAnimation
        Animation object that can be saved (e.g. ``anim.save('out.mp4')``)
        or rendered in a notebook (e.g. ``HTML(anim.to_html5_video())``).

    Notes
    -----
    Good tutorial, fancy extras: https://alexgude.com/blog/matplotlib-blitting-supernova/
    """
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from functools import partial

    images = np.asarray(images)
    feature_values = np.asarray(feature_values)
    if images.ndim not in (3, 4):
        raise ValueError(
            f'images must be a 3D or 4D array, got shape {images.shape}.'
        )
    if images.ndim == 4 and images.shape[-1] == 1:
        images = images[..., 0]
    if feature_values.ndim != 2:
        raise ValueError(
            f'feature_values must be a 2D array (time, features), '
            f'got shape {feature_values.shape}.'
        )
    if images.shape[0] == 0:
        raise ValueError('images must contain at least one frame.')
    if images.shape[0] != feature_values.shape[0]:
        raise ValueError(
            f'Number of frames in images ({images.shape[0]}) does not match '
            f'feature_values ({feature_values.shape[0]}).'
        )

    plot_kwargs = dict(kwargs)
    for forbidden in ('ax', 'groups'):
        if forbidden in plot_kwargs:
            raise ValueError(
                f'`{forbidden}` is managed internally by plot_moten_value_movie '
                f'and cannot be passed as a keyword argument.'
            )
    plot_kwargs.setdefault('is_overlay', True)

    if plot_kwargs.get('vmin') is None or plot_kwargs.get('vmax') is None:
        finite_abs = np.abs(feature_values[np.isfinite(feature_values)])
        gmax = float(np.max(finite_abs)) if finite_abs.size > 0 else 0.0
        if plot_kwargs.get('vmin') is None:
            plot_kwargs['vmin'] = -gmax
        if plot_kwargs.get('vmax') is None:
            plot_kwargs['vmax'] = gmax

    # First set up the figure, the axis, and the plot element we want to animate
    fig, ax = plt.subplots(figsize=figsize)
    # Shape
    extent = [0, params['aspect_ratio'][0], 0, 1]
    # interval is milliseconds; convert fps to milliseconds per frame
    interval = 1000 / params['stimulus_fps'][0]
    # Setup
    if images.ndim == 3:
        n_frames, y, x = images.shape
        im_shape = (y, x)
        imkw = dict(cmap='gray', vmin=np.min(images), vmax=np.max(images))
    else:
        n_frames, y, x, c = images.shape
        im_shape = (y, x, c)
        imkw = {}
    im = ax.imshow(images[0], extent=extent, **imkw)
    grps = plot_moten_values(feature_values[0], params, ax=ax, **plot_kwargs)
    artists = (im, *grps)
    plt.close(fig.number)

    # initialization function: plot the background of each frame
    def init_func(artists):
        _ = plot_moten_values(np.zeros_like(feature_values[0]), params,
                              ax=ax, groups=artists[1:], **plot_kwargs)
        artists[0].set_array(np.zeros(im_shape, dtype=images.dtype))
        return artists

    # animation function. This is called sequentially
    def update_func(i, artists, feature_values):
        _ = plot_moten_values(feature_values[i], params,
                              ax=ax, groups=artists[1:], **plot_kwargs)
        artists[0].set_array(images[i])
        return artists

    init = partial(init_func, artists=artists)
    update = partial(update_func, artists=artists, feature_values=feature_values)
    # call the animator. blit=True means only re-draw the parts that have changed.
    anim = animation.FuncAnimation(fig,
                                   func=update,
                                   init_func=init,
                                   frames=n_frames,
                                   interval=interval,
                                   blit=True)
    return anim