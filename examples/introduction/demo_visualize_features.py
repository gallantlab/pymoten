'''
=============================================
Visualizing motion energy feature activations
=============================================

This example demonstrates how to visualize motion energy feature activations
using :func:`moten.viz.plot_moten_values` (for static frames) and
:func:`moten.viz.plot_moten_value_movie` (for animated overlays on the
stimulus video).

Each Gabor wavelet channel is drawn as a short line segment at its spatial
location, oriented along the filter's grating bars, with line length and width
reflecting the filter's spatial scale (and dots for 0 cpi local DC filters).
When plotting all three default temporal frequencies together, color encodes
temporal frequency (red = 0 Hz, green = 2 Hz, blue = 4 Hz).
'''

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import zscore
import moten

# %%
# Extract motion energy features from a sample video
# ##################################################
#
# First, we load the first 100 frames (about 4 seconds at 24 fps) of a sample
# video, construct the default motion energy pyramid, and compute the motion
# energy features.

nimages = 100
stimulus_fps = 24
video_file = 'http://anwarnunez.github.io/downloads/avsnr150s24fps_tiny.mp4'

luminance_images = moten.io.video2luminance(video_file, nimages=nimages)
nimages, vdim, hdim = luminance_images.shape

pyramid = moten.get_default_pyramid(vhsize=(vdim, hdim), fps=stimulus_fps)
moten_features = pyramid.project_stimulus(luminance_images)

# %%
# Because larger (lower spatial frequency) Gabor filters produce larger raw
# responses than smaller (higher spatial frequency) filters, we z-score each
# channel across time so all spatial scales can be visualized on a common
# scale.

with np.errstate(divide='ignore', invalid='ignore'):
    features_z = np.nan_to_num(zscore(moten_features, axis=0))

# %%
# Static lineplot visualization of a single frame
# ###############################################
#
# Using :func:`moten.viz.plot_moten_values`, we can overlay the RGB lineplot
# of all three temporal frequencies (red = 0 Hz, green = 2 Hz, blue = 4 Hz)
# directly on top of a stimulus frame.

frame_idx = 50
extent = [0, pyramid.parameters['aspect_ratio'][0], 0, 1]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].imshow(luminance_images[frame_idx], cmap='gray', extent=extent)
axes[0].set_title(f'Stimulus frame {frame_idx}')
axes[0].set_xticks([])
axes[0].set_yticks([])

axes[1].imshow(luminance_images[frame_idx], cmap='gray', extent=extent)
moten.viz.plot_moten_values(
    features_z[frame_idx],
    pyramid.parameters,
    vmin=-3,
    vmax=3,
    ax=axes[1],
    is_overlay=True,
)
axes[1].set_title('Motion energy overlay (R=0 Hz, G=2 Hz, B=4 Hz)')
plt.tight_layout()

# %%
# Visualizing individual temporal frequencies
# ###########################################
#
# We can also inspect a single temporal frequency with a matplotlib colormap
# by passing ``tf_to_show`` and ``cmap``.

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, tf in zip(axes, [0, 2, 4]):
    moten.viz.plot_moten_values(
        features_z[frame_idx],
        pyramid.parameters,
        vmin=-3,
        vmax=3,
        tf_to_show=tf,
        cmap='coolwarm',
        ax=ax,
    )
    ax.set_title(f'Temporal frequency = {tf} Hz')
plt.tight_layout()

# %%
# Animated movie overlay
# ######################
#
# Using :func:`moten.viz.plot_moten_value_movie`, we can animate the lineplot
# overlay across all frames of the stimulus video. In a Jupyter notebook, you
# can display the animation inline with ``HTML(anim.to_html5_video())``.

anim = moten.viz.plot_moten_value_movie(
    luminance_images,
    features_z,
    pyramid.parameters,
    vmin=-3,
    vmax=3,
    figsize=(6, 3.5),
)

# %%
# The animation should look something like this:
#
# .. raw:: html
#
#    <video width=100% height=100% preload=auto autoplay loop muted controls>
#     <source src="../../_downloads/example_moten_features.mp4" type="video/mp4">
#    </video>

# %%
# (*Ignore this code block. It is needed to display the animation as a video on this website*)
output = '../../docs/build/html/_downloads/example_moten_features.mp4'
os.makedirs(os.path.dirname(output), exist_ok=True)
anim.save(output)

# sphinx_gallery_thumbnail_number = 1
