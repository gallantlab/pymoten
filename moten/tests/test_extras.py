import numpy as np

import moten.io
from moten import extras


def test_process_motion_energy_from_files(monkeypatch):
    rng = np.random.RandomState(0)
    videos = {'first.mp4': rng.randn(7, 4, 5),
              'second.mp4': rng.randn(5, 4, 5)}

    def fake_frame_differences(video_file, size=None, nimages=np.inf,
                               dtype='float32'):
        for frame in videos[video_file]:
            yield np.asarray(frame, dtype=dtype)

    monkeypatch.setattr(moten.io, 'generate_frame_difference_from_greyvideo',
                        fake_frame_differences)

    expected_nframes = 0
    expected_xtx = 0
    for video_file in videos:
        nframes, xtx = extras.pixbypix_covariance_from_frames_generator(
            fake_frame_differences(video_file, dtype='float64'),
            dtype='float64')
        expected_nframes += nframes
        expected_xtx += xtx

    nframes, xtx = extras.process_motion_energy_from_files(
        list(videos), dtype='float64')
    assert nframes == expected_nframes
    np.testing.assert_array_almost_equal(xtx, expected_xtx)

    # a single file name and a mask
    mask = np.zeros((4, 5), dtype=bool)
    mask[1:3, 1:4] = True
    nframes, xtx = extras.process_motion_energy_from_files(
        'first.mp4', dtype='float64', mask=mask)
    assert xtx.shape == (6, 6)
    frames = videos['first.mp4'][1:, 1:3, 1:4].reshape(6, -1) ** 2
    np.testing.assert_array_almost_equal(xtx, frames.T @ frames)
