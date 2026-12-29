"""Tests for the border around the frame that the background grid covers."""

import numpy as np
import pytest

from sourcefinder.accessors import open as open_accessor
from sourcefinder.accessors import sourcefinder_image_from_accessor
from sourcefinder.config import Conf, ExportSettings, ImgConf
from sourcefinder.testutil.mock import SyntheticImage

from .conftest import DATAPATH


def get_conf(back_size, **settings):
    return Conf(
        image=ImgConf(
            back_size_x=back_size, back_size_y=back_size, **settings
        ),
        export=ExportSettings(pandas_df=False),
    )


@pytest.mark.parametrize("interpolate_order", [1, 3])
def test_border_follows_local_background(interpolate_order):
    """The background and noise should continue up to the image edges."""
    # 250 is not a multiple of 32, so there is a border of 13 pixels.
    y = np.arange(250) / 250
    noise = np.random.default_rng(1).normal(size=(250, 250))
    data = 100 + (1 + 9 * y) * noise
    image = sourcefinder_image_from_accessor(
        SyntheticImage(data=data),
        conf=get_conf(32, interpolate_order=interpolate_order),
    )
    assert list(image.grids["indices"]) == [13, 237, 13, 237]
    np.testing.assert_allclose(image.backmap, 100, atol=5)
    # The noise is about 10 at the right edge, and about 1 at the left edge.
    assert image.rmsmap[:, -1].mean() == pytest.approx(9.5, abs=1.5)
    assert image.rmsmap[:, 0].mean() == pytest.approx(1.5, abs=0.7)


def test_no_spurious_sources_in_border():
    """There is one real source in this image, near the centre."""
    image = sourcefinder_image_from_accessor(
        open_accessor(f"{DATAPATH}/SWIFT_554620-130504.fits"),
        conf=get_conf(50, margin=10, detection_thr=5, analysis_thr=3),
    )
    sources = image.extract()
    assert [(round(s.x.value), round(s.y.value)) for s in sources] == [
        (258, 261)
    ]


def test_masks_are_kept():
    data = np.random.default_rng(1).normal(size=(250, 250))
    image = sourcefinder_image_from_accessor(
        SyntheticImage(data=data), conf=get_conf(32, margin=5)
    )
    assert np.ma.getmaskarray(image.rmsmap)[:5].all()
    assert not np.ma.getmaskarray(image.rmsmap)[5:-5, 5:-5].any()
