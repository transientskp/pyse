"""Tests for measuring sources that were detected in another image."""

import numpy as np
import pytest

from sourcefinder.accessors import open as open_accessor
from sourcefinder.accessors import sourcefinder_image_from_accessor
from sourcefinder.config import Conf, ExportSettings, ImgConf
from sourcefinder.testutil.mock import SyntheticImage
from sourcefinder.utility.cli import run_sourcefinder

from .conftest import DATAPATH

FILENAME = f"{DATAPATH}/GRB120422A-120429.fits"
SHAPE = (128, 128)


def get_conf(vectorized=True, deblend_nthresh=0, **image_settings):
    settings = dict(
        detection_thr=5,
        analysis_thr=3,
        back_size_x=32,
        back_size_y=32,
        vectorized=vectorized,
        deblend_nthresh=deblend_nthresh,
    )
    settings.update(image_settings)
    return Conf(
        image=ImgConf(**settings), export=ExportSettings(pandas_df=False)
    )


def make_image(positions, peak=50, conf=None, nan_position=None):
    """Create an image with a Gaussian source at each of the positions."""
    data = np.random.default_rng(1).normal(size=SHAPE)
    x, y = np.indices(SHAPE)
    for x0, y0 in positions:
        data += peak * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / 8)
    if nan_position:
        data[nan_position] = np.nan
    return sourcefinder_image_from_accessor(
        SyntheticImage(data=data, beam=(2.35, 2.35, 0)),
        conf=conf or get_conf(),
    )


def detect(image):
    labels, labelled_data, *_ = image.label_islands(
        5 * image.rmsmap, 3 * image.rmsmap
    )
    return labels, labelled_data


@pytest.mark.parametrize("vectorized", [True, False])
@pytest.mark.parametrize("deblend_nthresh", [0, 32])
def test_same_image(vectorized, deblend_nthresh):
    """Detecting in the image itself should make no difference."""
    conf = get_conf(vectorized, deblend_nthresh)

    def get_image():
        return sourcefinder_image_from_accessor(
            open_accessor(FILENAME), conf=conf
        )

    expected = get_image().extract()
    labels, labelled_data = detect(get_image())
    found = get_image().extract(labelled_data=labelled_data, labels=labels)

    assert len(expected) > 0
    np.testing.assert_allclose(
        [source.serialize(conf) for source in found],
        [source.serialize(conf) for source in expected],
        rtol=1e-5,
    )


@pytest.mark.parametrize("vectorized", [True, False])
def test_other_image(vectorized):
    """The values should come from the image that is measured."""
    labels, labelled_data = detect(make_image([(40, 40), (80, 90)], peak=50))
    image = make_image(
        [(40, 40), (80, 90)], peak=200, conf=get_conf(vectorized)
    )
    sources = image.extract(labelled_data=labelled_data, labels=labels)
    assert [round(s.x.value) for s in sources] == [40, 80]
    assert [round(s.y.value) for s in sources] == [40, 90]
    for source in sources:
        assert source.peak.value == pytest.approx(200, rel=0.1)


def test_labels_are_optional():
    _, labelled_data = detect(make_image([(40, 40), (80, 90)]))
    sources = make_image([(40, 40), (80, 90)])._measure_labelled_islands(
        labelled_data
    )
    np.testing.assert_array_equal(
        sources[0], np.unique(labelled_data[labelled_data > 0])
    )


def test_masked_islands_are_skipped():
    labels, labelled_data = detect(make_image([(40, 40), (80, 90)]))
    image = make_image([(40, 40), (80, 90)], nan_position=(80, 90))
    sources = image.extract(labelled_data=labelled_data, labels=labels)
    assert [round(s.x.value) for s in sources] == [40]


@pytest.mark.parametrize("vectorized", [True, False])
def test_islands_without_positive_pixels_are_skipped(vectorized):
    labels, labelled_data = detect(make_image([(40, 40), (80, 90)]))
    image = make_image([(40, 40)], conf=get_conf(vectorized))
    image.data_bgsubbed[labelled_data == labelled_data[80, 90]] = -1
    sources = image.extract(labelled_data=labelled_data, labels=labels)
    assert [round(s.x.value) for s in sources] == [40]


def test_command_line(tmp_path):
    conf = Conf(
        image=ImgConf(
            detection_thr=5, analysis_thr=3, detection_image=FILENAME
        ),
        export=ExportSettings(
            csv=True, pandas_df=False, output_dir=str(tmp_path)
        ),
    )
    run_sourcefinder([FILENAME], conf, "detimage")
    lines = (tmp_path / "GRB120422A-120429.csv").read_text().splitlines()
    assert len(lines) > 1
