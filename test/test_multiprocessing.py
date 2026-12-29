"""Check that PySE can be used from, or fails clearly in, a forked process."""

import os
import subprocess
import sys

import pytest

SCRIPT = """
import multiprocessing
import numpy as np
from sourcefinder.config import Conf, ExportSettings, ImgConf
from sourcefinder.image import ImageData
from sourcefinder.testutil.mock import SyntheticImage
from sourcefinder.accessors import sourcefinder_image_from_accessor


def extract(_):
    data = np.random.default_rng(1).normal(size=(128, 128))
    data[60:63, 60:63] += 50
    image = sourcefinder_image_from_accessor(
        SyntheticImage(data=data),
        conf=Conf(
            ImgConf(back_size_x=32, back_size_y=32),
            export=ExportSettings(pandas_df=False),
        ),
    )
    return len(image.extract())


with multiprocessing.get_context("fork").Pool(2) as pool:
    print("found", pool.map_async(extract, range(2)).get(timeout=90))
"""


def run_forked(threading_layer):
    env = dict(os.environ, NUMBA_THREADING_LAYER=threading_layer)
    return subprocess.run(
        [sys.executable, "-c", SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="GNU OpenMP is Linux only"
)
def test_fork_with_openmp_raises():
    """This used to hang, since the worker processes were terminated."""
    result = run_forked("omp")
    assert result.returncode != 0
    assert "RuntimeError: PySE was imported before" in result.stderr


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="needs a safe fork"
)
def test_fork_with_workqueue():
    result = run_forked("workqueue")
    assert result.returncode == 0, result.stderr
    assert "found [1, 1]" in result.stdout
