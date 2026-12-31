import os
import unittest

import numpy as np
from sourcefinder import accessors
from sourcefinder.accessors.fitsimage import FitsImage
from sourcefinder.config import Conf, ImgConf, ExportSettings
from test.conftest import DATAPATH
from sourcefinder.testutil.decorators import requires_data
from sourcefinder.testutil.mock import SyntheticImage, make_wcs

import sourcefinder
from sourcefinder.image import ImageData
from sourcefinder.utility.uncertain import Uncertain

BOX_IN_BEAMPIX = 10  # HARDCODING - FIXME! (see also monitoringlist recipe)

GRB120422A = os.path.join(DATAPATH, "GRB120422A-120429.fits")


class TestNumpySubroutines(unittest.TestCase):
    def testBoxSlicing(self):
        """
        Tests a routine to return a window on an image.

        Previous implementation returned correct sized box,
        but central pixel was often offset unnecessarily.
        This method always returns a centred chunk.
        """

        a = np.arange(1, 101)
        a = a.reshape(10, 10)
        x, y = 3, 3
        central_value = a[y, x]  # 34

        round_down_to_single_pixel = a[
            ImageData.box_slice_about_pixel(x, y, 0.9)
        ]
        self.assertEqual(round_down_to_single_pixel, [[central_value]])

        chunk_3_by_3 = a[ImageData.box_slice_about_pixel(x, y, 1)]
        self.assertEqual(chunk_3_by_3.shape, (3, 3))
        self.assertEqual(central_value, chunk_3_by_3[1, 1])

        chunk_3_by_3_round_down = a[ImageData.box_slice_about_pixel(x, y, 1.9)]
        self.assertListEqual(
            list(chunk_3_by_3.reshape(9)),
            list(chunk_3_by_3_round_down.reshape(9)),
        )


class TestMapsType(unittest.TestCase):
    """
    Check that rms, bg maps are of correct type.
    """

    @requires_data(GRB120422A)
    def testmaps_array_type(self):
        self.image = accessors.sourcefinder_image_from_accessor(
            FitsImage(GRB120422A),
            conf=Conf(ImgConf(margin=10), export=ExportSettings()),
        )
        self.assertIsInstance(self.image.rmsmap, np.ma.MaskedArray)
        self.assertIsInstance(self.image.backmap, np.ma.MaskedArray)


class TestFitFixedPositions(unittest.TestCase):
    """Test various fitting cases where the pixel position is predetermined"""

    @requires_data(
        os.path.join(DATAPATH, "NCP_sample_image_1.fits"),
        os.path.join(
            DATAPATH, "GRB201006A_final_2min_srcs-t0002-image-pb_cutout.fits"
        ),
    )
    def setUp(self):
        """
        Source positions / background positions were simply picked out by
        eye in DS9
        """
        self.image = accessors.sourcefinder_image_from_accessor(
            accessors.open(os.path.join(DATAPATH, "NCP_sample_image_1.fits")),
            conf=Conf(ImgConf(grid=32), export=ExportSettings()),
        )
        self.assertListEqual(list(self.image.data.shape), [1024, 1024])
        self.boxsize = BOX_IN_BEAMPIX * max(
            self.image.beam[0], self.image.beam[1]
        )
        self.bright_src_posn = (35.76726, 86.305771)  # RA, DEC
        self.background_posn = (6.33731, 82.70002)  # RA, DEC

        # NB Peak of forced gaussian fit is simply plucked from a previous run;
        # so merely ensures *consistent*, rather than *correct*, results.
        self.known_fit_results = (
            self.bright_src_posn[0],  # RA,
            self.bright_src_posn[1],  # Dec
            13.457697411730384,
        )  # Peak

        # Python script for cropping the original file has been refined using
        # ChatGPT 4.0. All AI-output has been verified for correctness, accuracy
        # and completeness, adapted where needed, and approved.
        self.cropped_image = accessors.sourcefinder_image_from_accessor(
            accessors.open(
                os.path.join(
                    DATAPATH,
                    ("GRB201006A_final_2min_srcs-t0002-image-pb_cutout.fits"),
                )
            ),
            conf=Conf(
                ImgConf(back_size_x=64, back_size_y=64),
                export=ExportSettings(),
            ),
        )

    def testSourceAtGivenPosition(self):
        posn = self.bright_src_posn
        img = self.image
        results = self.image.fit_fixed_positions(
            positions=[posn], boxsize=self.boxsize, threshold=0.0
        )[0]
        self.assertAlmostEqual(
            results.ra.value, self.known_fit_results[0], delta=0.01
        )
        self.assertAlmostEqual(
            results.dec.value, self.known_fit_results[1], delta=0.01
        )
        self.assertAlmostEqual(
            results.peak.value, self.known_fit_results[2], delta=0.01
        )

    def testSourceAtGivenPosition_negative_spectral_brightness(self):
        """Here fixed-position fitting faces an extra challenge: the
        spectral brightness (from moments) at the given position is negative.
        Since Gaussian fitting uses bounds to avoid runaway solutions and
        the bounds are determined from moments analysis, we can end up with a
        lower bound higher than an upper bound which could results in a failed
        fit. A cropped image helps to meet GH's disk quota."""
        sample_coord = [[61.42263448, 63.33334492]]
        results = self.cropped_image.fit_fixed_positions(sample_coord, 32.4687)
        self.assertAlmostEqual(results[0].peak.value, -0.00053898)

    def testLowFitThreshold(self):
        """
        Low fit threshold is equivalent to zero threshold

        If we supply an extremely low threshold
        do we get a similar result to a zero threshold, for a bright source?
        """
        posn = self.bright_src_posn
        img = self.image
        low_thresh_results = self.image.fit_fixed_positions(
            positions=[posn],
            boxsize=BOX_IN_BEAMPIX * max(img.beam[0], img.beam[1]),
            threshold=-1e20,
        )[0]
        self.assertAlmostEqual(
            low_thresh_results.ra.value, self.known_fit_results[0], delta=0.01
        )
        self.assertAlmostEqual(
            low_thresh_results.dec.value, self.known_fit_results[1], delta=0.01
        )
        self.assertAlmostEqual(
            low_thresh_results.peak.value,
            self.known_fit_results[2],
            delta=0.01,
        )

    def testHighFitThreshold(self):
        """
        High fit threshold throws error

        If we supply an extremely high threshold, we expect to get back
        a fitting error since all pixels should be masked out.
        """
        posn = self.bright_src_posn
        img = self.image
        with self.assertRaises(ValueError):
            results = self.image.fit_fixed_positions(
                positions=[posn],
                boxsize=BOX_IN_BEAMPIX * max(img.beam[0], img.beam[1]),
                threshold=1e20,
            )

    def testBackgroundAtGivenPosition(self):
        """
        No source at given position (but still in the image frame)

        Note, if we request zero threshold, then the region will be unfittable,
        since it is largely below that thresh.

        Rather than pick an arbitrarily low threshold, we set it to None.
        """

        img = self.image
        results = self.image.fit_fixed_positions(
            positions=[self.background_posn],
            boxsize=BOX_IN_BEAMPIX * max(img.beam[0], img.beam[1]),
            threshold=None,
        )[0]
        self.assertAlmostEqual(
            results.peak.value, 0, delta=results.peak.error * 1.0
        )

    def testGivenPositionOutsideImage(self):
        """If given position is outside image then result should be NoneType"""
        img = self.image
        # Generate a position halfway up the y-axis, but at negative x-position.
        pixel_posn_negative_x = (-50, img.data.shape[1] / 2.0)
        # and halfway up the y-axis, but at x-position outside array limit:
        pixel_posn_high_x = (img.data.shape[0] + 50, img.data.shape[1] / 2.0)
        sky_posns_out_of_img = [
            img.wcs.p2s(pixel_posn_negative_x),
            img.wcs.p2s(pixel_posn_high_x),
        ]
        # print "Out of image?", sky_posn_out_of_img
        # print "Out of image (pixel backconvert)?", img.wcs.s2p(sky_posn_out_of_img)
        results = self.image.fit_fixed_positions(
            positions=sky_posns_out_of_img,
            boxsize=BOX_IN_BEAMPIX * max(img.beam[0], img.beam[1]),
        )
        self.assertListEqual([], results)

    def testTooCloseToEdgePosition(self):
        """Same if right on the edge -- too few pixels to fit"""
        img = self.image
        boxsize = BOX_IN_BEAMPIX * max(img.beam[0], img.beam[1])
        edge_posn = img.wcs.p2s((0 + boxsize / 2 - 2, img.data.shape[1] / 2.0))
        results = self.image.fit_fixed_positions(
            positions=[edge_posn], boxsize=boxsize, threshold=-1e10
        )
        self.assertListEqual([], results)

    def testErrorBoxOverlapsEdge(self):
        """
        Error box overflows image

        Sometimes when fitting at a fixed position, we get extremely large
        uncertainty values.  These create an error box on position which
        extends outside the image, causing errors when we try to calculate the
        RA / Dec uncertainties.  This test ensures we handle this case
        gracefully.
        """
        img = self.image

        fake_params = sourcefinder.extract.ParamSet()
        fake_params.measurements.update(
            {
                "peak": Uncertain(0.0, 0.5),
                "flux": Uncertain(0.0, 0.5),
                "xbar": Uncertain(5.5, 10000.5),  # Danger Will Robinson
                "ybar": Uncertain(5.5, 3),
                "semimajor": Uncertain(4, 200),
                "semiminor": Uncertain(4, 2),
                "theta": Uncertain(30, 10),
            }
        )
        fake_params.sig = 0
        det = sourcefinder.extract.Detection(fake_params, img)
        # Raises runtime error prior to bugfix for issue #3294
        det._physical_coordinates()
        self.assertEqual(det.ra.error, float("inf"))
        self.assertEqual(det.dec.error, float("inf"))

    def testForcedFitAtNans(self):
        """
        Should not return a fit if the position was largely masked due to NaNs
        """

        forcedfit_sky_posn = self.bright_src_posn
        forcedfit_pixel_posn = self.image.wcs.s2p(forcedfit_sky_posn)

        fitting_boxsize = BOX_IN_BEAMPIX * max(
            self.image.beam[0], self.image.beam[1]
        )

        nandata = self.image.rawdata.copy()
        x0, y0 = forcedfit_pixel_posn

        # If we totally cover the fitting box in NaNs, then there are no
        # valid pixels and fit gets rejected.
        # However, if we only cover the central quarter (containing all the
        # real signal!) then we get a dodgy fit back.
        nanbox_radius = fitting_boxsize / 2
        boxsize_proportion = 0.5
        nanbox_radius *= boxsize_proportion

        nandata[
            int(x0 - nanbox_radius) : int(x0 + nanbox_radius + 1),
            int(y0 - nanbox_radius) : int(y0 + nanbox_radius + 1),
        ] = float("nan")

        # Dump image data for manual inspection:
        # import astropy.io.fits as fits
        # # output_data = self.image.rawdata
        # output_data = nandata
        # hdu = fits.PrimaryHDU((output_data).transpose())
        # hdu.writeto('/tmp/nandata.fits',clobber=True)

        nan_image = ImageData(
            nandata, beam=self.image.beam, wcs=self.image.wcs
        )

        results = nan_image.fit_fixed_positions(
            positions=[self.bright_src_posn],
            boxsize=fitting_boxsize,
            threshold=None,
        )
        print(results)
        self.assertFalse(results)


class TestSourceDataFrame(unittest.TestCase):
    def extract(self, amplitude, *, vectorized, deblend_nthresh):
        x, y = np.indices((96, 96), dtype=np.float32)
        data = amplitude * np.exp(
            -((x - 45.1) ** 2 / 12 + (y - 55.15) ** 2 / 9)
        )
        conf = Conf(
            image=ImgConf(
                detection_thr=5,
                analysis_thr=3,
                rms_filter=0.0,
                vectorized=vectorized,
                deblend_nthresh=deblend_nthresh,
                ns_sys_err=0.25,
                ew_sys_err=0.125,
            ),
            export=ExportSettings(
                pandas_df=True,
                source_params=["ns_sys_err", "peak", "ew_sys_err"],
            ),
        )
        image = ImageData(
            data, (1.5, 1.0, 0.0), make_wcs(crpix=(48.0, 48.0)), conf=conf
        )
        return image.extract(
            noisemap=np.ma.array(np.ones_like(data), mask=False),
            bgmap=np.ma.array(np.zeros_like(data), mask=False),
        )

    def test_deblended_columns_and_values(self):
        frame = self.extract(21.0, vectorized=True, deblend_nthresh=8)
        self.assertEqual(
            list(frame.columns), ["ns_sys_err", "peak", "ew_sys_err"]
        )
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame["ns_sys_err"].iloc[0], 0.25)
        self.assertEqual(frame["ew_sys_err"].iloc[0], 0.125)
        self.assertGreater(frame["peak"].iloc[0], 5)

    def test_empty_nonvectorized_frame_keeps_columns(self):
        frame = self.extract(4.0, vectorized=False, deblend_nthresh=0)
        self.assertTrue(frame.empty)
        self.assertEqual(
            list(frame.columns), ["ns_sys_err", "peak", "ew_sys_err"]
        )


class TestSimpleImageSourceFind(unittest.TestCase):
    """Now lets test drive the routines which find new sources"""

    @requires_data(GRB120422A)
    def testSingleSourceExtraction(self):
        """Single source extraction

        From visual inspection we only expect a single source in the image,
        at around 5 or 6 sigma detection level."""

        known_result_fitting = [
            1.36896042e02,
            1.40221872e01,  # RA (deg), DEC (deg)
            5.06084005e-04,
            1.29061600e-03,  # Err, err
            7.42220029e-04,
            1.07344735e-04,  # Peak spectral brightness, err
            6.03179622e-04,
            1.62549622e-04,  # Flux density, err
            6.44646215e00,
            2.55194168e01,
            # Significance level, beam semimajor-axis width (arcsec)
            1.06461773e01,
            1.78499710e02,
            # Beam semiminor-axis width (arcsec), beam position angle (deg)
            0.0,
            0.0,  # ew_sys_err, ns_sys_err,
            4.97109604e00,
            1.00000000e00,  # error_radius (arcsec), fit_type
            1.47489354e-01,
            1.63056225e-01,
        ]  # chisq, reduced chisq

        known_result_moments = [
            1.3689603e02,
            1.4022377e01,  # RA (deg), DEC (deg)
            5.5378844e-04,
            1.1825778e-03,  # Err, err
            7.3612988e-04,
            1.1412757e-04,  # Peak spectral brightness, err
            6.0276804e-04,
            1.6499560e-04,  # Flux density, err
            6.4464622e00,
            2.4559519e01,
            # Significance level, beam semimajor-axis width (arcsec)
            1.1146187e01,
            1.7876042e02,  # Beam semiminor-axis width (arcsec),
            # Beam position angle (deg).
            0.0,
            0.0,  # ew_sys_err, ns_sys_err,
            4.6760769e00,
            0.0000000e00,  # error_radius (arcsec), fit_type
            8.3038670e-01,
            9.1803038e-01,
        ]  # chisq, reduced chisq

        source_params = [
            "ra",
            "dec",
            "ra_err",
            "dec_err",
            "peak",
            "peak_err",
            "flux",
            "flux_err",
            "sig",
            "smaj_asec",
            "smin_asec",
            "theta_celes",
            "ew_sys_err",
            "ns_sys_err",
            "error_radius",
            "gaussian",
            "chisq",
            "reduced_chisq",
        ]

        # Start with comparing results from fitting with ground truth results
        # from fitting. This implies "vectorized==False".
        conf_fitting = Conf(
            image=ImgConf(detection_thr=5, grid=32, vectorized=False),
            export=ExportSettings(
                source_params=source_params, pandas_df=False
            ),
        )

        image = accessors.sourcefinder_image_from_accessor(
            FitsImage(GRB120422A), conf=conf_fitting
        )

        results_fitting = image.extract()
        results_fitting = [
            result.serialize(conf_fitting, every_parm=True)
            for result in results_fitting
        ]
        self.assertEqual(len(results_fitting), 2)
        r = np.array(results_fitting[1], dtype=np.float32)
        known_result_fitting = np.array(known_result_fitting, dtype=np.float32)
        self.assertEqual(r.size, known_result_fitting.size)
        self.assertTrue(
            np.allclose(
                r, known_result_fitting, rtol=1e-4, atol=0, equal_nan=True
            )
        )

        # Next, compare results from "tweaked moments" with ground truth results
        # from "tweaked moments". This implies "vectorized==True".
        conf_moments = Conf(
            image=ImgConf(detection_thr=5, grid=32, vectorized=True),
            export=ExportSettings(
                source_params=source_params, pandas_df=False
            ),
        )

        image = accessors.sourcefinder_image_from_accessor(
            FitsImage(GRB120422A), conf=conf_moments
        )

        results_moments = image.extract()
        results_moments = [
            result.serialize(conf_moments, every_parm=True)
            for result in results_moments
        ]
        self.assertEqual(len(results_moments), 2)
        r = np.array(results_moments[1], dtype=np.float32)
        known_result_moments = np.array(known_result_moments, dtype=np.float32)
        self.assertEqual(r.size, known_result_moments.size)
        self.assertTrue(
            np.allclose(
                r, known_result_moments, rtol=1e-4, atol=0, equal_nan=True
            )
        )

    @requires_data(GRB120422A)
    def testForceSourceShape(self):
        """Force source shape to beam

        This image contains a single source (with parameters as listed under
        testSingleSourceExtraction(), above). Here we force the lengths of the
        major/minor axes to be held constant when fitting.
        """
        conf = Conf(
            image=ImgConf(detection_thr=5, grid=32, force_beam=True),
            export=ExportSettings(pandas_df=False),
        )
        image = accessors.sourcefinder_image_from_accessor(
            FitsImage(GRB120422A), conf=conf
        )
        results = image.extract()
        self.assertAlmostEqual(results[0].smaj.value, image.beam[0], places=6)
        self.assertAlmostEqual(results[0].smin.value, image.beam[1], places=6)

    @requires_data(os.path.join(DATAPATH, "SWIFT_554620-130504.fits"))
    @requires_data(os.path.join(DATAPATH, "SWIFT_554620-130504.image"))
    def testWcsConversionConsistency(self):
        """
        Check that extracting a source from FITS and CASA versions of the
        same dataset gives the same results (especially, RA and Dec).
        """

        conf = Conf(
            image=ImgConf(detection_thr=5, grid=32),
            export=ExportSettings(pandas_df=False),
        )
        fits_image = accessors.sourcefinder_image_from_accessor(
            FitsImage(os.path.join(DATAPATH, "SWIFT_554620-130504.fits")),
            conf=conf,
        )
        # Abuse the KAT7 CasaImage class here, since we just want to access
        # the pixel data and the WCS:
        casa_image = accessors.sourcefinder_image_from_accessor(
            accessors.kat7casaimage.Kat7CasaImage(
                os.path.join(DATAPATH, "SWIFT_554620-130504.image")
            ),
            conf=conf,
        )

        fits_results = fits_image.extract()
        fits_results = [result.serialize(conf) for result in fits_results]
        casa_results = casa_image.extract()
        casa_results = [result.serialize(conf) for result in casa_results]
        # Our modified kappa,sigma clipper gives a slightly lower noise
        # which catches two extra noise peaks at the 5 sigma level.
        self.assertEqual(len(fits_results), 3)
        self.assertEqual(len(casa_results), 3)
        fits_src = fits_results[0]
        casa_src = casa_results[0]

        self.assertEqual(len(fits_src), len(casa_src))
        for idx, _ in enumerate(fits_src):
            self.assertAlmostEqual(fits_src[idx], casa_src[idx], places=5)

    @requires_data(GRB120422A)
    def testNoLabelledIslandsCase(self):
        """
        If an image is in fact very boring and flat/empty, then we may not even
        locate any labelled islands, if the analysis threshold is set high enough.

        (We reproduce this test case, even though GRB120422A-120429 has a
        source in the image, just by setting the thresholds very high -
        this avoids requiring additional data).
        """
        image = accessors.sourcefinder_image_from_accessor(
            FitsImage(GRB120422A),
            conf=Conf(
                ImgConf(detection_thr=5e10, grid=32, analysis_thr=5e10),
                export=ExportSettings(pandas_df=False),
            ),
        )
        results = image.extract()
        results = [result.serialize() for result in results]
        self.assertEqual(len(results), 0)


class TestMaskedSource(unittest.TestCase):
    """
    Source is masked

    Check that we don't find sources when they fall within a masked region
    of the image.
    """

    @requires_data(GRB120422A)
    def testWholeSourceMasked(self):
        """
        Part of source masked

        Tip of major axis is around 267, 264
        """

        image = accessors.sourcefinder_image_from_accessor(
            FitsImage(GRB120422A),
            conf=Conf(
                ImgConf(detection_thr=5),
                export=ExportSettings(pandas_df=False),
            ),
        )
        # FIXME: the line below was in a shadowed method with an identical name
        # self.image.data[250:280, 250:280] = np.ma.masked
        image.data[266:269, 263:266] = np.ma.masked
        # Our modified kappa,sigma clipper gives a slightly lower noise
        # which catches an extra noise peak at the 5 sigma level.
        image.data[42:50, 375:386] = np.ma.masked
        results = image.extract()
        self.assertFalse(results)


class TestMaskedBackground(unittest.TestCase):
    # We force the mask by setting the usable region << grid size.
    @requires_data(os.path.join(DATAPATH, "NCP_sample_image_1.fits"))
    def testMaskedBackgroundForcedFit(self):
        """
        Background at forced fit is masked
        """
        image = accessors.sourcefinder_image_from_accessor(
            accessors.open(os.path.join(DATAPATH, "NCP_sample_image_1.fits")),
            conf=Conf(ImgConf(radius=1.0), export=ExportSettings()),
        )
        result = image.fit_to_point(256, 256, 10, 0, None)
        self.assertFalse(result)

    @requires_data(os.path.join(DATAPATH, "NCP_sample_image_1.fits"))
    def testMaskedBackgroundBlind(self):
        image = accessors.sourcefinder_image_from_accessor(
            accessors.open(os.path.join(DATAPATH, "NCP_sample_image_1.fits")),
            conf=Conf(
                ImgConf(radius=1.0),
                export=ExportSettings(pandas_df=False),
            ),
        )
        result = image.extract()
        self.assertFalse(result)


class TestFailureModes(unittest.TestCase):
    """
    If we get pathological data we should probably throw an exception
    and let the calling code decide what to do.
    """

    def testFlatImage(self):
        sfimage = accessors.sourcefinder_image_from_accessor(
            SyntheticImage(data=np.zeros((512, 512))),
            conf=Conf(ImgConf(detection_thr=5), export=ExportSettings()),
        )
        self.assertTrue(
            np.ma.max(sfimage.data) == np.ma.min(sfimage.data),
            msg="Data should be flat",
        )
        with self.assertRaises(RuntimeError):
            sfimage.extract()


class TestNegationImage(unittest.TestCase):
    """Check if we do not detect any sources from the negation of a Stokes I
    image with many sources.
    """

    __slots__ = ("img",)

    @classmethod
    def setUpClass(cls):
        fitsfile = sourcefinder.accessors.open(
            os.path.join(DATAPATH, "deconvolved.fits"),
        )
        cls.img = ImageData(
            fitsfile.data,
            fitsfile.beam,
            fitsfile.wcs,
            conf=Conf(
                ImgConf(detection_thr=5, analysis_thr=4),
                export=ExportSettings(),
            ),
        )

    @classmethod
    def tearDownClass(cls):
        del cls.img

    @requires_data(os.path.join(DATAPATH, "deconvolved.fits"))
    def testReverseSE(self):
        """
        We extract with a 5 sigma detection limit on the negation of an
        artificial 2K * 2K Stokes I image with 3969 bright sources in
        correlated noise. With this limit one should barely extract a source,
        since erfc(5/sqrt(2))/2 * 2**22 ~ 1. This simple calculation, however,
        assumes uncorrelated noise. A 6 sigma detection limit may be needed
        when this test is applied to other 2K *2K images or to larger images.
        """
        extraction_results = self.img.reverse_se()
        self.assertTrue(
            len(extraction_results) == 0,
            msg=(
                "Extracting sources from the negation of a Stokes"
                " I image should yield only noise peaks."
            ),
        )


# The TestBackgroundCharacteristicsSimple class has been generated using
# ChatGPT 4.0. All AI-output has been verified for correctness,
# accuracy and completeness, adapted where needed, and approved by the author.
class TestBackgroundCharacteristicsSimple(unittest.TestCase):
    __slots__ = ("img",)

    @classmethod
    def setUpClass(cls):
        fitsfile = sourcefinder.accessors.open(
            os.path.join(DATAPATH, "deconvolved.fits")
        )
        cls.img = ImageData(
            fitsfile.data,
            fitsfile.beam,
            fitsfile.wcs,
            Conf(
                ImgConf(back_size_x=128, back_size_y=51),
                export=ExportSettings(),
            ),
        )

    @classmethod
    def tearDownClass(cls):
        del cls.img

    @requires_data(
        os.path.join(
            DATAPATH + "/kappa_sigma_clipping",
            "mean_grid_deconvolved.fits.npy",
        ),
        os.path.join(
            DATAPATH + "/kappa_sigma_clipping", "std_grid_deconvolved.fits.npy"
        ),
        os.path.join(
            DATAPATH + "/kappa_sigma_clipping",
            "means_interpolated_deconvolved.fits.npz",
        ),
        os.path.join(
            DATAPATH + "/kappa_sigma_clipping",
            "stds_interpolated_deconvolved.fits.npz",
        ),
    )
    def test_sigma_clip_deconvolved(self):
        grid = self.img.grids

        mean_grid = grid["mean"]

        # Load ground truth data for background means.
        mean_ground_truth_grid = np.load(
            os.path.join(
                DATAPATH,
                "kappa_sigma_clipping",
                "mean_grid_deconvolved.fits.npy",
            )
        )

        # Check the shapes are the same
        self.assertEqual(
            mean_grid.shape,
            mean_ground_truth_grid.shape,
            "Shapes of mean grids do not match",
        )

        self.assertTrue(
            np.allclose(mean_grid, mean_ground_truth_grid, rtol=1e-3)
        )

        std_grid = grid["rms"]

        # Load ground truth data for background standard deviations (rms).
        std_ground_truth_grid = np.load(
            os.path.join(
                DATAPATH,
                "kappa_sigma_clipping",
                "std_grid_deconvolved.fits.npy",
            )
        )

        # Check the shapes are the same
        self.assertEqual(
            std_grid.shape,
            std_ground_truth_grid.shape,
            "Shapes of rms grids do not match",
        )

        self.assertTrue(
            np.allclose(std_grid, std_ground_truth_grid, rtol=1e-3)
        )

    def test_interpolation_deconvolved(self):
        # Load ground truth data for interpolated background means.
        with np.load(
            os.path.join(
                DATAPATH,
                "kappa_sigma_clipping",
                "means_interpolated_deconvolved.fits.npz",
            )
        ) as npz:
            interp_means_ground_truth = np.ma.MaskedArray(**npz)

        interp_means = self.img.backmap

        # Check the shapes are the same
        self.assertEqual(
            interp_means.shape,
            interp_means_ground_truth.shape,
            "Shapes of mean grids do not match",
        )

        self.assertTrue(
            np.ma.allclose(interp_means, interp_means_ground_truth, atol=1e-7)
        )

        # Load ground truth data for interpolated background standard
        # deviations.
        with np.load(
            os.path.join(
                DATAPATH,
                "kappa_sigma_clipping",
                "stds_interpolated_deconvolved.fits.npz",
            )
        ) as npz:
            interp_stds_ground_truth = np.ma.MaskedArray(**npz)

        interp_stds = self.img.rmsmap

        # Check the shapes are the same
        self.assertEqual(
            interp_stds.shape,
            interp_stds_ground_truth.shape,
            "Shapes of rms grids do not match",
        )

        self.assertTrue(np.ma.allclose(interp_stds, interp_stds_ground_truth))


# The TestBackgroundCharacteristicsComplex class has been generated using
# ChatGPT 4.0. All AI-output has been verified for correctness,
# accuracy and completeness, adapted where needed, and approved by the author.
class TestBackgroundCharacteristicsComplex(unittest.TestCase):
    __slots__ = ("img",)

    @classmethod
    def setUpClass(cls):
        fitsfile = sourcefinder.accessors.open(
            os.path.join(DATAPATH, "image_206-215-t0002.fits")
        )
        cls.img = ImageData(
            fitsfile.data,
            (0.208, 0.136, 15.619),
            fitsfile.wcs,
            Conf(
                ImgConf(back_size_x=128, back_size_y=128, radius=1000),
                export=ExportSettings(),
            ),
        )

    @classmethod
    def tearDownClass(cls):
        del cls.img

    @requires_data(
        os.path.join(
            DATAPATH + "/kappa_sigma_clipping",
            ("mean_grid_image_206-215-t0002.fits_radius" + "_1000.npy"),
        ),
        os.path.join(
            DATAPATH + "/kappa_sigma_clipping",
            ("std_grid_image_206-215-t0002.fits_radius" + "_1000.npy"),
        ),
        os.path.join(
            DATAPATH + "/kappa_sigma_clipping",
            ("means_interpolated_206-215-t0002.fits_" + "radius_1000.npz"),
        ),
        os.path.join(
            DATAPATH + "/kappa_sigma_clipping",
            ("stds_interpolated_206-215-t0002.fits_" + "radius_1000.npz"),
        ),
    )
    def test_sigma_clip_AARTFAAC_TBB_MASKED(self):
        grid = self.img.grids

        mean_grid = grid["mean"]

        # Load ground truth data for background means.
        mean_ground_truth_grid = np.load(
            os.path.join(
                DATAPATH,
                "kappa_sigma_clipping",
                "mean_grid_image_206-215-t0002.fits_radius_1000.npy",
            )
        )

        # Check the shapes are the same
        self.assertEqual(
            mean_grid.shape,
            mean_ground_truth_grid.shape,
            "Shapes of mean grids do not match",
        )

        self.assertTrue(
            np.allclose(mean_grid, mean_ground_truth_grid, rtol=1e-3)
        )

        std_grid = grid["rms"]

        # Load ground truth data for background standard deviations (rms).
        std_ground_truth_grid = np.load(
            os.path.join(
                DATAPATH,
                "kappa_sigma_clipping",
                "std_grid_image_206-215-t0002.fits_radius_1000.npy",
            )
        )

        # Check the shapes are the same
        self.assertEqual(
            std_grid.shape,
            std_ground_truth_grid.shape,
            "Shapes of rms grids do not match",
        )

        self.assertTrue(np.allclose(std_grid, std_ground_truth_grid))

    def test_interpolation_AARTFAAC_TBB_MASKED(self):
        # Load ground truth data for interpolated background means.
        with np.load(
            os.path.join(
                DATAPATH,
                "kappa_sigma_clipping",
                "means_interpolated_206-215-t0002.fits_radius_1000.npz",
            )
        ) as npz:
            interp_means_ground_truth = np.ma.MaskedArray(**npz)

        interp_means = self.img.backmap

        # Check the shapes are the same
        self.assertEqual(
            interp_means.shape,
            interp_means_ground_truth.shape,
            "Shapes of mean grids do not match",
        )

        self.assertTrue(
            np.ma.allclose(interp_means, interp_means_ground_truth, atol=1e-7)
        )

        # Load ground truth data for interpolated background standard
        # deviations.
        with np.load(
            os.path.join(
                DATAPATH,
                "kappa_sigma_clipping",
                "stds_interpolated_206-215-t0002.fits_radius_1000.npz",
            )
        ) as npz:
            interp_stds_ground_truth = np.ma.MaskedArray(**npz)

        interp_stds = self.img.rmsmap

        # Check the shapes are the same
        self.assertEqual(
            interp_stds.shape,
            interp_stds_ground_truth.shape,
            "Shapes of rms grids do not match",
        )

        self.assertTrue(np.ma.allclose(interp_stds, interp_stds_ground_truth))
