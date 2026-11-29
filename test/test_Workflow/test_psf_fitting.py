__author__ = "sibirrer"

import pytest
import numpy as np
import numpy.testing as npt
import copy
import lenstronomy.Util.util as util
import lenstronomy.Util.simulation_util as sim_util
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.ImSim.image_linear_solve import ImageLinearFit
import lenstronomy.Util.param_util as param_util
from lenstronomy.PointSource.point_source import PointSource
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LightModel.light_model import LightModel
from lenstronomy.Workflow.psf_fitting import PsfFitting
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.ImSim.MultiBand.single_band_multi_model import SingleBandMultiModel
import lenstronomy.Util.image_util as image_util


class TestPSFIteration(object):
    """Tests the source model routines."""

    def setup_method(self):
        # data specifics
        sigma_bkg = 0.01  # background noise per pixel
        exp_time = 100  # exposure time (arbitrary units, flux per pixel is in units #photons/exp_time unit)
        num_pix = 100  # cutout pixel size
        delta_pix = 0.05  # pixel size in arcsec (area per pixel = delta_pix**2)
        fwhm = 0.3  # full width half max of PSF

        # PSF specification

        kwargs_data = sim_util.data_configure_simple(
            num_pix, delta_pix, exp_time, sigma_bkg
        )
        data_class = ImageData(**kwargs_data)
        sigma = util.fwhm2sigma(fwhm)
        x_grid, y_grid = util.make_grid(num_pix=31, delta_pix=0.05)
        from lenstronomy.LightModel.Profiles.gaussian import Gaussian

        gaussian = Gaussian()
        kernel_point_source = gaussian.function(
            x_grid, y_grid, amp=1.0, sigma=sigma, center_x=0, center_y=0
        )
        kernel_point_source /= np.sum(kernel_point_source)
        kernel_point_source = util.array2image(kernel_point_source)
        psf_error_map = np.zeros_like(kernel_point_source)
        self.kwargs_psf = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source,
            "psf_variance_map": psf_error_map,
        }

        psf_class = PSF(**self.kwargs_psf)

        # 'EXERNAL_SHEAR': external shear
        kwargs_shear = {
            "gamma1": 0.01,
            "gamma2": 0.01,
        }  # gamma_ext: shear strength, psi_ext: shear angel (in radian)
        phi, q = 0.2, 0.8
        e1, e2 = param_util.phi_q2_ellipticity(phi, q)
        kwargs_spemd = {
            "theta_E": 1.0,
            "gamma": 1.8,
            "center_x": 0,
            "center_y": 0,
            "e1": e1,
            "e2": e2,
        }

        lens_model_list = ["SPEP", "SHEAR"]
        self.kwargs_lens = [kwargs_spemd, kwargs_shear]
        lens_model_class = LensModel(lens_model_list=lens_model_list)
        # list of light profiles (for lens and source)
        # 'SERSIC': spherical Sersic profile
        kwargs_sersic = {
            "amp": 1.0,
            "R_sersic": 0.1,
            "n_sersic": 2,
            "center_x": 0,
            "center_y": 0,
        }
        # 'SERSIC_ELLIPSE': elliptical Sersic profile
        phi, q = 0.2, 0.9
        e1, e2 = param_util.phi_q2_ellipticity(phi, q)
        kwargs_sersic_ellipse = {
            "amp": 1.0,
            "R_sersic": 0.6,
            "n_sersic": 7,
            "center_x": 0,
            "center_y": 0,
            "e1": e1,
            "e2": e2,
        }

        lens_light_model_list = ["SERSIC"]
        self.kwargs_lens_light = [kwargs_sersic]
        lens_light_model_class = LightModel(light_model_list=lens_light_model_list)
        source_model_list = ["SERSIC_ELLIPSE"]
        self.kwargs_source = [kwargs_sersic_ellipse]
        source_model_class = LightModel(light_model_list=source_model_list)
        self.kwargs_ps = [
            {"ra_source": 0.0, "dec_source": 0.0, "source_amp": 10.0}
        ]  # quasar point source position in the source plane and intrinsic brightness
        point_source_class = PointSource(
            point_source_type_list=["SOURCE_POSITION"], fixed_magnification_list=[True]
        )

        kwargs_numerics = {
            "supersampling_factor": 3,
            "supersampling_convolution": False,
            "compute_mode": "regular",
            "point_source_supersampling_factor": 3,
        }
        imageModel = ImageModel(
            data_class,
            psf_class,
            lens_model_class,
            source_model_class,
            lens_light_model_class,
            point_source_class,
            kwargs_numerics=kwargs_numerics,
        )
        image_sim = sim_util.simulate_simple(
            imageModel,
            self.kwargs_lens,
            self.kwargs_source,
            self.kwargs_lens_light,
            self.kwargs_ps,
        )
        data_class.update_data(image_sim)
        self.imageModel = ImageLinearFit(
            data_class,
            psf_class,
            lens_model_class,
            source_model_class,
            lens_light_model_class,
            point_source_class,
            kwargs_numerics=kwargs_numerics,
        )

        self.psf_fitting = PsfFitting(self.imageModel)
        self.kwargs_params = {
            "kwargs_lens": self.kwargs_lens,
            "kwargs_source": self.kwargs_source,
            "kwargs_lens_light": self.kwargs_lens_light,
            "kwargs_ps": self.kwargs_ps,
        }

    def test_update_psf(self):
        fwhm = 0.5
        sigma = util.fwhm2sigma(fwhm)
        x_grid, y_grid = util.make_grid(num_pix=31, delta_pix=0.05)
        from lenstronomy.LightModel.Profiles.gaussian import Gaussian

        gaussian = Gaussian()
        kernel_point_source = gaussian.function(
            x_grid, y_grid, amp=1.0, sigma=sigma, center_x=0, center_y=0
        )
        kernel_point_source /= np.sum(kernel_point_source)
        kernel_point_source = util.array2image(kernel_point_source)
        kwargs_psf = {"psf_type": "PIXEL", "kernel_point_source": kernel_point_source}

        kwargs_psf_iter = {
            "stacking_method": "median",
            "error_map_radius": 0.5,
            "new_procedure": True,
        }

        kwargs_psf_return, improved_bool, error_map = self.psf_fitting.update_psf(
            kwargs_psf, self.kwargs_params, **kwargs_psf_iter
        )
        assert improved_bool
        kernel_new = kwargs_psf_return["kernel_point_source"]
        kernel_true = self.kwargs_psf["kernel_point_source"]
        kernel_old = kwargs_psf["kernel_point_source"]
        diff_old = np.sum((kernel_old - kernel_true) ** 2)
        diff_new = np.sum((kernel_new - kernel_true) ** 2)
        assert diff_old > diff_new

        # test STARRED
        try:
            import starred

            run_starred_test = True
        except:
            run_starred_test = False
        if run_starred_test:
            self.psf_fitting._image_model_class.Data._C_D[42, 70] = (
                -1
            )  # introducing one negative value in one of the noise maps cutouts to test warning message
            kwargs_psf_iter_starred = {
                "stacking_method": "median",
                "error_map_radius": 0.5,
                "psf_iter_factor": 1.0,
                "psf_symmetry": 2,  # to test warning message
                "corner_symmetry": 2,  # to test warning message
                "new_procedure": False,
                "use_starred": True,
                "kwargs_starred": {
                    "verbose": False,
                    "lambda_scales": 3,
                    "lambda_hf": 3,
                },
            }

            kwargs_psf_return_starred, improved_bool_starred, error_map_starred = (
                self.psf_fitting.update_psf(
                    kwargs_psf, self.kwargs_params, **kwargs_psf_iter_starred
                )
            )
            assert improved_bool_starred
            kernel_new_starred = kwargs_psf_return_starred["kernel_point_source"]
            diff_new_starred = np.sum((kernel_new_starred - kernel_true) ** 2)

            # print(diff_new_starred, diff_new, diff_old)
            assert diff_old > diff_new_starred

    def test_calc_corner_mask(self):
        kernel_old = np.ones((101, 101))
        nsymmetry = 4
        corner_mask = self.psf_fitting.calc_cornermask(len(kernel_old), nsymmetry)
        assert corner_mask[corner_mask].size == 0

        nsymmetry = 6
        corner_mask = self.psf_fitting.calc_cornermask(len(kernel_old), nsymmetry)
        assert corner_mask[corner_mask].size < kernel_old.size
        assert corner_mask[corner_mask].size > 0

    def test_combine_psf_corner(self):
        ## start kernel
        kernel_old = np.ones((101, 101))
        test_updated_kernel = copy.deepcopy(kernel_old)
        ##allow the residuals to have different normaliztions
        kernel_list_new = [
            test_updated_kernel * 2,
            test_updated_kernel,
            test_updated_kernel * 4,
            test_updated_kernel,
        ]
        nsymmetry = 6
        corner_mask = self.psf_fitting.calc_cornermask(len(kernel_old), nsymmetry)
        updated_psf = self.psf_fitting.combine_psf(
            kernel_list_new,
            kernel_old,
            factor=1.0,
            stacking_option="median",
            symmetry=nsymmetry,
            corner_symmetry=1,
            corner_mask=corner_mask,
        )
        ##maybe a better criteria here for floats?
        assert abs(updated_psf.max() - updated_psf.min()) < 1e-10
        updated_psf = self.psf_fitting.combine_psf(
            kernel_list_new,
            kernel_old,
            factor=1.0,
            stacking_option="median",
            symmetry=nsymmetry,
            corner_symmetry=2,
            corner_mask=corner_mask,
        )
        assert abs(updated_psf.max() - updated_psf.min()) < 1e-10

    def test_update_iterative(self):
        fwhm = 0.5
        sigma = util.fwhm2sigma(fwhm)
        x_grid, y_grid = util.make_grid(num_pix=31, delta_pix=0.05)
        from lenstronomy.LightModel.Profiles.gaussian import Gaussian

        gaussian = Gaussian()
        kernel_point_source = gaussian.function(
            x_grid, y_grid, amp=1.0, sigma=sigma, center_x=0, center_y=0
        )
        kernel_point_source /= np.sum(kernel_point_source)
        kernel_point_source = util.array2image(kernel_point_source)
        kwargs_psf = {"psf_type": "PIXEL", "kernel_point_source": kernel_point_source}
        kwargs_psf_iter = {
            "stacking_method": "median",
            "psf_symmetry": 2,
            "psf_iter_factor": 0.2,
            "block_center_neighbour": 0.1,
            "error_map_radius": 0.5,
            "new_procedure": True,
        }

        kwargs_params = copy.deepcopy(self.kwargs_params)
        kwargs_ps = kwargs_params["kwargs_ps"]
        del kwargs_ps[0]["source_amp"]
        print(kwargs_params["kwargs_ps"])
        kwargs_psf_new = self.psf_fitting.update_iterative(
            kwargs_psf, kwargs_params, **kwargs_psf_iter
        )
        kernel_new = kwargs_psf_new["kernel_point_source"]
        kernel_true = self.kwargs_psf["kernel_point_source"]
        kernel_old = kwargs_psf["kernel_point_source"]
        diff_old = np.sum((kernel_old - kernel_true) ** 2)
        diff_new = np.sum((kernel_new - kernel_true) ** 2)
        assert diff_old > diff_new
        assert diff_new < 0.01
        assert "psf_variance_map" in kwargs_psf_new

        kwargs_psf_new = self.psf_fitting.update_iterative(
            kwargs_psf,
            kwargs_params,
            num_iter=3,
            no_break=True,
            keep_psf_variance_map=True,
        )
        kernel_new = kwargs_psf_new["kernel_point_source"]
        kernel_true = self.kwargs_psf["kernel_point_source"]
        kernel_old = kwargs_psf["kernel_point_source"]
        diff_old = np.sum((kernel_old - kernel_true) ** 2)
        diff_new = np.sum((kernel_new - kernel_true) ** 2)
        assert diff_old > diff_new
        assert diff_new < 0.01

    def test_mask_point_source(self):
        ra_image, dec_image, amp = self.imageModel.PointSource.point_source_list(
            self.kwargs_ps, self.kwargs_lens
        )
        print(ra_image, dec_image, amp)
        x_grid, y_grid = self.imageModel.Data.pixel_coordinates
        x_grid = util.image2array(x_grid)
        y_grid = util.image2array(y_grid)
        radius = 0.5
        mask_point_source = self.psf_fitting.mask_point_source(
            ra_image, dec_image, x_grid, y_grid, radius, i=0
        )
        assert mask_point_source[10, 10] == 1


class TestPSFIterationOld(object):
    """Tests the source model routines."""

    def setup_method(self):
        # data specifics
        sigma_bkg = 0.01  # background noise per pixel
        exp_time = 100  # exposure time (arbitrary units, flux per pixel is in units #photons/exp_time unit)
        num_pix = 100  # cutout pixel size
        delta_pix = 0.05  # pixel size in arcsec (area per pixel = delta_pix**2)
        fwhm = 0.3  # full width half max of PSF

        # PSF specification

        kwargs_data = sim_util.data_configure_simple(
            num_pix, delta_pix, exp_time, sigma_bkg
        )
        data_class = ImageData(**kwargs_data)
        sigma = util.fwhm2sigma(fwhm)
        x_grid, y_grid = util.make_grid(num_pix=31, delta_pix=0.05)
        from lenstronomy.LightModel.Profiles.gaussian import Gaussian

        gaussian = Gaussian()
        kernel_point_source = gaussian.function(
            x_grid, y_grid, amp=1.0, sigma=sigma, center_x=0, center_y=0
        )
        kernel_point_source /= np.sum(kernel_point_source)
        kernel_point_source = util.array2image(kernel_point_source)
        psf_error_map = np.zeros_like(kernel_point_source)
        self.kwargs_psf = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source,
            "psf_variance_map": psf_error_map,
        }

        psf_class = PSF(**self.kwargs_psf)

        # 'EXERNAL_SHEAR': external shear
        kwargs_shear = {
            "gamma1": 0.01,
            "gamma2": 0.01,
        }  # gamma_ext: shear strength, psi_ext: shear angel (in radian)
        phi, q = 0.2, 0.8
        e1, e2 = param_util.phi_q2_ellipticity(phi, q)
        kwargs_spemd = {
            "theta_E": 1.0,
            "gamma": 1.8,
            "center_x": 0,
            "center_y": 0,
            "e1": e1,
            "e2": e2,
        }

        lens_model_list = ["SPEP", "SHEAR"]
        self.kwargs_lens = [kwargs_spemd, kwargs_shear]
        lens_model_class = LensModel(lens_model_list=lens_model_list)
        # list of light profiles (for lens and source)
        # 'SERSIC': spherical Sersic profile
        kwargs_sersic = {
            "amp": 1.0,
            "R_sersic": 0.1,
            "n_sersic": 2,
            "center_x": 0,
            "center_y": 0,
        }
        # 'SERSIC_ELLIPSE': elliptical Sersic profile
        phi, q = 0.2, 0.9
        e1, e2 = param_util.phi_q2_ellipticity(phi, q)
        kwargs_sersic_ellipse = {
            "amp": 1.0,
            "R_sersic": 0.6,
            "n_sersic": 7,
            "center_x": 0,
            "center_y": 0,
            "e1": e1,
            "e2": e2,
        }

        lens_light_model_list = ["SERSIC"]
        self.kwargs_lens_light = [kwargs_sersic]
        lens_light_model_class = LightModel(light_model_list=lens_light_model_list)
        source_model_list = ["SERSIC_ELLIPSE"]
        self.kwargs_source = [kwargs_sersic_ellipse]
        source_model_class = LightModel(light_model_list=source_model_list)
        self.kwargs_ps = [
            {"ra_source": 0.0, "dec_source": 0.0, "source_amp": 10.0}
        ]  # quasar point source position in the source plane and intrinsic brightness
        point_source_class = PointSource(
            point_source_type_list=["SOURCE_POSITION"], fixed_magnification_list=[True]
        )

        kwargs_numerics = {
            "supersampling_factor": 3,
            "supersampling_convolution": False,
            "compute_mode": "regular",
            "point_source_supersampling_factor": 3,
        }
        imageModel = ImageModel(
            data_class,
            psf_class,
            lens_model_class,
            source_model_class,
            lens_light_model_class,
            point_source_class,
            kwargs_numerics=kwargs_numerics,
        )
        image_sim = sim_util.simulate_simple(
            imageModel,
            self.kwargs_lens,
            self.kwargs_source,
            self.kwargs_lens_light,
            self.kwargs_ps,
        )
        data_class.update_data(image_sim)
        self.imageModel = ImageLinearFit(
            data_class,
            psf_class,
            lens_model_class,
            source_model_class,
            lens_light_model_class,
            point_source_class,
            kwargs_numerics=kwargs_numerics,
        )

        self.psf_fitting = PsfFitting(self.imageModel)
        self.kwargs_params = {
            "kwargs_lens": self.kwargs_lens,
            "kwargs_source": self.kwargs_source,
            "kwargs_lens_light": self.kwargs_lens_light,
            "kwargs_ps": self.kwargs_ps,
        }

    def test_update_psf(self):
        fwhm = 0.5
        sigma = util.fwhm2sigma(fwhm)
        x_grid, y_grid = util.make_grid(num_pix=31, delta_pix=0.05)
        from lenstronomy.LightModel.Profiles.gaussian import Gaussian

        gaussian = Gaussian()
        kernel_point_source = gaussian.function(
            x_grid, y_grid, amp=1.0, sigma=sigma, center_x=0, center_y=0
        )
        kernel_point_source /= np.sum(kernel_point_source)
        kernel_point_source = util.array2image(kernel_point_source)
        kwargs_psf = {"psf_type": "PIXEL", "kernel_point_source": kernel_point_source}

        kwargs_psf_iter = {
            "stacking_method": "median",
            "error_map_radius": 0.5,
            "new_procedure": False,
        }

        kwargs_psf_return, improved_bool, error_map = self.psf_fitting.update_psf(
            kwargs_psf, self.kwargs_params, **kwargs_psf_iter
        )
        assert improved_bool
        kernel_new = kwargs_psf_return["kernel_point_source"]
        kernel_true = self.kwargs_psf["kernel_point_source"]
        kernel_old = kwargs_psf["kernel_point_source"]
        diff_old = np.sum((kernel_old - kernel_true) ** 2)
        diff_new = np.sum((kernel_new - kernel_true) ** 2)
        assert diff_old > diff_new

    def test_update_iterative(self):
        fwhm = 0.5
        sigma = util.fwhm2sigma(fwhm)
        x_grid, y_grid = util.make_grid(num_pix=31, delta_pix=0.05)
        from lenstronomy.LightModel.Profiles.gaussian import Gaussian

        gaussian = Gaussian()
        kernel_point_source = gaussian.function(
            x_grid, y_grid, amp=1.0, sigma=sigma, center_x=0, center_y=0
        )
        kernel_point_source /= np.sum(kernel_point_source)
        kernel_point_source = util.array2image(kernel_point_source)
        kwargs_psf = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source,
            "kernel_point_source_init": kernel_point_source,
        }
        kwargs_psf_iter = {
            "stacking_method": "median",
            "psf_symmetry": 2,
            "psf_iter_factor": 0.2,
            "block_center_neighbour": 0.1,
            "error_map_radius": 0.5,
            "new_procedure": False,
            "no_break": False,
            "verbose": True,
            "keep_psf_variance_map": False,
        }

        kwargs_params = copy.deepcopy(self.kwargs_params)
        kwargs_ps = kwargs_params["kwargs_ps"]
        del kwargs_ps[0]["source_amp"]
        print(kwargs_params["kwargs_ps"])
        kwargs_psf_new = self.psf_fitting.update_iterative(
            kwargs_psf, kwargs_params, **kwargs_psf_iter
        )
        kernel_new = kwargs_psf_new["kernel_point_source"]
        kernel_true = self.kwargs_psf["kernel_point_source"]
        kernel_old = kwargs_psf["kernel_point_source"]
        diff_old = np.sum((kernel_old - kernel_true) ** 2)
        diff_new = np.sum((kernel_new - kernel_true) ** 2)
        assert diff_old > diff_new
        assert diff_new < 0.01
        assert "psf_variance_map" in kwargs_psf_new

        kwargs_psf_new = self.psf_fitting.update_iterative(
            kwargs_psf,
            kwargs_params,
            num_iter=3,
            no_break=True,
            keep_psf_variance_map=True,
        )
        kernel_new = kwargs_psf_new["kernel_point_source"]
        kernel_true = self.kwargs_psf["kernel_point_source"]
        kernel_old = kwargs_psf["kernel_point_source"]
        diff_old = np.sum((kernel_old - kernel_true) ** 2)
        diff_new = np.sum((kernel_new - kernel_true) ** 2)
        assert diff_old > diff_new
        assert diff_new < 0.01


class TestAnalyticPSFFitting(object):
    """Tests the PSO-based analytic PSF fitting branch of PsfFitting.update_psf /
    update_iterative, dispatched via psf_type == 'ANALYTIC'."""

    def setup_method(self):
        np.random.seed(41)
        self.true_kwargs_psf_analytic = {
            "fwhm_core": 0.05,
            "fwhm_halo": 0.3,
            "strehl": 0.4,
            "e1_halo": 0.05,
            "e2_halo": -0.03,
        }
        num_pix, delta_pix, exp_time, sigma_bkg = 41, 0.03, 20000, 0.0005
        kwargs_data = sim_util.data_configure_simple(
            num_pix, delta_pix, exp_time, sigma_bkg
        )
        data_class = ImageData(**kwargs_data)

        true_psf = PSF(
            psf_type="ANALYTIC",
            psf_model="AO_GAUSSIAN_CORE_HALO",
            kernel_num_pix=num_pix,
            pixel_size=delta_pix,
            kwargs_psf_analytic_init=self.true_kwargs_psf_analytic,
        )
        point_source_class = PointSource(
            point_source_type_list=["UNLENSED"], fixed_magnification_list=[False]
        )
        self.kwargs_ps = [{"ra_image": [0.0], "dec_image": [0.0], "point_amp": [1.0]}]
        kwargs_numerics = {"supersampling_factor": 1}

        image_model_true = ImageModel(
            data_class,
            true_psf,
            point_source_class=point_source_class,
            kwargs_numerics=kwargs_numerics,
        )
        model_noiseless = image_model_true.image(kwargs_ps=self.kwargs_ps)
        img_noisy = (
            model_noiseless
            + image_util.add_poisson(model_noiseless, exp_time)
            + image_util.add_background(model_noiseless, sigma_bkg)
        )
        kwargs_data["image_data"] = img_noisy

        self.wrong_kwargs_psf_analytic_init = {
            "fwhm_core": 0.08,
            "fwhm_halo": 0.5,
            "strehl": 0.6,
            "e1_halo": 0.0,
            "e2_halo": 0.0,
        }
        self.kwargs_psf_wrong = {
            "psf_type": "ANALYTIC",
            "psf_model": "AO_GAUSSIAN_CORE_HALO",
            "kernel_num_pix": num_pix,
            "kwargs_psf_analytic_init": self.wrong_kwargs_psf_analytic_init,
        }
        multi_band_list = [[kwargs_data, self.kwargs_psf_wrong, kwargs_numerics]]
        kwargs_model = {
            "point_source_model_list": ["UNLENSED"],
            "fixed_magnification_list": [False],
        }
        self.image_model = SingleBandMultiModel(
            multi_band_list, kwargs_model, band_index=0
        )
        self.kwargs_params = {"kwargs_ps": self.kwargs_ps}
        self.psf_fitting = PsfFitting(image_model_class=self.image_model)

    def test_update_psf_analytic(self):
        kwargs_psf_new, logL_after, error_map = self.psf_fitting.update_psf(
            self.kwargs_psf_wrong,
            self.kwargs_params,
            kwargs_psf_optimizer={"verbose": False},
        )
        assert kwargs_psf_new["psf_type"] == "ANALYTIC"
        assert kwargs_psf_new["psf_model"] == "AO_GAUSSIAN_CORE_HALO"
        for name, true_value in self.true_kwargs_psf_analytic.items():
            npt.assert_almost_equal(
                kwargs_psf_new["kwargs_psf_analytic_init"][name], true_value, decimal=1
            )
        assert np.isfinite(logL_after)

    def test_update_iterative_analytic(self):
        kwargs_psf_final = self.psf_fitting.update_iterative(
            self.kwargs_psf_wrong,
            kwargs_params=self.kwargs_params,
            num_iter=1,
            verbose=False,
            kwargs_psf_optimizer={"verbose": False},
        )
        assert kwargs_psf_final["psf_type"] == "ANALYTIC"
        # PIXEL-specific bookkeeping keys should not leak into an ANALYTIC result
        assert "psf_variance_map" not in kwargs_psf_final
        assert "kernel_point_source_init" not in kwargs_psf_final
        for name, true_value in self.true_kwargs_psf_analytic.items():
            npt.assert_almost_equal(
                kwargs_psf_final["kwargs_psf_analytic_init"][name], true_value, decimal=1
            )


if __name__ == "__main__":
    pytest.main()


class TestMoffatCoreHaloPSFFitting(object):
    """The Moffat core + halo model through the same ANALYTIC branch of
    PsfFitting.update_psf. Its parameters are partly degenerate (core and halo can
    trade light), so the test checks the fitted kernel and the fit quality rather than
    each parameter."""

    def setup_method(self):
        np.random.seed(42)
        self.psf_model = "MOFFAT_CORE_HALO"
        # H-band OSIRIS bounds (see MoffatCoreHalo's docstring), passed explicitly
        self.kwargs_lower = {"fwhm_core": 0.03, "fwhm_ratio": 0.25, "beta_core": 0.6, "core_frac": 0.0, "beta_halo": 0.25, "e1_halo": -0.6, "e2_halo": -0.6}
        self.kwargs_upper = {"fwhm_core": 0.07, "fwhm_ratio": 20.0, "beta_core": 12.0, "core_frac": 0.8, "beta_halo": 3.0, "e1_halo": 0.6, "e2_halo": 0.6}
        self.true_kwargs = {
            "fwhm_core": 0.05,
            "fwhm_ratio": 9.0,
            "beta_core": 2.5,
            "core_frac": 0.25,
            "beta_halo": 1.3,
            "e1_halo": 0.03,
            "e2_halo": -0.02,
        }
        num_pix, delta_pix, exp_time, sigma_bkg = 41, 0.02, 20000, 0.0005
        self.num_pix, self.delta_pix = num_pix, delta_pix
        kwargs_data = sim_util.data_configure_simple(
            num_pix, delta_pix, exp_time, sigma_bkg
        )
        true_psf = PSF(
            psf_type="ANALYTIC",
            psf_model=self.psf_model,
            kernel_num_pix=num_pix,
            pixel_size=delta_pix,
            kwargs_psf_analytic_init=self.true_kwargs,
        )
        self.true_kernel = true_psf.kernel_point_source
        point_source_class = PointSource(
            point_source_type_list=["UNLENSED"], fixed_magnification_list=[False]
        )
        self.kwargs_ps = [{"ra_image": [0.0], "dec_image": [0.0], "point_amp": [1.0]}]
        kwargs_numerics = {"supersampling_factor": 1}
        model = ImageModel(
            ImageData(**kwargs_data),
            true_psf,
            point_source_class=point_source_class,
            kwargs_numerics=kwargs_numerics,
        ).image(kwargs_ps=self.kwargs_ps)
        kwargs_data["image_data"] = (
            model
            + image_util.add_poisson(model, exp_time)
            + image_util.add_background(model, sigma_bkg)
        )
        start = {
            name: 0.5 * (self.kwargs_lower[name] + self.kwargs_upper[name])
            for name in self.kwargs_lower
        }
        self.kwargs_psf_start = {
            "psf_type": "ANALYTIC",
            "psf_model": self.psf_model,
            "kernel_num_pix": num_pix,
            "kwargs_psf_analytic_init": start,
        }
        image_model = SingleBandMultiModel(
            [[kwargs_data, self.kwargs_psf_start, kwargs_numerics]],
            {
                "point_source_model_list": ["UNLENSED"],
                "fixed_magnification_list": [False],
            },
            band_index=0,
        )
        self.psf_fitting = PsfFitting(image_model_class=image_model)

    def test_update_psf_moffat_core_halo(self):
        kwargs_psf_new, logL_after, _ = self.psf_fitting.update_psf(
            self.kwargs_psf_start,
            {"kwargs_ps": self.kwargs_ps},
            kwargs_psf_optimizer={
                "verbose": False,
                "kwargs_lower": self.kwargs_lower,
                "kwargs_upper": self.kwargs_upper,
            },
        )
        assert kwargs_psf_new["psf_model"] == self.psf_model
        fitted = kwargs_psf_new["kwargs_psf_analytic_init"]
        for name in self.kwargs_lower:
            assert self.kwargs_lower[name] <= fitted[name] <= self.kwargs_upper[name]
        assert fitted["beta_halo"] <= fitted["beta_core"]
        kernel = PSF(
            psf_type="ANALYTIC",
            psf_model=self.psf_model,
            kernel_num_pix=self.num_pix,
            pixel_size=self.delta_pix,
            kwargs_psf_analytic_init=fitted,
        ).kernel_point_source
        # reduced chi2 consistent with the noise (0.98 at this seed)
        assert -2 * logL_after / self.num_pix**2 < 1.1
        # fitted kernel within 5% of the true peak everywhere (3.6% at this seed: a
        # single Powell start lands on an equally good, partly degenerate solution)
        assert np.max(np.abs(kernel - self.true_kernel)) < 0.05 * self.true_kernel.max()

    def test_constraint_violating_start_raises(self):
        kwargs_psf = copy.deepcopy(self.kwargs_psf_start)
        kwargs_psf["kwargs_psf_analytic_init"]["beta_halo"] = 3.0
        kwargs_psf["kwargs_psf_analytic_init"]["beta_core"] = 2.0
        with pytest.raises(ValueError):
            self.psf_fitting.update_psf(
                kwargs_psf,
                {"kwargs_ps": self.kwargs_ps},
                kwargs_psf_optimizer={"verbose": False},
            )

    def test_constraint_penalty(self):
        # a start on the constraint boundary, with the true beta_halo above every
        # allowed beta_core: the fit must keep beta_halo <= beta_core
        kwargs_psf = copy.deepcopy(self.kwargs_psf_start)
        kwargs_psf["kwargs_psf_analytic_init"]["beta_core"] = 1.0
        kwargs_psf["kwargs_psf_analytic_init"]["beta_halo"] = 1.0
        upper = dict(self.kwargs_upper, beta_core=1.1)
        kwargs_psf_new, _, _ = self.psf_fitting.update_psf(
            kwargs_psf,
            {"kwargs_ps": self.kwargs_ps},
            kwargs_psf_optimizer={
                "verbose": False,
                "kwargs_lower": self.kwargs_lower,
                "kwargs_upper": upper,
            },
        )
        fitted = kwargs_psf_new["kwargs_psf_analytic_init"]
        assert fitted["beta_halo"] <= fitted["beta_core"] + 1e-6
