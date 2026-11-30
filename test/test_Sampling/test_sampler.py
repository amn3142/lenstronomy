__author__ = "sibirrer"

import pytest
import numpy as np
import numpy.testing as npt
import os
import lenstronomy.Util.simulation_util as sim_util
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.Sampling.likelihood import Likelihood
from lenstronomy.Sampling.parameters import Param
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LightModel.light_model import LightModel
from lenstronomy.Sampling.sampler import Sampler, choose_pool
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.Sampling.Pool.parallelization_util import sampler_logl_worker


class _MiniLikelihood(object):
    param_limits = ([-1.0, -1.0], [1.0, 1.0])

    @staticmethod
    def logL(args):
        return -np.sum(np.asarray(args) ** 2)


class TestSampler(object):
    """Test the fitting sequences."""

    def setup_method(self):
        # data specifics
        sigma_bkg = 0.05  # background noise per pixel
        exp_time = 100  # exposure time (arbitrary units, flux per pixel is in units #photons/exp_time unit)
        num_pix = 10  # cutout pixel size
        delta_pix = 0.1  # pixel size in arcsec (area per pixel = delta_pix**2)
        fwhm = 0.5  # full width half max of PSF

        # PSF specification

        kwargs_data = sim_util.data_configure_simple(
            num_pix, delta_pix, exp_time, sigma_bkg
        )
        data_class = ImageData(**kwargs_data)
        kwargs_psf_gaussian = {
            "psf_type": "GAUSSIAN",
            "fwhm": fwhm,
            "pixel_size": delta_pix,
        }
        psf = PSF(**kwargs_psf_gaussian)
        kwargs_psf = {
            "psf_type": "PIXEL",
            "kernel_point_source": psf.kernel_point_source,
        }
        psf_class = PSF(**kwargs_psf)
        kwargs_spemd = {
            "theta_E": 1.0,
            "gamma": 1.8,
            "center_x": 0,
            "center_y": 0,
            "e1": 0.1,
            "e2": 0.1,
        }

        lens_model_list = ["SPEP"]
        self.kwargs_lens = [kwargs_spemd]
        lens_model_class = LensModel(lens_model_list=lens_model_list)
        kwargs_sersic = {
            "amp": 1.0,
            "R_sersic": 0.1,
            "n_sersic": 2,
            "center_x": 0,
            "center_y": 0,
        }
        # 'SERSIC_ELLIPSE': elliptical Sersic profile
        kwargs_sersic_ellipse = {
            "amp": 1.0,
            "R_sersic": 0.6,
            "n_sersic": 3,
            "center_x": 0,
            "center_y": 0,
            "e1": 0.1,
            "e2": 0.1,
        }

        lens_light_model_list = ["SERSIC"]
        self.kwargs_lens_light = [kwargs_sersic]
        lens_light_model_class = LightModel(light_model_list=lens_light_model_list)
        source_model_list = ["SERSIC_ELLIPSE"]
        self.kwargs_source = [kwargs_sersic_ellipse]
        source_model_class = LightModel(light_model_list=source_model_list)

        kwargs_numerics = {
            "supersampling_factor": 1,
            "supersampling_convolution": False,
            "compute_mode": "regular",
        }
        imageModel = ImageModel(
            data_class,
            psf_class,
            lens_model_class,
            source_model_class,
            lens_light_model_class,
            kwargs_numerics=kwargs_numerics,
        )
        image_sim = sim_util.simulate_simple(
            imageModel, self.kwargs_lens, self.kwargs_source, self.kwargs_lens_light
        )

        data_class.update_data(image_sim)
        kwargs_data["image_data"] = image_sim
        kwargs_data_joint = {
            "multi_band_list": [[kwargs_data, kwargs_psf, kwargs_numerics]],
            "multi_band_type": "single-band",
        }
        self.data_class = data_class
        self.psf_class = psf_class

        kwargs_model = {
            "lens_model_list": lens_model_list,
            "source_light_model_list": source_model_list,
            "lens_light_model_list": lens_light_model_list,
            "fixed_magnification_list": [False],
        }
        self.kwargs_numerics = {"subgrid_res": 1, "psf_subgrid": False}

        kwargs_constraints = {
            "image_plane_source_list": [False] * len(source_model_list)
        }

        kwargs_likelihood = {
            "source_marg": False,
            "image_position_uncertainty": 0.004,
            "source_position_tolerance": None,
            "source_position_sigma": 0.001,
        }
        self.param_class = Param(kwargs_model, **kwargs_constraints)
        self.Likelihood = Likelihood(
            kwargs_data_joint=kwargs_data_joint,
            kwargs_model=kwargs_model,
            param_class=self.param_class,
            **kwargs_likelihood
        )
        self.sampler = Sampler(likelihood_class=self.Likelihood)

    def test_pso(self):
        n_particles = 2
        n_iterations = 2
        result, chain = self.sampler.pso(
            n_particles,
            n_iterations,
            lower_start=None,
            upper_start=None,
            threadCount=1,
            init_pos=None,
            mpi=False,
            print_key="PSO",
        )

        assert len(result) == 16

    def test_mcmc_emcee(self):
        n_walkers = 36
        n_run = 2
        n_burn = 2
        mean_start = self.param_class.kwargs2args(
            kwargs_lens=self.kwargs_lens,
            kwargs_source=self.kwargs_source,
            kwargs_lens_light=self.kwargs_lens_light,
        )
        sigma_start = np.ones_like(mean_start) * 0.1
        samples, dist = self.sampler.mcmc_emcee(
            n_walkers, n_run, n_burn, mean_start, sigma_start, mpi=False
        )
        assert len(samples) == n_walkers * n_run
        assert len(dist) == len(samples)

        # test of backup file
        # 1) run a chain specifiying a backup file name
        backup_filename = "test_mcmc_emcee.h5"
        samples_1, dist_1 = self.sampler.mcmc_emcee(
            n_walkers,
            n_run,
            n_burn,
            mean_start,
            sigma_start,
            mpi=False,
            backend_filename=backup_filename,
            flatten_chains=True,
        )
        assert len(samples_1) == n_walkers * n_run
        # 2) run a chain starting from the backup of previous run
        samples_2, dist_2 = self.sampler.mcmc_emcee(
            n_walkers,
            n_run,
            n_burn,
            mean_start,
            sigma_start,
            mpi=False,
            backend_filename=backup_filename,
            start_from_backend=True,
            flatten_chains=False,
        )

        assert len(samples_2) == len(samples_1) / n_walkers + n_run
        assert np.shape(dist_2)[0] == n_run * 2
        assert np.shape(dist_2)[1] == n_walkers
        assert len(dist_2) == len(samples_2)

        os.remove(backup_filename)  # just remove the backup file created above

    def test_mcmc_zeus(self):
        n_walkers = 36
        n_run = 2
        n_burn = 2
        mean_start = self.param_class.kwargs2args(
            kwargs_lens=self.kwargs_lens,
            kwargs_source=self.kwargs_source,
            kwargs_lens_light=self.kwargs_lens_light,
        )
        sigma_start = np.ones_like(mean_start) * 0.1
        samples, dist = self.sampler.mcmc_zeus(
            n_walkers, n_run, n_burn, mean_start, sigma_start
        )
        assert len(samples) == n_walkers * n_run
        assert len(dist) == len(samples)

        # test of backup file
        backup_filename = "test_mcmc_zeus.h5"
        samples_1, dist_1 = self.sampler.mcmc_zeus(
            n_walkers,
            n_run,
            n_burn,
            mean_start,
            sigma_start,
            backend_filename=backup_filename,
        )
        assert len(samples_1) == n_walkers * n_run

        os.remove(backup_filename)

        # test callbacks
        autocorrelation_callback = True
        splitr_callback = True
        miniter_callback = True

        samples_ac, dist_ac = self.sampler.mcmc_zeus(
            n_walkers,
            n_run,
            n_burn,
            mean_start,
            sigma_start,
            autocorrelation_callback=autocorrelation_callback,
        )
        assert len(samples_ac) == n_walkers * n_run

        # the default nsplits is 2, here we set it to 1 because the test chain is very short
        # i.e. 4/3 != integer; 4/2 = integer
        samples_sp, dist_sp = self.sampler.mcmc_zeus(
            n_walkers,
            n_run,
            n_burn,
            mean_start,
            sigma_start,
            splitr_callback=splitr_callback,
            nsplits=1,
        )
        assert len(samples_sp) == n_walkers * n_run

        samples_mi, dist_mi = self.sampler.mcmc_zeus(
            n_walkers,
            n_run,
            n_burn,
            mean_start,
            sigma_start,
            miniter_callback=miniter_callback,
        )
        assert len(samples_mi) == n_walkers * n_run


def test_pool_and_logl_mpi(monkeypatch):
    calls = []

    class _FakePool(object):
        pass

    def _fake_choose_pool(**kwargs):
        calls.append(kwargs)
        return _FakePool()

    monkeypatch.setattr("lenstronomy.Sampling.sampler.choose_pool", _fake_choose_pool)

    sampler = Sampler(likelihood_class=_MiniLikelihood())
    pool, logl_function = sampler._pool_and_logl(mpi=True, threadCount=8)

    assert isinstance(pool, _FakePool)
    assert logl_function is sampler_logl_worker
    assert calls[0] == {"mpi": True, "processes": 8}


def test_pool_and_logl_multiprocess(monkeypatch):
    calls = []

    class _FakePool(object):
        pass

    def _fake_choose_pool(**kwargs):
        calls.append(kwargs)
        return _FakePool()

    monkeypatch.setattr("lenstronomy.Sampling.sampler.choose_pool", _fake_choose_pool)

    sampler = Sampler(likelihood_class=_MiniLikelihood())
    pool, logl_function = sampler._pool_and_logl(mpi=False, threadCount=4)

    assert isinstance(pool, _FakePool)
    assert logl_function is sampler_logl_worker
    assert calls[0]["mpi"] is False
    assert calls[0]["processes"] == 4
    assert "initializer" in calls[0]
    assert "initargs" in calls[0]


def test_pool_and_logl_serial(monkeypatch):
    calls = []

    class _FakePool(object):
        pass

    def _fake_choose_pool(**kwargs):
        calls.append(kwargs)
        return _FakePool()

    monkeypatch.setattr("lenstronomy.Sampling.sampler.choose_pool", _fake_choose_pool)

    sampler = Sampler(likelihood_class=_MiniLikelihood())
    pool, logl_function = sampler._pool_and_logl(mpi=False, threadCount=1)

    assert isinstance(pool, _FakePool)
    assert calls[0] == {"mpi": False, "processes": 1}
    assert logl_function is sampler.chain.logL


if __name__ == "__main__":
    pytest.main()


class _QuadraticChain(object):
    """Stub likelihood: chi^2 = sum(((x - x0) / s)^2), with box bounds; used to test the
    bounded and repeat options of Sampler.simplex."""

    class _Param(object):
        @staticmethod
        def args2kwargs(args, bijective=False):
            return {}

    def __init__(self, x0, lower, upper):
        self.x0 = np.array(x0, dtype=float)
        self.param_limits = (np.array(lower, dtype=float), np.array(upper, dtype=float))
        self.param = self._Param()
        self.n_calls = 0

    def negativelogL(self, x):
        self.n_calls += 1
        return 0.5 * np.sum((np.array(x) - self.x0) ** 2 / np.array([1.0, 0.01]) ** 2)

    def logL(self, x):
        return -self.negativelogL(x)

    @staticmethod
    def effective_num_data_points(**kwargs):
        return 1


class TestSimplexOptions(object):
    def test_bounded(self):
        # minimum at (3, 0.5) lies outside the box [-1, 1]^2
        for method in ["Powell", "Nelder-Mead"]:
            chain = _QuadraticChain([3.0, 0.5], [-1, -1], [1, 1])
            x = Sampler(likelihood_class=chain).simplex(
                [5.0, 0.0], 1000, method, bounded=True
            )
            assert np.all(x >= -1) and np.all(x <= 1)
            npt.assert_almost_equal(x, [1.0, 0.5], decimal=3)
            # unbounded, the optimizer goes to the minimum outside the box
            x = Sampler(likelihood_class=chain).simplex([5.0, 0.0], 1000, method)
            npt.assert_almost_equal(x, [3.0, 0.5], decimal=3)

    def test_repeats(self):
        # with very few iterations one run does not converge; repeats continue from it
        chain = _QuadraticChain([3.0, 0.5], [-10, -10], [10, 10])
        sampler = Sampler(likelihood_class=chain)
        x1 = sampler.simplex([5.0, 0.0], 5, "Nelder-Mead")
        x5 = sampler.simplex([5.0, 0.0], 5, "Nelder-Mead", n_repeats=50, tol=1e-8)
        assert chain.negativelogL(x5) < chain.negativelogL(x1)
        # the repeats stop early once the gain is below tol
        chain.n_calls = 0
        sampler.simplex([3.0, 0.5], 1000, "Powell", n_repeats=50, tol=0.5)
        n_one = chain.n_calls
        chain.n_calls = 0
        sampler.simplex([3.0, 0.5], 1000, "Powell", n_repeats=1)
        assert n_one == chain.n_calls
        with pytest.raises(ValueError):
            sampler.simplex([0.0, 0.0], 10, "Powell", n_repeats=0)
