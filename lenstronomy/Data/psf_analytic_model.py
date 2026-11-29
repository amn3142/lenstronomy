import lenstronomy.Util.kernel_util as kernel_util

__all__ = [
    "AnalyticPSFModel",
    "AO_PSF_MODEL",
    "MOFFAT_CORE_HALO_PSF_MODEL_K",
    "MOFFAT_CORE_HALO_PSF_MODEL_H",
]


class AnalyticPSFModel(object):
    """Bundles a PSF-kernel-generating function together with the names and default
    fit bounds of its shape parameters, as one object.

    This is the unit that gets swapped to change the analytic PSF functional form: the
    same instance is passed as ``kwargs_psf['psf_model']`` when constructing a band's
    PSF() instance, and its ``param_names``/``lower_limit_default``/
    ``upper_limit_default`` are read generically (never hardcoded) wherever the
    analytic PSF is fit. No other lenstronomy code needs to change to switch to a
    different functional form -- only which ``AnalyticPSFModel`` instance a script
    points at.
    """

    def __init__(self, function, param_names, lower_limit_default, upper_limit_default):
        """

        :param function: callable(num_pix, delta_pix, **kwargs) -> 2d numpy array,
            matching the signature convention of
            lenstronomy.Util.kernel_util.kernel_gaussian. Must be a module-level
            (importable) callable -- not a lambda or closure -- to remain picklable
            for disk-based multi_band_list workflows.
        :param param_names: list of str, names of the free shape parameters (excludes
            num_pix/delta_pix; kernels are always centered and unit-flux-normalized)
        :param lower_limit_default: dict, name -> default lower bound
        :param upper_limit_default: dict, name -> default upper bound
        """
        self.param_names = list(param_names)
        self.lower_limit_default = dict(lower_limit_default)
        self.upper_limit_default = dict(upper_limit_default)
        self._function = function

    def function(self, num_pix, delta_pix, **kwargs):
        """

        :param num_pix: number of pixels (odd)
        :param delta_pix: pixel scale
        :param kwargs: values for each name in self.param_names
        :return: 2d numpy array kernel
        """
        return self._function(num_pix, delta_pix, **kwargs)


AO_PSF_MODEL = AnalyticPSFModel(
    function=kernel_util.ao_psf_kernel,
    param_names=["fwhm_core", "fwhm_halo", "strehl", "e1_halo", "e2_halo"],
    lower_limit_default={
        "fwhm_core": 0.01,
        "fwhm_halo": 0.1,
        "strehl": 0.01,
        "e1_halo": -0.6,
        "e2_halo": -0.6,
    },
    upper_limit_default={
        "fwhm_core": 0.3,
        "fwhm_halo": 3.0,
        "strehl": 1.0,
        "e1_halo": 0.6,
        "e2_halo": 0.6,
    },
)


# Moffat core + elliptical Moffat halo (kernel_util.moffat_core_halo_kernel).
# Default bounds for Keck/OSIRIS 0.1" spaxels with Keck AO, in arcsec where dimensional.
# They come from profiles of fits of this model to the true simulated PSFs: each range is
# where the fit residual is at most 2x its minimum, widened by one grid step, or the grid
# edge where every value passed. The K and H sets differ only in the core FWHM and the
# core light fraction. Override per fit with kwargs_lower/kwargs_upper.
_MOFFAT_CORE_HALO_PARAMS = [
    "fwhm_core",
    "fwhm_ratio",
    "beta_core",
    "core_frac",
    "beta_halo",
    "e1_halo",
    "e2_halo",
]

# K band (Kp), from the measured J0818 OSIRIS PSF
MOFFAT_CORE_HALO_PSF_MODEL_K = AnalyticPSFModel(
    function=kernel_util.moffat_core_halo_kernel,
    param_names=_MOFFAT_CORE_HALO_PARAMS,
    lower_limit_default={
        "fwhm_core": 0.045,
        "fwhm_ratio": 0.2,
        "beta_core": 0.6,
        "core_frac": 0.0,
        "beta_halo": 0.25,
        "e1_halo": -0.6,
        "e2_halo": -0.6,
    },
    upper_limit_default={
        "fwhm_core": 0.10,
        "fwhm_ratio": 20.0,
        "beta_core": 12.0,
        "core_frac": 0.98,
        "beta_halo": 3.0,
        "e1_halo": 0.6,
        "e2_halo": 0.6,
    },
)

# H band ([OIII] at 1.632 um), from the J0818 Kp PSF shrunk by lambda_H / lambda_K and
# blended with a 0.5" seeing halo to a Strehl ratio of 0.10
MOFFAT_CORE_HALO_PSF_MODEL_H = AnalyticPSFModel(
    function=kernel_util.moffat_core_halo_kernel,
    param_names=_MOFFAT_CORE_HALO_PARAMS,
    lower_limit_default={
        "fwhm_core": 0.030,
        "fwhm_ratio": 0.25,
        "beta_core": 0.6,
        "core_frac": 0.0,
        "beta_halo": 0.25,
        "e1_halo": -0.6,
        "e2_halo": -0.6,
    },
    upper_limit_default={
        "fwhm_core": 0.070,
        "fwhm_ratio": 20.0,
        "beta_core": 12.0,
        "core_frac": 0.80,
        "beta_halo": 3.0,
        "e1_halo": 0.6,
        "e2_halo": 0.6,
    },
)
