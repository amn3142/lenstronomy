"""Analytic PSF models for ``PSF(psf_type="ANALYTIC", psf_model=...)``.

Each model is a class with ``param_names``, ``lower_limit_default``,
``upper_limit_default`` and a ``kernel(num_pix, delta_pix, **kwargs)`` method, as the
light profiles in lenstronomy.LightModel.Profiles carry their parameter names and
default limits. Models are selected by name::

    PSF(psf_type="ANALYTIC", psf_model="MOFFAT_CORE_HALO", kernel_num_pix=21,
        kwargs_psf_analytic_init={...})

or by passing an instance (e.g. a user-defined ``AnalyticPSFModel``).

The kernel is drawn on a centred grid and normalised to unit sum there, rather than
evaluated with a ``function(x, y, ...)`` like a light profile: the components are
normalised on the kernel grid, which keeps profiles whose total flux diverges (a Moffat
halo with beta <= 1) well defined.

Fit bounds. The ``*_limit_default`` values are deliberately broad. A real fit should
pass bounds derived for the data at hand (e.g. from profiles of fits of the model to a
PSF star or a simulated PSF) through ``kwargs_psf_optimizer``::

    fitting_list = [["psf_iteration", {"num_iter": 1, "kwargs_psf_optimizer": {
        "kwargs_lower": {"fwhm_core": 0.03, ...},
        "kwargs_upper": {"fwhm_core": 0.07, ...},
    }}]]

Elsewhere in lenstronomy, bounds and fixed values of model parameters go through
``kwargs_params`` as [init, sigma, fixed, lower, upper] lists, e.g.
``kwargs_params["lens_light_model"] = [kwargs_init, kwargs_sigma, kwargs_fixed,
kwargs_lower, kwargs_upper]``. The analytic PSF parameters are NOT part of
``kwargs_params``: they are fitted by the separate "psf_iteration" step (see
lenstronomy.Workflow.psf_fitting.PsfFitting.update_psf), which reads its start from
``kwargs_psf["kwargs_psf_analytic_init"]`` and its bounds from ``kwargs_psf_optimizer``.

Constraints. A model may declare inequality constraints between its parameters
(``constraints``: list of (smaller, larger) names, meaning
kwargs[smaller] <= kwargs[larger]). The PSF fit refuses a start that violates them and
adds a penalty of 1e6 x the violation to -logL during the fit, so the result satisfies
them.
"""

import lenstronomy.Util.kernel_util as kernel_util

__all__ = [
    "AnalyticPSFModel",
    "AOGaussianCoreHalo",
    "MoffatCoreHalo",
    "ANALYTIC_PSF_MODELS",
    "create_psf_model",
]


class AnalyticPSFModel(object):
    """Base class: a kernel-drawing function with the names, default bounds and
    constraints of its shape parameters.

    Can be instantiated directly to wrap any kernel function, or subclassed (see
    ``MoffatCoreHalo``).
    """

    def __init__(
        self,
        function,
        param_names,
        lower_limit_default,
        upper_limit_default,
        constraints=None,
    ):
        """

        :param function: callable(num_pix, delta_pix, **kwargs) -> 2d numpy array, with
            the signature of lenstronomy.Util.kernel_util.kernel_gaussian. Must be a
            module-level (importable) callable, not a lambda or closure, so that the
            model can be pickled.
        :param param_names: list of str, names of the free shape parameters (excludes
            num_pix / delta_pix; kernels are centred and normalised to unit sum)
        :param lower_limit_default: dict, name -> default lower bound
        :param upper_limit_default: dict, name -> default upper bound
        :param constraints: list of (smaller, larger) parameter-name pairs, each meaning
            kwargs[smaller] <= kwargs[larger]; None for no constraints
        """
        self.param_names = list(param_names)
        self.lower_limit_default = dict(lower_limit_default)
        self.upper_limit_default = dict(upper_limit_default)
        self.constraints = [tuple(c) for c in (constraints or [])]
        for pair in self.constraints:
            for name in pair:
                if name not in self.param_names:
                    raise ValueError(
                        "constraint %s refers to unknown parameter %s" % (pair, name)
                    )
        self._function = function

    def kernel(self, num_pix, delta_pix, **kwargs):
        """Draws the kernel.

        :param num_pix: number of pixels per axis (odd)
        :param delta_pix: pixel scale of the kernel
        :param kwargs: a value for each name in self.param_names
        :return: 2d numpy array
        """
        return self._function(num_pix, delta_pix, **kwargs)

    def function(self, num_pix, delta_pix, **kwargs):
        """Same as kernel(); kept for code written against the first version of this
        module."""
        return self.kernel(num_pix, delta_pix, **kwargs)

    def constraint_violation(self, kwargs):
        """Total amount by which the constraints are violated (0 if all hold).

        :param kwargs: a value for each name in self.param_names
        :return: float >= 0
        """
        return float(
            sum(
                max(0.0, kwargs[small] - kwargs[large])
                for small, large in self.constraints
            )
        )

    def check_kwargs(self, kwargs):
        """Raises ValueError if a parameter is missing or a constraint is violated.

        :param kwargs: a value for each name in self.param_names
        """
        missing = [n for n in self.param_names if n not in kwargs]
        if missing:
            raise ValueError("missing analytic PSF parameters: %s" % missing)
        for small, large in self.constraints:
            if kwargs[small] > kwargs[large]:
                raise ValueError(
                    "analytic PSF constraint %s <= %s violated: %s = %s > %s = %s"
                    % (small, large, small, kwargs[small], large, kwargs[large])
                )


class AOGaussianCoreHalo(AnalyticPSFModel):
    """Circular Gaussian core + elliptical Gaussian halo, mixed by the core light
    fraction ``strehl`` (kernel_util.ao_psf_kernel).

    Name: "AO_GAUSSIAN_CORE_HALO".
    """

    def __init__(self):
        super(AOGaussianCoreHalo, self).__init__(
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


class MoffatCoreHalo(AnalyticPSFModel):
    """Circular Moffat core + elliptical Moffat halo
    (kernel_util.moffat_core_halo_kernel)::

        P(r) = core_frac M(r; fwhm_core, beta_core)
             + (1 - core_frac) M(r_q; fwhm_ratio fwhm_core, beta_halo),
        M(r; F, beta) = (1 + r^2 / alpha^2)^(-beta), alpha = F / (2 sqrt(2^(1/beta) - 1)),

    each component normalised to unit sum on the kernel grid; r_q is the elliptical
    radius of the halo (lenstronomy e1/e2 convention). core_frac is the fraction of the
    light in the core, not the Strehl ratio. fwhm_core is in arcsec.

    Constraint: beta_halo <= beta_core, so that the halo has the shallower wings and the
    two components cannot swap roles.

    Name: "MOFFAT_CORE_HALO".

    Typical values (Keck AO + OSIRIS, 0.1" spaxels; fits to simulated PSFs built from a
    measured Kp PSF of J0818, and the same PSF scaled to H at a Strehl ratio of ~0.10):

    - fwhm_core 0.04-0.065", fwhm_ratio 7-15, beta_core 1.7-3, core_frac 0.16-0.29,
      beta_halo 1.1-1.4, |e| < 0.05 (the "wide-halo" solution, found in all H fits);
    - an equally good "narrow-halo" solution also exists: fwhm_ratio ~1.3,
      core_frac ~0.11, beta_core ~3.6, beta_halo ~0.7 (found in all K fits).
      Judge fits by chi2 and the encircled light, not by the individual parameters.

    Bounds derived for those data (range where the fit to the true PSF is at most 2x
    worse, widened by one grid step), to pass as kwargs_lower / kwargs_upper:

    - K (Kp): fwhm_core 0.045-0.10", fwhm_ratio 0.2-20, beta_core 0.6-12,
      core_frac 0-0.98, beta_halo 0.25-3, e1_halo / e2_halo -0.6-0.6
    - H:      fwhm_core 0.030-0.070", fwhm_ratio 0.25-20, beta_core 0.6-12,
      core_frac 0-0.80, beta_halo 0.25-3, e1_halo / e2_halo -0.6-0.6

    e.g. for the H set::

        kwargs_psf_optimizer = {
            "kwargs_lower": {"fwhm_core": 0.03, "fwhm_ratio": 0.25, "beta_core": 0.6,
                             "core_frac": 0.0, "beta_halo": 0.25, "e1_halo": -0.6,
                             "e2_halo": -0.6},
            "kwargs_upper": {"fwhm_core": 0.07, "fwhm_ratio": 20.0, "beta_core": 12.0,
                             "core_frac": 0.8, "beta_halo": 3.0, "e1_halo": 0.6,
                             "e2_halo": 0.6},
        }

    For other instruments or bands derive new ones.
    """

    def __init__(self):
        super(MoffatCoreHalo, self).__init__(
            function=kernel_util.moffat_core_halo_kernel,
            param_names=[
                "fwhm_core",
                "fwhm_ratio",
                "beta_core",
                "core_frac",
                "beta_halo",
                "e1_halo",
                "e2_halo",
            ],
            # broad defaults; pass data-specific bounds through kwargs_psf_optimizer
            lower_limit_default={
                "fwhm_core": 0.01,
                "fwhm_ratio": 0.2,
                "beta_core": 0.25,
                "core_frac": 0.0,
                "beta_halo": 0.25,
                "e1_halo": -0.6,
                "e2_halo": -0.6,
            },
            upper_limit_default={
                "fwhm_core": 0.5,
                "fwhm_ratio": 30.0,
                "beta_core": 12.0,
                "core_frac": 1.0,
                "beta_halo": 12.0,
                "e1_halo": 0.6,
                "e2_halo": 0.6,
            },
            constraints=[("beta_halo", "beta_core")],
        )


ANALYTIC_PSF_MODELS = {
    "AO_GAUSSIAN_CORE_HALO": AOGaussianCoreHalo,
    "MOFFAT_CORE_HALO": MoffatCoreHalo,
}


def create_psf_model(psf_model):
    """Returns an analytic PSF model instance.

    :param psf_model: name in ANALYTIC_PSF_MODELS (str), or an AnalyticPSFModel
        instance (returned unchanged)
    :return: AnalyticPSFModel instance
    """
    if isinstance(psf_model, str):
        if psf_model not in ANALYTIC_PSF_MODELS:
            raise ValueError(
                "analytic PSF model %s not supported! Choose one of %s"
                % (psf_model, list(ANALYTIC_PSF_MODELS))
            )
        return ANALYTIC_PSF_MODELS[psf_model]()
    if isinstance(psf_model, AnalyticPSFModel):
        return psf_model
    raise ValueError(
        "psf_model must be a name in %s or an AnalyticPSFModel instance, got %r"
        % (list(ANALYTIC_PSF_MODELS), psf_model)
    )
