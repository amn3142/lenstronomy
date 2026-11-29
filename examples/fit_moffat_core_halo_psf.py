"""Fit an adaptive-optics PSF with the Moffat core + elliptical Moffat halo model.

Simulates a Keck/OSIRIS-like H-band image of a quadruply imaged quasar (four point
sources, 0.1" pixels, PSF core FWHM ~0.05" = half a pixel), then fits the point-source
positions and fluxes together with the analytic PSF:

  1. a FittingSequence that alternates point-source fits (PSO + SIMPLEX) with the
     standard "psf_iteration" step, which fits the analytic PSF's shape parameters with
     a bounded optimizer from the current PSF (one start);
  2. the same alternation, but with a multi-start PSF fit in each round via
     PsfFitting.update_psf: the parameters are partly degenerate and the likelihood has
     several local minima, so several starts spread over the bounds are safer than one.

Because the core is narrower than a pixel, the point sources are rendered with a
9x super-sampled kernel (kwargs_numerics["point_source_supersampling_factor"] = 9);
the ANALYTIC PSF renders that kernel directly from the model at 0.1"/9.

usage: python examples/fit_moffat_core_halo_psf.py [n_starts=8]
Writes moffat_core_halo_psf_example.png in the current directory.
"""

import copy
import sys
import time

import numpy as np
from scipy.stats import qmc

import lenstronomy.Util.image_util as image_util
import lenstronomy.Util.simulation_util as sim_util
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.Data.psf_analytic_model import create_psf_model
from lenstronomy.ImSim.MultiBand.single_band_multi_model import SingleBandMultiModel
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.PointSource.point_source import PointSource
from lenstronomy.Workflow.fitting_sequence import FittingSequence
from lenstronomy.Workflow.psf_fitting import PsfFitting

N_STARTS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
np.random.seed(1)

PSF_MODEL = "MOFFAT_CORE_HALO"
NAMES = create_psf_model(PSF_MODEL).param_names
# Fit bounds. The model's defaults are deliberately broad; pass bounds derived for your
# data. These are the H-band OSIRIS bounds from the simulations (see the MoffatCoreHalo
# docstring in lenstronomy/Data/psf_analytic_model.py for the K set and how they were
# derived).
KWARGS_LOWER = {"fwhm_core": 0.03, "fwhm_ratio": 0.25, "beta_core": 0.6,
                "core_frac": 0.0, "beta_halo": 0.25, "e1_halo": -0.6, "e2_halo": -0.6}
KWARGS_UPPER = {"fwhm_core": 0.07, "fwhm_ratio": 20.0, "beta_core": 12.0,
                "core_frac": 0.8, "beta_halo": 3.0, "e1_halo": 0.6, "e2_halo": 0.6}
LO = np.array([KWARGS_LOWER[n] for n in NAMES])
HI = np.array([KWARGS_UPPER[n] for n in NAMES])
KWARGS_PSF_OPTIMIZER = {"kwargs_lower": KWARGS_LOWER, "kwargs_upper": KWARGS_UPPER}

# --- 1. simulate ---------------------------------------------------------------------
num_pix, delta_pix = 40, 0.1  # OSIRIS 0.1" spaxels
exp_time, sigma_bkg = 600.0, 0.05
kernel_num_pix = 21  # kernel size in data pixels (2.1"); rendered at 189 x 189 sub-pixels
ss = 9  # point-source super-sampling factor
kwargs_numerics = {"supersampling_factor": 1, "point_source_supersampling_factor": ss}

true_psf_kwargs = {
    "fwhm_core": 0.05,  # arcsec
    "fwhm_ratio": 10.0,  # halo FWHM / core FWHM
    "beta_core": 2.0,
    "core_frac": 0.25,  # fraction of the light in the core (not the Strehl ratio)
    "beta_halo": 1.3,
    "e1_halo": 0.02,
    "e2_halo": 0.03,
}
ra_true = np.array([0.62, -0.55, 0.21, -0.18])
dec_true = np.array([0.31, 0.12, -0.66, 0.58])
amp_true = np.array([400.0, 370.0, 300.0, 160.0])  # counts / s
kwargs_ps_true = [{"ra_image": ra_true, "dec_image": dec_true, "point_amp": amp_true}]

kwargs_data = sim_util.data_configure_simple(num_pix, delta_pix, exp_time, sigma_bkg)
true_psf = PSF(
    psf_type="ANALYTIC",
    psf_model=PSF_MODEL,
    kernel_num_pix=kernel_num_pix,
    pixel_size=delta_pix,
    kwargs_psf_analytic_init=true_psf_kwargs,
)
ps_class = PointSource(["UNLENSED"], fixed_magnification_list=[False])
model = ImageModel(
    ImageData(**kwargs_data),
    true_psf,
    point_source_class=ps_class,
    kwargs_numerics=kwargs_numerics,
).image(kwargs_ps=kwargs_ps_true)
kwargs_data["image_data"] = (
    model
    + image_util.add_poisson(model, exp_time)
    + image_util.add_background(model, sigma_bkg)
)

# --- 2. fit with FittingSequence: point sources, then the PSF, then point sources -----
kwargs_psf_start = {
    "psf_type": "ANALYTIC",
    "psf_model": PSF_MODEL,
    "kernel_num_pix": kernel_num_pix,
    "kwargs_psf_analytic_init": {n: 0.5 * (l + h) for n, l, h in zip(NAMES, LO, HI)},
}
kwargs_model = {
    "point_source_model_list": ["UNLENSED"],
    "fixed_magnification_list": [False],
}
kwargs_constraints = {"num_point_source_list": [4]}
ra0 = ra_true + np.random.normal(0, 0.02, 4)  # starting positions, e.g. from a peak finder
dec0 = dec_true + np.random.normal(0, 0.02, 4)
kwargs_params = {
    "point_source_model": [
        [{"ra_image": ra0, "dec_image": dec0}],  # init
        [{"ra_image": 0.01 * np.ones(4), "dec_image": 0.01 * np.ones(4)}],  # sigma
        [{}],  # fixed
        [{"ra_image": ra0 - 0.1, "dec_image": dec0 - 0.1}],  # lower
        [{"ra_image": ra0 + 0.1, "dec_image": dec0 + 0.1}],  # upper
    ]
}
multi_band_list = [[kwargs_data, kwargs_psf_start, kwargs_numerics]]
fit = FittingSequence(
    {"multi_band_list": multi_band_list, "multi_band_type": "single-band"},
    kwargs_model,
    kwargs_constraints,
    {},
    kwargs_params,
)
# The positions and the PSF are correlated: positions fitted with a wrong PSF are
# slightly off, and a PSF fitted to wrong positions compensates for them. So the fit
# alternates between the two a few times.
N_ROUNDS = 3
positions = [
    ["PSO", {"sigma_scale": 1.0, "n_particles": 40, "n_iterations": 60}],
    ["SIMPLEX", {"n_iterations": 400}],
]
t0 = time.time()
fit.fit_sequence(
    positions
    + N_ROUNDS
    * (
        [["psf_iteration", {"num_iter": 1, "kwargs_psf_optimizer": KWARGS_PSF_OPTIMIZER}]]
        + positions
    )
)
kwargs_result = fit.best_fit()
multi_band_list_one = copy.deepcopy(fit.multi_band_list)
psf_one_start = multi_band_list_one[0][1]["kwargs_psf_analytic_init"]
print(f"FittingSequence (one PSF start per round): {time.time() - t0:.0f} s")

# --- 3. the same, with a multi-start PSF fit in each round ---------------------------
# Several starts spread over the bounds (plus the current PSF) guard against the PSF fit
# stopping in a local minimum; PsfFitting.update_psf fits the PSF with the point sources
# held fixed, and a FittingSequence refits the point sources with the best PSF.
starts = qmc.scale(qmc.LatinHypercube(d=len(NAMES), seed=0).random(N_STARTS), LO, HI)
# the model requires beta_halo <= beta_core: swap the two betas where a start breaks it
ic, ih = NAMES.index("beta_core"), NAMES.index("beta_halo")
swap = starts[:, ih] > starts[:, ic]
starts[swap, ic], starts[swap, ih] = starts[swap, ih].copy(), starts[swap, ic].copy()
multi_band_list_multi = copy.deepcopy(multi_band_list)
kwargs_ps_cur = [{"ra_image": ra0, "dec_image": dec0}]
pos_bounds = kwargs_params["point_source_model"][1:]
t0 = time.time()
for i in range(N_ROUNDS + 1):
    fs = FittingSequence(
        {"multi_band_list": multi_band_list_multi, "multi_band_type": "single-band"},
        kwargs_model,
        kwargs_constraints,
        {},
        {"point_source_model": [kwargs_ps_cur, *pos_bounds]},
    )
    fs.fit_sequence(positions)
    kwargs_final = fs.best_fit()
    kwargs_ps_cur = kwargs_final["kwargs_ps"]
    if i == N_ROUNDS:
        break
    psf_fitting = PsfFitting(
        image_model_class=SingleBandMultiModel(
            multi_band_list_multi, kwargs_model, band_index=0
        )
    )
    current = multi_band_list_multi[0][1]["kwargs_psf_analytic_init"]
    best = None
    for x0 in np.vstack([[current[n] for n in NAMES], starts]):
        kw = dict(kwargs_psf_start, kwargs_psf_analytic_init=dict(zip(NAMES, x0)))
        kw_new, logL, _ = psf_fitting.update_psf(
            kw, {"kwargs_ps": copy.deepcopy(kwargs_ps_cur)}, kwargs_psf_optimizer=dict(KWARGS_PSF_OPTIMIZER, verbose=False)
        )
        if best is None or logL > best[1]:
            best = (kw_new, logL)
    multi_band_list_multi[0][1] = best[0]
    print(f"round {i + 1}: best of {N_STARTS + 1} PSF starts, chi2 per pixel {-2 * best[1] / num_pix**2:.4f}")
psf_multi = multi_band_list_multi[0][1]["kwargs_psf_analytic_init"]
print(f"multi-start fit: {time.time() - t0:.0f} s")

# --- 4. report -----------------------------------------------------------------------
def reduced_chi2(mbl, kwargs_ps):
    """chi2 per pixel of the point-source model (amplitudes solved linearly)."""
    im = SingleBandMultiModel(mbl, kwargs_model, band_index=0)
    logL, _ = im.likelihood_data_given_model(kwargs_ps=copy.deepcopy(kwargs_ps))
    return -2 * logL / num_pix**2


def linear_solve(mbl, kwargs_ps):
    """Model image and point-source amplitudes (solved linearly) for given positions."""
    kwargs_ps = copy.deepcopy(kwargs_ps)
    im = SingleBandMultiModel(mbl, kwargs_model, band_index=0)
    model, _, _, _ = im.image_linear_solve(kwargs_ps=kwargs_ps)  # fills point_amp
    return model, np.array(kwargs_ps[0]["point_amp"])


def kernel(kw):
    return PSF(
        psf_type="ANALYTIC",
        psf_model=PSF_MODEL,
        kernel_num_pix=kernel_num_pix,
        pixel_size=delta_pix,
        kwargs_psf_analytic_init=kw,
    ).kernel_point_source_supersampled(ss)


print("\nPSF parameters:        true     one start   multi-start")
for n in NAMES:
    print(f"  {n:12s} {true_psf_kwargs[n]:10.3f} {psf_one_start[n]:11.3f} {psf_multi[n]:11.3f}")

k_true = kernel(true_psf_kwargs)
c = (k_true.shape[0] - 1) / 2
r = np.hypot(*(np.indices(k_true.shape) - c)) * delta_pix / ss
print("\nlight within r of the kernel centre:   0.05\"   0.1\"   0.2\"")
for label, kw in [("true", true_psf_kwargs), ("one start", psf_one_start), ("multi-start", psf_multi)]:
    k = kernel(kw)
    print(f"  {label:12s}" + "".join(f"{k[r < R].sum():8.3f}" for R in (0.05, 0.1, 0.2)))

mbl_true = copy.deepcopy(multi_band_list_one)
mbl_true[0][1] = dict(kwargs_psf_start, kwargs_psf_analytic_init=true_psf_kwargs)
kwargs_ps_true_pos = [{"ra_image": ra_true, "dec_image": dec_true}]
ratio_true = amp_true[1:] / amp_true[0]
print("\nflux ratios B/A, C/A, D/A: error (recovered - true)/true, %")
print("  (the row with the true PSF and positions shows the error from the noise alone)")
for label, mbl, kps in [
    ("one start", multi_band_list_one, kwargs_result["kwargs_ps"]),
    ("multi-start", multi_band_list_multi, kwargs_final["kwargs_ps"]),
    ("true PSF and positions", mbl_true, kwargs_ps_true_pos),
]:
    _, a = linear_solve(mbl, kps)
    print(f"  {label:24s}", np.round(100 * (a[1:] / a[0] / ratio_true - 1), 2))
print(
    f"\nchi2 per pixel: one start {reduced_chi2(multi_band_list_one, kwargs_result['kwargs_ps']):.3f}, "
    f"multi-start {reduced_chi2(multi_band_list_multi, kwargs_final['kwargs_ps']):.3f}, "
    f"true PSF and positions {reduced_chi2(mbl_true, kwargs_ps_true_pos):.3f}"
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = np.linspace(0, 1.0, 51)
    rc = 0.5 * (edges[1:] + edges[:-1])

    def profile(k):
        return np.array(
            [k[(r >= a) & (r < b)].mean() for a, b in zip(edges[:-1], edges[1:])]
        )

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for label, kw, ls in [
        ("true", true_psf_kwargs, "-"),
        ("one start", psf_one_start, "--"),
        ("multi-start", psf_multi, ":"),
    ]:
        ax[0].semilogy(rc, profile(kernel(kw)), ls, label=label)
    ax[0].set_xlabel("radius [arcsec]")
    ax[0].set_ylabel("kernel per 0.011\" sub-pixel")
    ax[0].legend(frameon=False)
    ax[0].set_title("PSF radial profile")
    model_final, _ = linear_solve(multi_band_list_multi, kwargs_final["kwargs_ps"])
    noise = np.sqrt(sigma_bkg**2 + np.abs(model_final) / exp_time)
    im = ax[1].imshow(
        (kwargs_data["image_data"] - model_final) / noise,
        origin="lower",
        cmap="RdBu_r",
        vmin=-4,
        vmax=4,
    )
    plt.colorbar(im, ax=ax[1], label="(data - model) / noise")
    ax[1].set_title("normalised residual, multi-start fit")
    fig.tight_layout()
    fig.savefig("moffat_core_halo_psf_example.png", dpi=120)
    print("wrote moffat_core_halo_psf_example.png")
except ImportError:
    pass
