"""Fit one Moffat core + halo PSF per exposure to several dithered exposures of a
quadruply imaged quasar, with one shared layout of image positions and a coordinate
shift for each exposure.

The same structure as the single-exposure example (fit_moffat_core_halo_psf.py), for N
exposures:

- each exposure is one entry of multi_band_list with its own ANALYTIC PSF
  ("MOFFAT_CORE_HALO");
- the four image positions (kwargs_ps) are shared by all exposures;
- each exposure except the reference (exposure 0) has a coordinate shift, sampled as
  kwargs_special["kwargs_offsets"] (kwargs_constraints "multi_band_offset": True); the
  rotation phi_rot is held at 0;
- "multi-linear" solves the four amplitudes and a uniform sky (a UNIFORM light profile)
  separately in each exposure.

The fit alternates two steps until a round improves the total chi^2 by less than
ROUND_TOL (at most MAX_ROUNDS rounds):

  1. PSF step: each exposure's 7 PSF parameters, with the positions and shifts fixed
     (PsfFitting.update_psf, a bounded Powell fit). Round 1 uses N_STARTS Latin-hypercube
     starts; later rounds the previous best plus the first 4 of those starts. The best
     is polished by repeating the fit from it until chi^2 improves by less than 0.5.
  2. Alignment step: the 8 position and 2 (N - 1) shift parameters together, with the
     PSFs fixed: FittingSequence "SIMPLEX" with method "Powell", the bounds passed to the
     optimizer ("bounded": True), repeated until chi^2 improves by less than 0.5.

usage: python examples/fit_moffat_core_halo_psf_multi_exposure.py [n_starts=24]
Writes moffat_core_halo_psf_multi_exposure_example.png in the current directory.
"""

import copy
import sys
import time

import numpy as np
from scipy.stats import qmc

import lenstronomy.Util.image_util as image_util
import lenstronomy.Util.simulation_util as sim_util
from lenstronomy.Data.psf import PSF
from lenstronomy.Data.psf_analytic_model import create_psf_model
from lenstronomy.ImSim.MultiBand.single_band_multi_model import SingleBandMultiModel
from lenstronomy.Workflow.fitting_sequence import FittingSequence
from lenstronomy.Workflow.psf_fitting import PsfFitting

N_STARTS = int(sys.argv[1]) if len(sys.argv) > 1 else 24
ROUND_TOL = 10.0  # stop when a round improves the total chi^2 by less than this
MAX_ROUNDS = 6
POLISH_TOL = 0.5  # repeat a fit from its result until chi^2 improves by less than this
np.random.seed(2)

PSF_MODEL = "MOFFAT_CORE_HALO"
NAMES = create_psf_model(PSF_MODEL).param_names
# H-band OSIRIS bounds from the simulations (see the MoffatCoreHalo docstring); derive
# your own for other data.
KWARGS_LOWER = {"fwhm_core": 0.03, "fwhm_ratio": 0.25, "beta_core": 0.6,
                "core_frac": 0.0, "beta_halo": 0.25, "e1_halo": -0.6, "e2_halo": -0.6}
KWARGS_UPPER = {"fwhm_core": 0.07, "fwhm_ratio": 20.0, "beta_core": 12.0,
                "core_frac": 0.8, "beta_halo": 3.0, "e1_halo": 0.6, "e2_halo": 0.6}
LO = np.array([KWARGS_LOWER[n] for n in NAMES])
HI = np.array([KWARGS_UPPER[n] for n in NAMES])
KWARGS_PSF_OPTIMIZER = {"kwargs_lower": KWARGS_LOWER, "kwargs_upper": KWARGS_UPPER,
                        "verbose": False}

# --- 1. simulate N dithered exposures ------------------------------------------------
n_exp = 4
num_pix, delta_pix = 40, 0.1  # OSIRIS 0.1" spaxels
exp_time, sigma_bkg = 600.0, 0.05
kernel_num_pix = 21  # kernel size in data pixels (2.1"); rendered at 189 x 189 sub-pixels
ss = 9  # point-source super-sampling factor
kwargs_numerics = {"supersampling_factor": 1, "point_source_supersampling_factor": ss}

# a different true PSF in each exposure (wide-halo H-band-like values)
true_psf_kwargs = [
    {"fwhm_core": 0.050, "fwhm_ratio": 10.0, "beta_core": 2.0, "core_frac": 0.25,
     "beta_halo": 1.30, "e1_halo": 0.02, "e2_halo": 0.03},
    {"fwhm_core": 0.055, "fwhm_ratio": 9.0, "beta_core": 2.2, "core_frac": 0.22,
     "beta_halo": 1.25, "e1_halo": -0.01, "e2_halo": 0.02},
    {"fwhm_core": 0.045, "fwhm_ratio": 11.0, "beta_core": 1.9, "core_frac": 0.28,
     "beta_halo": 1.35, "e1_halo": 0.03, "e2_halo": -0.02},
    {"fwhm_core": 0.060, "fwhm_ratio": 8.0, "beta_core": 2.4, "core_frac": 0.20,
     "beta_halo": 1.20, "e1_halo": 0.00, "e2_halo": 0.04},
]
ra_true = np.array([0.62, -0.55, 0.21, -0.18])
dec_true = np.array([0.31, 0.12, -0.66, 0.58])
amp_true = np.array([400.0, 370.0, 300.0, 160.0])  # counts / s
sky_true = [0.02, 0.05, 0.03, 0.04]  # counts / s / pixel
# coordinate shift of each exposure relative to exposure 0, arcsec (dithers of a few
# tenths of a pixel to ~2 pixels)
true_offsets = [{}] + [
    {"ra_shift": dx, "dec_shift": dy, "phi_rot": 0.0}
    for dx, dy in [(0.153, -0.071), (-0.087, 0.214), (0.046, 0.128)]
]
kwargs_special_true = {"kwargs_offsets": true_offsets}

kwargs_model = {
    "point_source_model_list": ["UNLENSED"],
    "fixed_magnification_list": [False],
    "lens_light_model_list": ["UNIFORM"],  # sky, solved linearly in each exposure
}


def psf_entry(kw):
    return {"psf_type": "ANALYTIC", "psf_model": PSF_MODEL,
            "kernel_num_pix": kernel_num_pix, "kwargs_psf_analytic_init": dict(kw)}


kwargs_data_list = [
    sim_util.data_configure_simple(num_pix, delta_pix, exp_time, sigma_bkg)
    for _ in range(n_exp)
]
mbl_true = [[kd, psf_entry(p), kwargs_numerics] for kd, p in zip(kwargs_data_list, true_psf_kwargs)]
kwargs_ps_true = [{"ra_image": ra_true, "dec_image": dec_true, "point_amp": amp_true}]
for e in range(n_exp):
    model = SingleBandMultiModel(mbl_true, kwargs_model, band_index=e, linear_solver=False).image(
        kwargs_ps=kwargs_ps_true, kwargs_lens_light=[{"amp": sky_true[e]}],
        kwargs_special=kwargs_special_true,
    )
    kwargs_data_list[e]["image_data"] = (
        model + image_util.add_poisson(model, exp_time) + image_util.add_background(model, sigma_bkg)
    )

# --- 2. starting values and bounds -----------------------------------------------------
# On real data: starting positions from a peak finder (labelled A-D) and starting shifts
# from the dither pattern or a cross-correlation. Here: the truth plus 0.02" scatter.
ra0 = ra_true + np.random.normal(0, 0.02, 4)
dec0 = dec_true + np.random.normal(0, 0.02, 4)
offsets0 = [{}] + [
    {"ra_shift": o["ra_shift"] + np.random.normal(0, 0.02),
     "dec_shift": o["dec_shift"] + np.random.normal(0, 0.02), "phi_rot": 0.0}
    for o in true_offsets[1:]
]
BOX = 0.15  # positions and shifts bounded to +-1.5 pixels around their starts
kwargs_constraints = {
    "num_point_source_list": [4],
    "multi_band_offset": True,  # sample kwargs_special["kwargs_offsets"]
    "num_bands": n_exp,
    "reference_band": 0,
}
pos_bounds = [
    [{"ra_image": 0.01 * np.ones(4), "dec_image": 0.01 * np.ones(4)}],  # sigma
    [{}],  # fixed
    [{"ra_image": ra0 - BOX, "dec_image": dec0 - BOX}],  # lower
    [{"ra_image": ra0 + BOX, "dec_image": dec0 + BOX}],  # upper
]
# kwargs_offsets: one dict per exposure; the reference exposure has none. phi_rot fixed.
special_bounds = [
    {"kwargs_offsets": [{}] + [{"ra_shift": 0.01, "dec_shift": 0.01}] * (n_exp - 1)},
    {"kwargs_offsets": [{}] + [{"phi_rot": 0.0}] * (n_exp - 1)},
    {"kwargs_offsets": [{}] + [{"ra_shift": o["ra_shift"] - BOX, "dec_shift": o["dec_shift"] - BOX,
                                "phi_rot": 0.0} for o in offsets0[1:]]},
    {"kwargs_offsets": [{}] + [{"ra_shift": o["ra_shift"] + BOX, "dec_shift": o["dec_shift"] + BOX,
                                "phi_rot": 0.0} for o in offsets0[1:]]},
]
lens_light_params = [[{}], [{}], [{}], [{}], [{}]]  # UNIFORM has only the linear amp

# --- 3. helpers --------------------------------------------------------------------------
def chi2_exposure(mbl, e, kwargs_ps, kwargs_special):
    """chi^2 of exposure e, amplitudes and sky solved linearly."""
    im = SingleBandMultiModel(mbl, kwargs_model, band_index=e)
    logL, _ = im.likelihood_data_given_model(
        kwargs_ps=copy.deepcopy(kwargs_ps), kwargs_lens_light=[{}],
        kwargs_special=kwargs_special,
    )
    return -2 * logL


def chi2_total(mbl, kwargs_ps, kwargs_special):
    return sum(chi2_exposure(mbl, e, kwargs_ps, kwargs_special) for e in range(n_exp))


def amplitudes(mbl, e, kwargs_ps, kwargs_special):
    kps = copy.deepcopy(kwargs_ps)
    im = SingleBandMultiModel(mbl, kwargs_model, band_index=e)
    model, _, _, _ = im.image_linear_solve(kwargs_ps=kps, kwargs_lens_light=[{}],
                                           kwargs_special=kwargs_special)
    return model, np.array(kps[0]["point_amp"])


def fit_psf(mbl, e, start, kwargs_ps, kwargs_special):
    """One bounded Powell fit of exposure e's PSF from start; returns (kwargs, chi^2)."""
    psf_fitting = PsfFitting(image_model_class=SingleBandMultiModel(mbl, kwargs_model, band_index=e))
    kw_new, logL, _ = psf_fitting.update_psf(
        psf_entry(start),
        {"kwargs_ps": copy.deepcopy(kwargs_ps), "kwargs_lens_light": [{}],
         "kwargs_special": kwargs_special},
        kwargs_psf_optimizer=KWARGS_PSF_OPTIMIZER,
    )
    return kw_new["kwargs_psf_analytic_init"], -2 * logL


starts = qmc.scale(qmc.LatinHypercube(d=len(NAMES), seed=0).random(N_STARTS), LO, HI)
# the model requires beta_halo <= beta_core: swap the two betas where a start breaks it
ic, ih = NAMES.index("beta_core"), NAMES.index("beta_halo")
swap = starts[:, ih] > starts[:, ic]
starts[swap, ic], starts[swap, ih] = starts[swap, ih].copy(), starts[swap, ic].copy()
starts = [dict(zip(NAMES, s)) for s in starts]

# --- 4. alternate the PSF and alignment steps ----------------------------------------
mbl = [[kd, psf_entry({n: 0.5 * (l + h) for n, l, h in zip(NAMES, LO, HI)}), kwargs_numerics]
       for kd in kwargs_data_list]
kwargs_ps = [{"ra_image": ra0, "dec_image": dec0}]
kwargs_special = {"kwargs_offsets": copy.deepcopy(offsets0)}
psf_best = [None] * n_exp
history = []
t0 = time.time()
for rnd in range(MAX_ROUNDS):
    # PSF step, each exposure separately
    for e in range(n_exp):
        trial = starts if psf_best[e] is None else [psf_best[e]] + starts[:4]
        best = min((fit_psf(mbl, e, s, kwargs_ps, kwargs_special) for s in trial), key=lambda r: r[1])
        while True:  # polish
            again = fit_psf(mbl, e, best[0], kwargs_ps, kwargs_special)
            gain = best[1] - again[1]
            if gain > 0:
                best = again
            if gain < POLISH_TOL:
                break
        psf_best[e] = best[0]
        mbl[e][1] = psf_entry(best[0])
    chi2_psf = chi2_total(mbl, kwargs_ps, kwargs_special)
    # alignment step: shared positions and per-exposure shifts together
    fit = FittingSequence(
        {"multi_band_list": mbl, "multi_band_type": "multi-linear"},
        kwargs_model,
        kwargs_constraints,
        {},
        {
            "point_source_model": [kwargs_ps] + pos_bounds,
            "lens_light_model": lens_light_params,
            "special": [kwargs_special] + special_bounds,
        },
        verbose=False,
    )
    fit.fit_sequence([["SIMPLEX", {"n_iterations": 2000, "method": "Powell", "bounded": True,
                                   "n_repeats": 10, "tol": POLISH_TOL}]])
    result = fit.best_fit()
    kwargs_ps = [{"ra_image": np.array(result["kwargs_ps"][0]["ra_image"]),
                  "dec_image": np.array(result["kwargs_ps"][0]["dec_image"])}]
    kwargs_special = {"kwargs_offsets": result["kwargs_special"]["kwargs_offsets"]}
    total = chi2_total(mbl, kwargs_ps, kwargs_special)
    history.append(total)
    print(f"round {rnd + 1}: total chi2 after PSF step {chi2_psf:.1f}, after alignment {total:.1f}; "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    if len(history) > 1 and history[-2] - total < ROUND_TOL:
        break

# --- 5. report -----------------------------------------------------------------------
n_pix = n_exp * num_pix**2
chi2_true = chi2_total(mbl_true, [{"ra_image": ra_true, "dec_image": dec_true}], kwargs_special_true)
print(f"\nchi2 total: fit {history[-1]:.1f}, true PSFs + positions + shifts {chi2_true:.1f} "
      f"({n_pix} pixels; per pixel {history[-1] / n_pix:.4f} vs {chi2_true / n_pix:.4f})")

pos_err = np.hypot(kwargs_ps[0]["ra_image"] - ra_true, kwargs_ps[0]["dec_image"] - dec_true)
shift_err = [np.hypot(kwargs_special["kwargs_offsets"][e]["ra_shift"] - true_offsets[e]["ra_shift"],
                      kwargs_special["kwargs_offsets"][e]["dec_shift"] - true_offsets[e]["dec_shift"])
             for e in range(1, n_exp)]
print(f"position error A-D, mas: {np.round(1e3 * pos_err, 1)}; shift error exposures 1-{n_exp - 1}, "
      f"mas: {np.round(1e3 * np.array(shift_err), 1)}")


def kernel(kw):
    return PSF(psf_type="ANALYTIC", psf_model=PSF_MODEL, kernel_num_pix=kernel_num_pix,
               pixel_size=delta_pix, kwargs_psf_analytic_init=kw).kernel_point_source_supersampled(ss)


k0 = kernel(true_psf_kwargs[0])
c = (k0.shape[0] - 1) / 2
r = np.hypot(*(np.indices(k0.shape) - c)) * delta_pix / ss
print("\nlight within 0.05\" / 0.1\" / 0.2\" of the kernel centre, true vs fitted")
for e in range(n_exp):
    kt, kf = kernel(true_psf_kwargs[e]), kernel(psf_best[e])
    print(f"  exposure {e}: " + "  ".join(f"{kt[r < R].sum():.3f} / {kf[r < R].sum():.3f}"
                                          for R in (0.05, 0.1, 0.2)))

ratio_true = amp_true[1:] / amp_true[0]
ratios = np.array([amplitudes(mbl, e, kwargs_ps, kwargs_special)[1] for e in range(n_exp)])
ratios = ratios[:, 1:] / ratios[:, :1]
ratios_ref = np.array([amplitudes(mbl_true, e, [{"ra_image": ra_true, "dec_image": dec_true}],
                                  kwargs_special_true)[1] for e in range(n_exp)])
ratios_ref = ratios_ref[:, 1:] / ratios_ref[:, :1]
print("\nflux ratios B/A, C/A, D/A (mean over the exposures; uncertainty = std/sqrt(N))")
for label, rr in [("fit", ratios), ("true PSFs + positions + shifts", ratios_ref)]:
    mean, sem = rr.mean(0), rr.std(0, ddof=1) / np.sqrt(n_exp)
    print(f"  {label}:")
    print(f"    error (recovered - true)/true, %:  {np.round(100 * (mean / ratio_true - 1), 2)}")
    print(f"    uncertainty, % of the true ratio:   {np.round(100 * sem / ratio_true, 2)}")
    print(f"    number of sigma from the truth:     {np.round((mean - ratio_true) / sem, 2)}")
print(f"total time {(time.time() - t0) / 60:.1f} min")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, n_exp, figsize=(3.6 * n_exp, 7.0), constrained_layout=True)
    edges = np.linspace(0, 1.0, 51)
    rc = 0.5 * (edges[1:] + edges[:-1])

    def profile(k):
        return np.array([k[(r >= a) & (r < b)].mean() for a, b in zip(edges[:-1], edges[1:])])

    for e in range(n_exp):
        ax[0, e].semilogy(rc, profile(kernel(true_psf_kwargs[e])), "-", label="true")
        ax[0, e].semilogy(rc, profile(kernel(psf_best[e])), "--", label="fitted")
        ax[0, e].set_title(f"exposure {e}: PSF profile", fontsize=10)
        ax[0, e].set_xlabel("radius [arcsec]", fontsize=9)
        ax[0, e].tick_params(labelsize=8)
        ax[1, e].tick_params(labelsize=8)
        model_e, _ = amplitudes(mbl, e, kwargs_ps, kwargs_special)
        noise = np.sqrt(sigma_bkg**2 + np.abs(model_e) / exp_time)
        im = ax[1, e].imshow((kwargs_data_list[e]["image_data"] - model_e) / noise,
                             origin="lower", cmap="RdBu_r", vmin=-4, vmax=4)
        ax[1, e].set_title(f"exposure {e}: residual / noise", fontsize=10)
    ax[0, 0].set_ylabel("kernel per 0.011\" sub-pixel", fontsize=9)
    ax[0, 0].legend(frameon=False, fontsize=9)
    cb = fig.colorbar(im, ax=ax[1, :].tolist(), shrink=0.8)
    cb.set_label("(data - model) / noise", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.savefig("moffat_core_halo_psf_multi_exposure_example.png", dpi=110)
    print("wrote moffat_core_halo_psf_multi_exposure_example.png")
except ImportError:
    pass
