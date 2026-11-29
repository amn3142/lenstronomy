# Fitting an AO PSF with the Moffat core + halo model

This guide is for applying the analytic Moffat core + halo PSF to a new data set, for example a white-light image of a
lensed quasar from a Keck/OSIRIS data cube. Everything needed is on the `aopsf` branch of this repository. The worked
example is `examples/fit_moffat_core_halo_psf.py`: run it first and read it alongside this guide.

## Setup

```bash
git clone -b aopsf git@github.com:amn3142/lenstronomy.git lenstronomy_aopsf
cd lenstronomy_aopsf
pip install -e .            # or put this directory first on PYTHONPATH
python -m pytest -q test/test_Util/test_kernel_util.py test/test_Data/test_psf.py test/test_Workflow/test_psf_fitting.py
python examples/fit_moffat_core_halo_psf.py     # about 4 min; writes moffat_core_halo_psf_example.png
```

Check that `import lenstronomy; lenstronomy.__file__` points at this checkout and not at a pip-installed lenstronomy.
The model does not exist in the released versions.

## The model

`lenstronomy.Util.kernel_util.moffat_core_halo_kernel(num_pix, delta_pix, fwhm_core, fwhm_ratio, beta_core,
core_frac, beta_halo, e1_halo, e2_halo)`:

```
P(r) = core_frac · M(r; fwhm_core, beta_core) + (1 − core_frac) · M(r_q; fwhm_ratio · fwhm_core, beta_halo)
M(r; F, β) = (1 + r²/α²)^(−β),   α = F / (2 sqrt(2^(1/β) − 1))
```

- Each component is normalised to unit sum on the kernel grid.
- The halo is elliptical, using lenstronomy's e1/e2 convention with the modulus capped at 0.99.
- `core_frac` is the fraction of the light in the core, **not** the Strehl ratio.
- `fwhm_core` is in arcsec. `fwhm_ratio` is the halo FWHM divided by the core FWHM.

`lenstronomy.Data.psf_analytic_model` provides two `AnalyticPSFModel` instances, each with default fit bounds:

| Parameter | `MOFFAT_CORE_HALO_PSF_MODEL_K` | `MOFFAT_CORE_HALO_PSF_MODEL_H` |
|---|---|---|
| fwhm_core, arcsec | 0.045–0.10 | 0.030–0.070 |
| fwhm_ratio | 0.2–20 | 0.25–20 |
| beta_core | 0.6–12 | 0.6–12 |
| core_frac | 0–0.98 | 0–0.80 |
| beta_halo | 0.25–3 | 0.25–3 |
| e1_halo, e2_halo | ±0.6 | ±0.6 |

**These bounds are specific to the simulations they came from:** Keck AO with OSIRIS 0.1″ spaxels, with K-band PSFs
from a measured J0818 Kp PSF and H-band PSFs scaled from it to a Strehl ratio of about 0.10. They are not general
defaults. For a new data set, derive bounds as described below and pass them in.

## The procedure

### 1. Set up the data and numerics

- Build `kwargs_data` with the image and a correct noise map. If the white light is a median of cube slices, the
  noise of a median is not that of a mean: measure it, for example by Monte Carlo over the slices.
- If the PSF core is narrower than about 2 pixels, which is the case for AO at 0.1″, render the point sources with a
  super-sampled kernel:
  ```python
  kwargs_numerics = {"supersampling_factor": 1, "point_source_supersampling_factor": 9}
  ```
  The ANALYTIC PSF evaluates the model directly on the finer grid.
- Choose `kernel_num_pix`, the kernel width in data pixels. Make it large enough to contain the halo: the simulations
  used 21 pixels = 2.1″.

### 2. Set up the PSF

```python
from lenstronomy.Data.psf_analytic_model import MOFFAT_CORE_HALO_PSF_MODEL_H as PSF_MODEL

kwargs_psf = {
    "psf_type": "ANALYTIC",
    "psf_model": PSF_MODEL,
    "kernel_num_pix": 21,
    "kwargs_psf_analytic_init": {...},  # start: a fit to a PSF star if you have one, else mid-bounds
}
```

### 3. Alternate the position and PSF fits

The image positions and the PSF are correlated: a PSF fitted to slightly wrong positions compensates for them. In
the example, the PSF fit with the true positions recovers the true PSF, but with positions first fitted using the
starting PSF it does not. So alternate the two fits for at least 3 rounds and check that χ² stops improving:

```python
positions = [["PSO", {...}], ["SIMPLEX", {"n_iterations": 400}]]
psf_step = ["psf_iteration", {"num_iter": 1, "kwargs_psf_optimizer": {
    "kwargs_lower": {...}, "kwargs_upper": {...},   # your bounds, overriding the model's defaults
}}]
fit.fit_sequence(positions + 3 * ([psf_step] + positions))
```

### 4. Use several starts for the PSF

`psf_iteration` (`PsfFitting.update_psf`) runs **one** bounded Powell fit from the current PSF. The likelihood has
several local minima, so in each round call `PsfFitting.update_psf` from several starts and keep the best:
- the current PSF;
- about 8 or more Latin-hypercube points spread over the bounds.

Section 3 of the example does exactly this. The MPM simulations used 24 starts in the first round.

### 5. Get the fluxes

The point-source amplitudes are linear parameters. `FittingSequence.best_fit()` does **not** fill them in, so
recompute them with `SingleBandMultiModel(...).image_linear_solve(kwargs_ps=...)`, which fills `point_amp` in place.
The example's `linear_solve()` does this.

## Deriving bounds for a new data set

The rule used so far: never guess bounds. Derive them from fits of this model to a known PSF:

1. Get the best reference PSF you have: a PSF star observed with the same set-up, or a simulated PSF for the same
   band, Strehl ratio and pixel scale.
2. Fit the 7-parameter model to it directly, by least squares on the kernel. Use many starts: there are often two
   equally good solutions (see below).
3. Profile each parameter: fix it on a grid and refit the others. Each range is where the residual stays at most 2×
   its minimum, widened by one grid step. If every value on the grid passes, use the grid edge.
4. Pass the resulting ranges as `kwargs_lower` / `kwargs_upper` in `kwargs_psf_optimizer`, or build your own
   `AnalyticPSFModel` with them.

After fitting, check whether any parameter sits on a bound. If one does, the bounds are too tight for these data, or
the model is missing something.

## What to check

- **χ² per pixel near 1.** If you have simulations with a known PSF, compare with χ² for the true PSF and positions:
  in the example, 1.02 for the fit against 1.00 for the truth.
- **The light profile, not the individual parameters.** The parameters trade off against each other:
  - in the example, the fitted core FWHM is 0.035″ against a true 0.05″, but the light within 0.05″ / 0.1″ / 0.2″ of
    the centre matches to within 0.005;
  - fits to simulated AO PSFs found two equally good solutions, a narrow halo (halo/core FWHM about 1.3, core_frac
    about 0.11) and a wide halo (halo/core FWHM 7–15, core_frac 0.2–0.3).
- **Flux ratios against the noise-only scatter.** In simulations, compare with the flux ratios from the true PSF.
  - With several exposures, the spread of the per-exposure flux ratios, std/√N, gives an uncertainty.
  - In the dithered OSIRIS simulations, its coverage in K matched the t distribution with N − 1 dof.
  - In H, the cases with uncertainties of 0.2–0.6% showed a common bias of about 0.3–0.8%, which std/√N doesn't
    capture.

## Known limitations

- **halo β < core β is not enforced** in `moffat_core_halo_kernel` or the bounds. The MPM pipeline enforced it with a
  χ² penalty. If your fits swap the roles of core and halo, add a penalty or reparameterise.
- **Multiple dithered exposures:** the MPM pipeline fitted one PSF per exposure, with one shared image layout plus a
  (dx, dy) shift per exposure, in a custom script (`fitAlignPSF.py`, not in this repository). lenstronomy's
  multi-band set-up can give each exposure its own ANALYTIC PSF, but tying positions across exposures with free
  shifts is not built in here. For one image, or a stacked image, the example is complete.
- **Speed:** a 7-parameter Powell fit with a 9× super-sampled kernel takes a few seconds per start on a 40 × 40 image.
  With 9 starts and 3 rounds, expect a few minutes per image.
