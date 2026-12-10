# The Jeffreys prior on σ_φ

This note explains the prior the pipeline puts on the Faraday width σ_φ of a thick (`T`) component: what a Jeffreys prior is, why we use one for σ_φ, and how the code computes it. The short version is in `EXAMPLE.md` §3.3; the code is `JeffreysSigmaPrior` in `scripts/faraday_model.py` and `thick_response_derivative_table` in `scripts/faraday_utils.py`.

---

## 1. What a Jeffreys prior is

For a parameter θ with likelihood $\mathcal{L}(\theta)$, the Jeffreys prior is

$$\pi(\theta) \propto \sqrt{I(\theta)}, \qquad I(\theta) = \mathbb{E}\left[\left(\frac{\partial \ln \mathcal{L}}{\partial \theta}\right)^2\right],$$

where $I(\theta)$ is the Fisher information. $\sqrt{I}$ measures how fast the model's prediction changes with θ in units of the noise, so the Jeffreys prior puts equal prior mass on each step in θ the data could tell apart. Two consequences matter here:

- It doesn't depend on how θ is parameterised: σ_φ, σ_φ² or ln σ_φ all give the same prior.
- It depends on the experiment (which channels and how noisy each is), but not on the measured values. It's a prior, not a fit to the data.

### Why the Fisher information does this

Let the model predict $m_i(\theta)$ in channel $i$. The data are $d_i = m_i(\theta) + n_i$, where the noise $n_i$ is Gaussian with mean 0 and variance $\sigma_i^2$, independent between channels. The log-likelihood is

$$\ln\mathcal{L}(\theta) = -\frac{1}{2}\sum_i \frac{(d_i - m_i(\theta))^2}{\sigma_i^2} + \text{const}.$$

**Step 1: differentiate.** By the chain rule, the derivative of $(d_i - m_i)^2$ with respect to θ is $2(d_i - m_i) \times (-\partial m_i/\partial\theta)$, so

$$\frac{\partial\ln\mathcal{L}}{\partial\theta} = -\frac{1}{2}\sum_i \frac{2(d_i - m_i)}{\sigma_i^2}\left(-\frac{\partial m_i}{\partial\theta}\right) = \sum_i (d_i - m_i)\frac{1}{\sigma_i^2}\frac{\partial m_i}{\partial\theta}.$$

At the true θ, $d_i - m_i = n_i$. Write $a_i = \frac{1}{\sigma_i^2}\frac{\partial m_i}{\partial\theta}$, which is a fixed number for each channel (not random). Then

$$\frac{\partial\ln\mathcal{L}}{\partial\theta} = \sum_i n_i a_i.$$

**Step 2: square it.** A squared sum is a double sum over every pair of channels:

$$\left(\frac{\partial\ln\mathcal{L}}{\partial\theta}\right)^2 = \Big(\sum_i n_i a_i\Big)\Big(\sum_j n_j a_j\Big) = \sum_i\sum_j n_i n_j a_i a_j.$$

**Step 3: average over noise realisations.** The Fisher information is the expectation E[·] of this square, the average over many independent draws of the noise. Only the $n$'s are random, so

$$I(\theta) = E\left[\sum_i\sum_j n_i n_j a_i a_j\right] = \sum_i\sum_j E[n_i n_j] a_i a_j.$$

For two different channels ($i \ne j$) the noise is independent with mean 0, so $E[n_i n_j] = E[n_i]E[n_j] = 0$: every cross term vanishes. For the same channel ($i = j$), $E[n_i^2] = \sigma_i^2$, the variance. Only the $i = j$ terms survive:

$$I(\theta) = \sum_i \sigma_i^2 a_i^2 = \sum_i \sigma_i^2 \frac{1}{\sigma_i^4}\left(\frac{\partial m_i}{\partial\theta}\right)^2 = \sum_i \frac{1}{\sigma_i^2}\left(\frac{\partial m_i}{\partial\theta}\right)^2.$$

So the Fisher information is the sum over channels of the model's slope squared, in units of each channel's noise.

**Step 4: that is how far apart two nearby models are.** Change θ by a small δθ. To first order, each channel moves by

$$\Delta m_i = \frac{\partial m_i}{\partial\theta}\delta\theta.$$

The difference between the two model spectra, in noise units and summed over channels, is

$$\Delta\chi^2 = \sum_i \frac{(\Delta m_i)^2}{\sigma_i^2} = \delta\theta^2 \sum_i \frac{1}{\sigma_i^2}\left(\frac{\partial m_i}{\partial\theta}\right)^2 = I(\theta) \delta\theta^2, \qquad \text{so} \qquad \sqrt{\Delta\chi^2} = \sqrt{I(\theta)} \delta\theta.$$

**Step 5: that is whether the data can tell them apart.** Two facts turn $\sqrt{I} \delta\theta$ into a statement about what the data can distinguish.

*(a) Fitting the wrong value worsens the χ² by Δχ² on average.* Let the data come from θ, so $d_i - m_i(\theta) = n_i$ and $d_i - m_i(\theta + \delta\theta) = n_i - \Delta m_i$. The χ² of the wrong value minus the χ² of the right one is

$$\chi^2(\theta + \delta\theta) - \chi^2(\theta) = \sum_i \frac{(n_i - \Delta m_i)^2 - n_i^2}{\sigma_i^2} = \sum_i \frac{-2 n_i \Delta m_i + (\Delta m_i)^2}{\sigma_i^2}.$$

Averaged over the noise, $E[n_i] = 0$ removes the first term, leaving

$$E\left[\chi^2(\theta + \delta\theta) - \chi^2(\theta)\right] = \sum_i \frac{(\Delta m_i)^2}{\sigma_i^2} = \Delta\chi^2 = I \delta\theta^2.$$

*(b) The 1σ error on θ is $1/\sqrt{I}$.* Let $\hat\theta$ be the best fit and $r_i = d_i - m_i(\hat\theta)$ its residuals. Step a small δ away from it. To first order the model moves by $\frac{\partial m_i}{\partial\theta}\delta$, so the residuals become $r_i - \frac{\partial m_i}{\partial\theta}\delta$ and

$$\chi^2(\hat\theta + \delta) = \sum_i \frac{1}{\sigma_i^2}\left(r_i - \frac{\partial m_i}{\partial\theta}\delta\right)^2.$$

Expand the square:

$$\chi^2(\hat\theta + \delta) = \sum_i \frac{r_i^2}{\sigma_i^2} - 2\delta\sum_i \frac{r_i}{\sigma_i^2}\frac{\partial m_i}{\partial\theta} + \delta^2\sum_i \frac{1}{\sigma_i^2}\left(\frac{\partial m_i}{\partial\theta}\right)^2.$$

Take the three terms in turn:

- The first is $\chi^2_\text{min}$, the χ² of the best fit.
- The second is zero. The best fit minimises χ², so $\partial\chi^2/\partial\theta = -2\sum_i \frac{r_i}{\sigma_i^2}\frac{\partial m_i}{\partial\theta} = 0$ there.
- The third is $I \delta^2$, from Step 3.

So

$$\chi^2(\hat\theta + \delta) = \chi^2_\text{min} + I \delta^2.$$

The likelihood is $\mathcal{L} \propto e^{-\chi^2/2}$, so

$$\mathcal{L}(\hat\theta + \delta) \propto \exp\left(-\frac{I \delta^2}{2}\right).$$

Compare this with a Gaussian of standard deviation $s$, $\exp\left(-\frac{\delta^2}{2 s^2}\right)$. The two match when $\frac{1}{s^2} = I$, that is when

$$s = \frac{1}{\sqrt{I}}.$$

So the likelihood for θ is a Gaussian of width $1/\sqrt{I}$ about the best fit: the 1σ error is $1/\sqrt{I}$. At δ = s, the χ² has risen by $I s^2 = 1$, which is where the Δχ² = 1 rule for 1σ comes from.

It follows that $\sqrt{I} \delta\theta = \delta\theta / s$ is a change in θ measured in error bars, the same number as $\sqrt{\Delta\chi^2}$ in Step 4. Around 1 or more, the data can tell θ and θ + δθ apart; well below 1, they can't.

Turn that around and $\sqrt{I(\theta)}$ counts how many distinguishable models there are per unit θ near θ. A prior ∝ $\sqrt{I}$ therefore gives every distinguishable model the same prior weight. It doesn't spend prior mass on values the data can't separate, and it doesn't starve values the data resolve finely.

For σ_φ that reads directly off the spectrum:

- **Small σ_φ.** The thick component looks like a thin one, and widening it a little barely changes P(λ²): the change goes as σ_φ, not as a constant. Few distinguishable models means little prior mass, falling to zero at σ_φ = 0.
- **σ_φ where the band depolarises the component.** Here a small change in width visibly changes how fast |P| falls across the band. Many distinguishable models means the most prior mass.
- **Large σ_φ.** The component is already depolarised everywhere in the band, so P ≈ 0 and widening it further changes nothing. Again few distinguishable models, so little prior mass.

Because the information depends on which λ² the band covers, the same reasoning puts the peak at different σ_φ for different bands. That's why the prior is computed from your channels (§5).

## 2. Why σ_φ gets a Jeffreys prior

σ_φ has no natural scale on which to be uniform, and the obvious choices change model selection in ways that have nothing to do with the data:

- **Uniform on [0, σ_max].** Most of the prior mass sits at large σ_φ, where a thick component is depolarised across the whole band and the data can't constrain it. The evidence of every `T` model then depends on the arbitrary σ_max.
- **Log-uniform on [σ_min, σ_max].** It needs a lower bound because ln 0 diverges. Earlier versions of the pipeline used σ_min = 3 rad m⁻² (about 1/6 of the L-band RMTF FWHM) to stop a `T` component shrinking into an `S` one, but the evidence still depends on that choice.
- **Near σ_φ → 0** a thick component becomes a thin one, so a `T` model can reproduce an `S` model at no cost. A prior with much mass there double-counts the thin-screen model.

The Jeffreys prior fixes all three using the band itself:

- **It goes to zero linearly as σ_φ → 0.** That's where the model depends only on σ_φ² and so can't distinguish small widths, and a `T` component is degenerate with an `S` one. No lower bound is needed.
- **It falls off once the component is depolarised across the band**, because the data can't tell those widths apart.
- **It peaks where the band is most sensitive to σ_φ.** For a Gaussian (N = 2) that's near $1/(2\lambda^2_\text{max})$, about 6 rad m⁻² over MeerKAT L-band.

So `S` against `T` comparisons measure what the data say rather than what the prior bounds say.

**In short, the advantages are:**
1. **No arbitrary bounds drive the evidence.** The prior's shape comes from the channels, not from a σ_min or σ_max you chose.
2. **The S/T degeneracy is handled naturally.** A `T` model can't win by imitating an `S` model, because the prior vanishes as σ_φ → 0. No hard cutoff is needed.
3. **The Occam penalty is honest.** Prior mass sits where the band can measure σ_φ, so a `T` model is only penalised for widths the data could actually rule out.
4. **It's the same in any parameterisation** (σ_φ, σ_φ² or ln σ_φ).
5. **Evidences are comparable.** With the shared grid file (§5), every epoch and model uses the same prior.

The cost: for slab-like (large N) components the tail falls only as 1/σ_φ, so σ_max still sets some of the prior mass (§3).

### Only σ_φ, and conditional on N

We don't use the joint Jeffreys prior over every parameter of a component. That would couple σ_φ to p₀, ψ₀, φ_peak and N, change their priors, and in general be improper. Instead:

- p₀, ψ₀, φ_peak and N keep their own priors (`P0_PRIOR`, `PSI_0_PRIOR`, the RM-CLEAN φ range and `N_PRIOR` in `source_config.py`).
- σ_φ gets the Jeffreys prior for σ_φ alone, with the other parameters held fixed. Section 3 shows that p₀, ψ₀ and φ_peak drop out of it, but N doesn't.
- So it's a conditional prior, π(σ_φ | N). It's normalised separately at every N, so integrating over σ_φ leaves the N prior unchanged.

## 3. The prior for a super-Gaussian thick component

The FDF of a thick component is a super-Gaussian of order N and width σ_φ, normalised so $\int |F(\phi)| d\phi = p_0$. Its polarisation is

$$P(\lambda^2) = p_0 e^{2i(\psi_0 + \phi_\text{peak}\lambda^2)} g_N(\sigma_\phi\lambda^2),$$

where $g_N(x) = \int f_N(t)\cos(2tx) dt$ is the transform of the unit-width profile $f_N(t) = e^{-|t|^N/2}/C_N$ (unit integral). Because the profile is symmetric, $g_N$ is real.

Write $x = \sigma_\phi\lambda^2$. By the chain rule, $\partial g_N/\partial\sigma_\phi = \lambda^2   dg_N/dx$, so $\partial P_i/\partial\sigma_\phi = p_0 e^{2i(\psi_0 + \phi_\text{peak}\lambda_i^2)} \lambda_i^2 (dg_N/dx)$. With Gaussian noise of variance $\sigma_{Q,i}^2$ and $\sigma_{U,i}^2$ in channel $i$, the Fisher information for σ_φ is

$$I(\sigma_\phi) = \sum_i w_i \left|\frac{\partial P_i}{\partial \sigma_\phi}\right|^2 = p_0^2 \sum_i w_i \lambda_i^4 \left(\frac{dg_N}{dx}\right)^2_{x = \sigma_\phi\lambda_i^2}, \qquad w_i = \frac{2}{\sigma_{Q,i}^2 + \sigma_{U,i}^2}.$$

This is exact when $\sigma_Q = \sigma_U$ in each channel. The phase factor has modulus 1 and p₀² is a constant, so both drop out on normalisation:

$$\boxed{\pi(\sigma_\phi \mid N) \propto \Big[\sum_i w_i \lambda_i^4 \left(\frac{dg_N}{dx}\right)^2_{x = \sigma_\phi\lambda_i^2}\Big]^{1/2}, \qquad 0 \le \sigma_\phi \le \sigma_\text{max}}$$

The prior depends only on the channels $\lambda_i^2$, the shape of the weights $w_i$ (not their scale), N and σ_max.

**By default the weights are uniform**, $w_i = 1$ for every channel. The default `JEFFREYS_CHANNELS` is the shared grid file, which stores uniform weights, so the noise doesn't enter the prior at all and the question of σ_Q against σ_U doesn't arise. The noise weights $w_i = 2/(\sigma_Q^2 + \sigma_U^2)$ are only used with `JEFFREYS_CHANNELS = 'observation'` (and in simulations, which switch to it). See §5 for the trade-off.

The derivative of the response is

$$\frac{dg_N}{dx} = -4\int_0^\infty t f_N(t) \sin(2tx) dt,$$

which depends only on N and x, not on the band. Three limits explain the prior's shape:

| Case | $dg_N/dx$ | Prior |
|---|---|---|
| σ_φ → 0 (any N) | $\approx -4\langle t^2\rangle x$ | $\propto \sigma_\phi$: zero at σ_φ = 0, rising linearly |
| N = 2 (Gaussian) | $-4x e^{-2x^2}$ | $\propto \sigma_\phi [\sum_i w_i \lambda_i^8 e^{-4\sigma_\phi^2\lambda_i^4}]^{1/2}$: peaks near $1/(2\lambda^2_\text{max})$, then falls exponentially |
| large N (slab-like) | $\sim \cos(2x)/x$ | tail falls only as $1/\sigma_\phi$ |

The last row is why σ_max matters. For slab-like components the tail isn't normalisable on its own, so σ_max sets how much prior mass sits at large widths. `scripts/setup_lambda_sq_properties.py` sets it to `SIGMA_PHI_FACTOR` (2) × W_max of the widest band, where W_max ≈ 0.67 (1/λ²_min + 1/λ²_max) is the widest Faraday-thick structure the band is sensitive to (Rudnick & Cotton 2023).

## 4. How we compute it

Apart from N = 2, $dg_N/dx$ has no closed form, so the prior is computed numerically on a grid. It's computed once per fit setup, before sampling, and is the same for every likelihood call. Nothing is fitted or estimated from the data: the grid is just a way to evaluate the boxed formula above.

**What a node is.** A node is one grid point where the prior is computed exactly. Evaluating the formula is too slow to do at every sampler step, so the code computes it once at a fixed set of values and builds a lookup table:

- **N nodes.** 64 values of N, spaced evenly in log N across the N prior.
- **σ_φ nodes.** 2048 values of σ_φ, spaced evenly from 0 to σ_max.
- **The table.** The prior at all 64 × 2048 combinations.

When the sampler asks for an N or σ_φ that falls between nodes, which it nearly always does, the value is interpolated from the neighbouring nodes. More nodes make the table finer and slower to build. The defaults are far finer than the prior's own structure, so interpolation adds a negligible error.

The $dg_N/dx$ table in §4.1 works the same way, with 4096 x nodes.

### 4.1 Tabulating $dg_N/dx$ (`thick_response_derivative_table`)

- **x grid.** 4096 points, evenly spaced on $[0, x_\text{max}]$ with $x_\text{max} = \sigma_\text{max} \lambda^2_\text{max}$, the largest σ_φ λ² any channel can reach.
- **t grid.** One shared grid for every N, integrated with the trapezoid rule:
  - It runs to $t_\text{max} = 80^{1/N_\text{min}}$, where the profile has fallen below $e^{-40}$ for the smallest N.
  - Its step is $\min(\pi/(16 x_\text{max}),\ 1/(40 N_\text{max}))$. That resolves $\sin(2tx)$ at the largest x and the sharp profile edge of the largest N.
- **Output.** A table of $dg_N/dx$ of shape (N nodes × 4096). The N = 2 row reproduces $-4x e^{-2x^2}$, which is a useful check.

### 4.2 The prior on (N, σ_φ) nodes (`JeffreysSigmaPrior`)

| Setting (`source_config.py`) | Default | Role |
|---|---|---|
| `JEFFREYS_N_NODES` | 64 | N nodes, log-spaced over the `N_PRIOR` range (one node if N is fixed) |
| `JEFFREYS_SIG_NODES` | 2048 | σ_φ nodes, evenly spaced on [0, σ_max] |
| `SIGMA_PHI_PRIOR` | `('jeffreys', σ_max, JEFFREYS_CHANNELS)` | σ_max and which channels to use (§5) |

At each N node, the code:
1. Interpolates the $dg_N/dx$ table at $\sigma_\phi\lambda_i^2$ for every σ_φ node and every channel.
2. Forms the density $[\sum_i w_i\lambda_i^4 (dg_N/dx)^2]^{1/2}$.
3. Integrates it with the trapezoid rule to get the CDF, then normalises the density and CDF to 1.

The result is one tabulated pdf and CDF per N node.

### 4.3 Drawing σ_φ during sampling

dynesty samples the unit cube, and the prior transform maps each coordinate to a parameter:

1. N is drawn first, from its own prior.
2. σ_φ is then drawn by inverting the CDF at that N (`JeffreysSigmaPrior.ppf`). For an N between two nodes, the code inverts both neighbouring CDFs at the same unit value u and interpolates the two σ_φ values linearly in log N. Because it interpolates quantiles rather than densities, the draw stays monotonic in u.
3. Draws are floored at 10⁻⁶ σ_max, because σ_φ = 0 is singular for the model.

The density used for plots (`JeffreysSigmaPrior.pdf`) is interpolated between N nodes in the same log-N way.

The table is built once per distinct (σ_max, channels, N range) and shared by every thick component that uses it, so a `TTT` model costs the same as a `T` model.

## 5. Which channels: `JEFFREYS_CHANNELS`

The sum in §3 needs a set of channels and weights. `JEFFREYS_CHANNELS` in `source_config.py` chooses them:

| Choice | Channels | Weights | Effect |
|---|---|---|---|
| Grid file (default): `files/<SOURCE_DIR>/<SOURCE_DIR>_lambda_sq_grid.txt` | The union of the channels the fit flagging keeps in every epoch, written by `scripts/setup_lambda_sq_properties.py` | Uniform | Every epoch and every model gets the same prior |
| `'observation'` | Each epoch's own flagged channels | $2/(\sigma_Q^2+\sigma_U^2)$ | Matches each epoch exactly, but the prior differs a little between epochs |

The grid file is the default because evidences are only comparable between fits that use the same priors. Uniform weights are an approximation: they ignore per-channel noise differences, which mostly change the prior where the band edges are noisy. With either choice:

- **Range check.** A fit stops if its data's λ² range falls outside the grid file's λ² range.
- **Simulations.** `scripts/faraday_simulate.py` switches to `'observation'` whenever it simulates channels that aren't your data's, such as MeerKAT bands. It still uses σ_max from `SIGMA_PHI_PRIOR`.

## 6. Checks and diagnostics

- **Every fit.** `<epoch>_sigma_phi_prior.png` plots the prior used at a few N. When a grid file was used, the same prior on the epoch's own channels is overlaid dashed.
- **Results JSON.** The prior's settings are saved under `sigma_phi_jeffreys`: the channels, the grid file's SHA-256, the number of channels, the λ² range, σ_max, the N range and the node counts.
- **`tools/compare_models.py`.** It refuses to compare models of one epoch whose thick components used different σ_φ priors.
- **`tools/plot_sigma_phi_prior.py`.** With no fitting, it plots the grid-file prior against each epoch's own-channel prior and prints the largest CDF difference per epoch and N. Use it to check that the shared grid is a fair stand-in for every epoch.
- **`scripts/setup_lambda_sq_properties.py`.** It plots the prior on each band and on the combined channels at the new σ_max, in `plots/prior_calibration_diagnostics/channels_and_sigma_phi_prior.png`.

## 7. Caveats

- **Conditional, not joint.** π(σ_φ | N) is the Jeffreys prior for σ_φ alone, with the other parameters held fixed. It's not invariant under reparameterisations that mix σ_φ with N or the amplitude.
- **σ_max still matters for slab-like components**, because of the 1/σ_φ tail (§3). Comparing evidences between fits with different σ_max isn't meaningful, and `compare_models.py` catches that within an epoch.
- **Interpolation.** With 64 N nodes over 2–50 and 2048 σ_φ nodes, interpolation errors are far below the prior's own width. Raise `JEFFREYS_N_NODES` / `JEFFREYS_SIG_NODES` if you widen `N_PRIOR` or σ_max a lot.
- **Uniform-weight grid against real noise.** If some epochs have strongly non-uniform noise across the band, check `tools/plot_sigma_phi_prior.py`. If the CDF differences are large, consider `'observation'`, accepting that the prior then differs between epochs.

### Reference

Jeffreys H., 1946, *Proc. R. Soc. Lond. A*, 186, 453. Rudnick L., Cotton W. D., 2023, arXiv:2304.02728.
