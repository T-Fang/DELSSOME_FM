# DELSSOME-FM v2 — architecture

**Scope.** Parcellation fixed at $N = 68$ (Desikan–Killiany). The research claim is model-agnosticism alone: one surrogate that transfers across circuit models without retraining from scratch. Parcellation-agnosticism is deferred, not withdrawn — v1's signed-graph region encoder remains the design for that, and nothing here forecloses it.

**Companion documents.** `docs/generation.md` (what the synthetic corpus contains, from `delssome-fm-poc-generation.md`); `docs/data.md` (the empirical data and the comparison with the original DELSSOME); `delssome-fm-v2-synthetic-model-generation.md` (fuller model survey and later-stage generation rules, not in this repository).

**Status (2026-10-10).** Nothing in this document is implemented yet (build step 8). Where the corpus being generated fixes a quantity used here, the value is noted.

---

## 1. Symbols and shapes

| Symbol | Shape | Meaning |
|---|---|---|
| $N$ | 68 | regions, fixed |
| $V$ | 1–6 | state variables per region, varies by model (corpus: 95% of valid models have $V \le 2$) |
| $P$ | 1–5 | regional free parameters, varies by model (corpus: §9 question 5) |
| $K$ | 1–2 | global free parameters, varies by model |
| $M$ | ~20–180 | nodes in the equation DAG, varies by model (corpus: median 36, 5–95% range 19–67, max 177) |
| $d$ | 128 | transformer width |
| $d_t$ | 128 | template encoder width |
| $k$ | 32 | bilinear FC factorization rank |
| $\Theta$ | $N \times P$ | regional parameter fields |
| $\Psi$ | $K$ | global parameters |
| $C$ | $N \times N$ | structural connectivity |
| $X_{\text{dag}}$ | $M \times 21$ | DAG node features: 15 type one-hot, **2 constant** (sign, $\log_{10}\lvert c\rvert$), 1 parameter index, 1 scope tag, 2 observation |
| $\text{FC}^{\text{emp}}$ | $N \times N$ | empirical functional connectivity |
| $\text{FCD}^{\text{emp}}$ | 100 | empirical FCD, as a CDF at 100 fixed levels |

Indices: $i, j$ over regions; $p$ over regional parameters; $k$ over globals; $v$ over state variables; $m$ over DAG nodes.

---

## 2. Template encoder

A Graphormer over the equation DAG produces per-node embeddings.

$$H_{\text{tmpl}} = \text{Graphormer}(X_{\text{dag}}, A_{\text{dag}}) \;\in\; \mathbb{R}^{M \times d_t}$$

Four readouts are extracted by node role:

| Readout | Shape | Extracted from |
|---|---|---|
| $\kappa_p$ | $P \times d$ | the `Par` node for the $p$-th **regional** free parameter |
| $\lambda_k$ | $K \times d$ | the `Par` node for the $k$-th **global** free parameter |
| $u$ | $d$ | mean over the $V$ `Deriv` root nodes |
| $o$ | $d$ | the single `Out` node |
| $m_{\text{agg}}$ | $d$ | mean over the `Agg` nodes (1 or 2); zero if the model has none |
| $z_M$ | $d$ | mean over all $M$ nodes, a graph-level summary |

$\kappa_p$ is what makes the parameter encoder model-agnostic: it tags each parameter by *where in the equation it sits*, so the network learns "this is the coefficient multiplying a state inside a transfer function" rather than "this is column 2."

### Constant encoding

(Region-token scheme. The parameter-token scheme, §3.4, reads constants as values instead.)

Two columns, nonzero on `Const` nodes only:

$$\text{col 1} = \operatorname{sign}(c) \in \{-1, 0, +1\}, \qquad \text{col 2} = \operatorname{clip}\big(\log_{10}\lvert c\rvert,\; -4,\; 4\big)$$

This replaces the raw-value column. Constants are sampled log-uniformly over $[10^{-4}, 10^{4}]$, so two `Const` nodes in one model can differ by a factor of $10^8$, and a raw value would hand that difference straight to the first linear layer.

Column 2 is a **linear map of the sampling variable**: $\log_{10}\lvert c\rvert$ is uniform on $[-4, 4]$ by construction, so there is no compression, no skew, and no region of the range with worse resolution than another. An earlier draft proposed three columns, `[sign, log(1+|c|), c/(1+|c|)]`, which is the generic recipe for encoding a real of unknown distribution. The third column exists only to repair the resolution $\log(1+\lvert c\rvert)$ destroys below $\lvert c\rvert = 1$, which is half the prior. Knowing the prior removes the need for the repair.

Sign is a separate column rather than folded in, because it is structural: a positive $L_{vv}$ is a leak and a negative one is growth, which is the difference between MFM and Hopf. A signed log would be discontinuous at $\lvert c\rvert = 1$ and would place $c = 10$ and $c = 10^{-1}$ adjacent in the encoding despite being four decades apart.

Two details. The **clip** matters for hand-written cards, whose constants need not respect the sampler's prior. And $\operatorname{sign}(0) = 0$ is a safety net: a zero constant should never reach the encoder, since masked entries produce no term and canonicalisation removes $0 \cdot x$, so encoding it as $(0, \cdot)$ rather than $(\cdot, -\infty)$ makes a compiler bug surface as a diagnostic rather than a NaN.

Column 2 is roughly 5× the standard deviation of the one-hot columns, so the encoder's input LayerNorm is doing real work here rather than being incidental.

### The output node

The DAG has two kinds of root: $V$ `Deriv` roots, one per state variable, and one `Out` root carrying the observable. `Out` attaches to an arbitrary subexpression, so it covers both a single state variable (MFM, FIC, Hopf, MPR) and a difference of two (Jansen–Rit's $y_1 - y_2$).

Two node-feature columns carry a one-hot for the observation model (Balloon–Windkessel, direct downsample). They follow the same convention as the constant columns: present on every node, nonzero only on the node where they mean something, here `Out`.

**$o$ needs its own readout rather than being left to $z_M$.** $z_M$ averages over all $M$ nodes, so one node in forty barely registers, but the observation model changes the statistics profoundly. Balloon–Windkessel is a low-pass filter with roughly a 6 second impulse response, erasing everything above about 0.2 Hz. A fast model seen through it loses all its structure above that; the same model downsampled directly does not. Not something to average away.

Putting the observable in the graph also makes the **path from each `Deriv` root to `Out`** visible to the Graphormer's shortest-path attention bias. That is how the encoder learns that FIC observes $S^{(E)}$ and not $S^{(I)}$.

**$m_{\text{agg}}$ is a readout, not a modulator.** It originally existed to FiLM-modulate the SC encoder, and was briefly dropped along with the FiLM (§3) on the grounds that it had no remaining consumer. That inference was too quick: the right question was whether it should have a *different* consumer, not whether its old one had gone.

The `Agg` node embeddings carry the one structural fact nothing else summarises — **where the coupling sum sits in the equation**. Depth 2 for Linear and Hopf, depth 5 to 7 for MFM, FIC and Wilson–Cowan. That is the most discriminating feature across the model survey and precisely what the Graphormer's shortest-path attention bias exists to read. The same embeddings also carry direct versus diffusive, and whether $f_c$ is the identity.

The argument for dropping it ("the `Agg` nodes are still visible as template tokens") proves too much: it would equally delete $u$ and $o$, whose nodes are also in the sequence. The reason $o$ needs its own readout — $z_M$ averages one node in forty into irrelevance — applies verbatim here.

---

## 3. Region tokens

### 3.1 Parameter half

$$t_{i,p} = W^{\text{reg}}\,\Theta[i,p] + \kappa_p \;\in\; \mathbb{R}^{d}, \qquad W^{\text{reg}} \in \mathbb{R}^{d \times 1}$$

$$t^{\text{par}}_i = \text{MLP}_\theta\Big(\tfrac{1}{P}\textstyle\sum_{p} t_{i,p}\Big) \;\in\; \mathbb{R}^{d/2}$$

**This must not be a $P$-width MLP.** Original DELSSOME maps $(w_{EE}, w_{EI}, \sigma)_i \to \mathbb{R}^{d/2}$ with a single layer of input width 3, which hard-codes $P = 3$. Embedding each parameter as a *scalar* and summing with its positional tag $\kappa_p$ is the only construction that is free in both $N$ and $P$, and it costs nothing.

### 3.2 SC half

$$t^{\text{SC}}_i = \text{MLP}_{\text{SC}}\big(C[i,:]\big) \;\in\; \mathbb{R}^{d/2}, \qquad \text{MLP}_{\text{SC}}: \mathbb{R}^{68} \to \mathbb{R}^{d/2}$$

Unmodulated. Two notes on what that means:

**No $G$ scaling.** The paper writes $G \cdot C[i,:]$ because FIC has exactly one global coupling gain. Synthetic models have $K \in \{1,2\}$, so the gain enters through $g$ (§3.3) instead, and $\text{MLP}_{\text{SC}}$ sees the raw connectivity profile.

**No FiLM.** An earlier draft modulated this MLP by $m_{\text{agg}}$ so the SC representation could specialize to how a given model uses coupling. Removed for simplicity. The consequence is that the SC half now encodes *only* "this region's connectivity profile," with nothing about how the model consumes it, and structural information has to reach the transformer by another route.

That route is the template tokens in the sequence, plus $m_{\text{agg}}$ in the global offset $g$. **So the template tokens are now load-bearing rather than an enhancement, and should not be ablated at the same time as FiLM** — doing both would leave $\kappa_p$ and $z_M$ as the only paths, which is thin.

$m_{\text{agg}}$ does something the template tokens cannot: it puts a summary of the coupling structure into **every region token before attention starts**, rather than requiring attention to fetch it. With the FiLM gone, the SC half encodes only the region's connectivity profile and nothing about how the model consumes it, so the two facts have to meet somewhere. This is the cheaper of the two places.

### 3.3 Globals and assembly

$$s_k = W^{\text{glob}}\,\Psi[k] + \lambda_k, \qquad g = \text{MLP}_g\Big(\tfrac{1}{K}\textstyle\sum_k s_k\Big) + z_M + u + o + m_{\text{agg}} \;\in\; \mathbb{R}^{d}$$

$$\boxed{\;\text{token}_i = \big[\,t^{\text{par}}_i \,\|\, t^{\text{SC}}_i\,\big] + g \;\in\; \mathbb{R}^{d}\;}$$

Same mean-then-MLP construction on the global side, for the same reason.

### 3.4 Parameter tokens (`token_scheme: parameter`, decided by the project lead 2026-10-29)

An alternative to §3.1–3.3, chosen per run by `token_scheme`. The default, and every run before 2026-10-29, is `region`. The motivation: §3.1 averages a region's parameters before the transformer sees them, and §3.3 sums every global quantity into one offset. Both lose information. Two changes:

**Global values are node features.** Constants and parameters are no longer distinguished, only global and regional quantities. A constant is a global parameter whose value is the same in every draw. The template encoder reads 19 node features instead of §1's 21:

| Columns | Content | Nonzero on |
|---|---|---|
| 1–14 | one-hot node type, the 15 types without `Const` | every node |
| 15 | value $v = \operatorname{asinh}(x/S)/Z$ | global `Par` nodes |
| 16 | parameter scope: +1 regional, −1 global | `Par` |
| 17 | variable scope: +1 self, −1 neighbour | `Var` |
| 18–19 | observation one-hot | `Out` |

- Column 15 takes the place of the `Const` sign and $\log_{10}\lvert c\rvert$ columns.
- For a former constant, $x$ is the constant's value. For the $k$-th global parameter, $x$ is the draw's $\Psi[k]$.
- $v$ uses the encoding of the regional inputs, with $S = 10^{-4}$ and $Z = \operatorname{asinh}(10^4/S)$. It is signed and continuous, so one column replaces sign and $\log_{10}$.
- The value enters the encoder as every feature does, through the input layer: $h^{(0)}_m = W_{\text{in}} x_m + E_{\text{in}}[\deg^{-}_m] + E_{\text{out}}[\deg^{+}_m]$, so a global node contributes $v_m$ times one learned column of $W_{\text{in}}$.
- The features, and so the encoder and $\kappa_p$, are per draw.
- Regional `Par` nodes have value 0: their values differ by region and enter through the tokens.
- Exact constant values are stored in the training store as `node_value.npy`. The clipped $\log_{10}$ column would lose the ~4% of sinh constants with $\lvert c\rvert < 10^{-4}$.
- The scheme requires a sinh-policy store; training refuses any other.

**One token per regional parameter per region,** with no pooling before attention and no global offset. There are two forms, chosen by `embed_theta`:

$$\text{token}_{i,p} = \text{MLP}_{\text{tok}}\big([\,\Theta[i,p] \;\|\; \kappa_p \;\|\; C[i,:]\,]\big) \qquad (1 + d + N \to d \to d)$$

$$\text{token}_{i,p} = \text{MLP}_{\text{tok}}\big([\,W_\theta\,\Theta[i,p] \;\|\; \kappa_p \;\|\; C[i,:]\,]\big) \qquad (2d + N \to d \to d,\; W_\theta \in \mathbb{R}^{d \times 1})$$

- One MLP is shared by all parameters and regions. $\Psi$, $z_M$, $u$, $o$ and $m_{\text{agg}}$ no longer enter the tokens; the tokens get global information by attending to the template tokens (in-context conditioning).
- The transformer reads [CLS, $P \times 68$ parameter tokens, $M$ template tokens], with a learned segment embedding each. $r_i$ is the mean of region $i$'s $P$ outputs.
- The heads are unchanged: regional statistics and the pair head read $r_i$; global statistics, FCD and the cost terms read $h_{\text{CLS}}$ (through the heads' predictions).

**Variable length.** $P$ (2–5 in the sinh corpus) and $M$ vary by model, so a model's sequence is $1 + 68P + M$ tokens. A GPU batch stores its rows at the length of its longest row: $P$ is the batch's largest, not a fixed 5. The positions a shorter row does not have are masked as attention keys and left out of the region means. Each row's outputs are therefore exactly those of its own sequence run alone; `tests/test_network.py` checks this on a batch that mixes $P$ and $M$. The padding costs compute only. Batches of 256 nearly always hold a $P = 5$ model, so they run at ~450 tokens, against ~180 for region tokens. Grouping batches by $P$ would cut that, at the price of batches unlike the baseline's.

**Raw or embedded $\Theta$.** Both forms give the same functions, since the MLP's first layer is linear in $\Theta$ either way. They differ at initialisation:
- A raw $\Theta$ is one of $1 + d + N = 197$ inputs, so its weight into each hidden unit starts at $\sim\!\mathcal{U}(\pm 1/\sqrt{197})$, RMS 0.04.
- Through $W_\theta$, the effective weight is a sum over $d$ products and starts at RMS ~0.2, about 5× larger.
- Each effective weight is also moved by $d$ parameters per Adam step, not one.
- On one batch of draws of a single model (which differ only in their values), after 300 steps the raw form had barely fit the regional and FC-moment losses, while the embedded form fit them as fast as region tokens did.
- Whether this matters over 200k steps, or only at the start, is what the two runs of 2026-10-29 test.

**To watch.**
- At initialisation, shifting $\Psi$ by 0.2 moves $h_{\text{CLS}}$ ~100× and $r_i$ ~300× less than with region tokens (relative change $3\times10^{-5}$ against $4\times10^{-3}$ and $10^{-2}$; 8 val draws, 3 seeds). $\Psi$ reaches the tokens only through attention. Shifting $\Theta$ by 0.2 moves the outputs 2× more than with region tokens when embedded, and 0.4× as much when raw. The coupling gains are global parameters and decide whether a draw is coupled, so whether training learns this dependence shows in the coupled-draw metrics.
- A CPU training step is 1.5× slower than with region tokens.

---

## 4. Transformer

The sequence is three segments, each with a learned segment embedding:

| Segment | Length | Content |
|---|---|---|
| CLS | 1 | learned vector |
| regions | 68 | $\text{token}_i$ |
| template | $M$ | $W_{\text{proj}}H_{\text{tmpl}}$, $W_{\text{proj}} \in \mathbb{R}^{d \times d_t}$ |

Total $L = 69 + M \approx 100$–$190$. Standard pre-LN encoder, 4 layers, 8 heads, $d = 128$ — the original DELSSOME configuration.

Template tokens let region tokens attend to individual equation nodes rather than only to pooled readouts. At this sequence length the cost is negligible.

Outputs used downstream: $h_{\text{CLS}} \in \mathbb{R}^{d}$ and $r_i \in \mathbb{R}^{d}$ for $i = 1..68$. Template output positions are discarded. (With parameter tokens, §3.4, the regions segment holds $P \times 68$ tokens, and $r_i$ pools region $i$'s.)

---

## 5. Stage 1 — pretraining on simulated statistics

### 5.1 Targets

Three groups, all computed from simulated BOLD through **the identical pipeline stage 2 will use**: same TR, same FCD window length and stride, same $\operatorname{arctanh}$.

**Regional** — 6 per region, supervised on $r_i$:

| # | Statistic |
|---|---|
| 1 | BOLD mean |
| 2 | BOLD SD |
| 3 | BOLD skewness |
| 4 | BOLD kurtosis |
| 5 | FC node strength, $\frac{1}{N-1}\sum_{j\neq i}\text{FC}_{ij}$ |
| 6 | lag-1 autocorrelation |

**Pairwise** — supervised on region-token pairs: $\operatorname{arctanh}(\text{FC}_{ij})$, over the 2278 upper-triangular edges. It is computed with a stable arctanh (`summary.stable_arctanh`), which clips |FC| ≥ 1 from float32 rounding to the largest value below 1, so the target is at most 8.66 in magnitude. About 5% of usable draws have such near-synchronised edges.

**Global** — 103, supervised on $h_{\text{CLS}}$: the FCD CDF at 100 fixed FCD values (−0.98, −0.96, …, 1.00; data.md §8), plus the mean, SD, and skewness of the upper-triangular FC.

In the corpus these are the arrays `regional` (68 × 6), `pairwise` (2278) and `fcd_cdf` (100) + `fc_moments` (3) of each simulation, in float32 (generation.md §9). `sim/summary.py::summarize` computes them, and stage 2 must call the same function.

Target vector per simulation: $68 \times 6 + 2278 + 103$.

### 5.2 Heads

**Regional.** $\hat y_i = \text{MLP}_{\text{reg}}(r_i) \in \mathbb{R}^{6}$, weights shared across regions.

**Pairwise — bilinear, and this is the important one.**

$$\phi: \mathbb{R}^{d} \to \mathbb{R}^{k}, \qquad \widehat{\text{FC}}_{ij} = \frac{\phi(r_i)^\top \phi(r_j)}{\sqrt{k}}$$

A single $d$-vector cannot support the FC cost. $1 - r$ is a correlation over 2278 edges against an *arbitrary* empirical FC; computing it from $h_{\text{CLS}}$ alone would require simulated FC to be approximately rank $\sqrt{d}$, which is plausible but unverified, and betting the FC cost on it is a bad trade. The bilinear head is a learned rank-$k$ factorization of simulated FC, trained in stage 1 and consumed by stage 2.

Subsample ~256 edges per training step; materialize all 2278 at evaluation.

**Global.** $h_{\text{CLS}} \to$ two heads: a 3-output MLP for the FC moments, and a 100-output **monotone** head for the FCD CDF, built as a cumulative softmax so the prediction is a valid CDF by construction.

### 5.3 Loss

Every statistic is z-scored across the corpus. Four groups — regional, pairwise, FCD-CDF, FC-moments — combined by uncertainty weighting rather than hand-tuned weights:

$$\mathcal{L} = \sum_{\text{groups } \gamma} \frac{1}{2s_\gamma^2}\mathcal{L}_\gamma + \log s_\gamma$$

with $s_\gamma$ learned. Four scales is manageable to sanity-check by hand, which was part of the reason for cutting the statistic set.

**No task masking is needed.** Every statistic here is universal — any model that produces BOLD produces all of them. The heterogeneous-label machinery from earlier drafts (firing rates for FIC but not Hopf, and so on) is unnecessary at this statistic set. The only exception is a divergent simulation, which has no statistics at all; those rows are excluded from stage-1 loss entirely rather than masked per-statistic. In the corpus they are flagged `diverged` and their statistics are NaN. They make up 14.9% of the draws of the train corpus models; flat draws (below) make up 1.7%.

Draws flagged `flat` are also stored: some region is quantised (SD ≤ 10⁻⁶ |mean|) or some statistic is non-finite (generation.md §6). Their statistics are meaningless where defined: a quantised region's FC is correlation between rounding noise. **They are excluded from the stage-1 loss like divergent draws (decided 2026-10-12, project lead).** A training row is a draw with `diverged` and `flat` both false.

### 5.4 Two deliberate redundancies

Regional statistic 5 (FC node strength) and the global FC moments are both derivable from the pairwise targets. This is intentional: they are auxiliary supervision through *different readout pathways*, giving the region token and the CLS a direct low-rank signal about FC rather than requiring them to reconstruct it. Worth knowing it is deliberate, because it does mean FC structure is implicitly upweighted relative to FCD in the total loss.

---

## 6. Stage 2 — empirical cost prediction

### 6.1 Empirical encoders

Reused unchanged from the original DELSSOME: an FC encoder consuming $\text{FC}^{\text{emp}}$, and an FCD encoder consuming the empirical FCD CDF.

$$e_{\text{FC}} = \text{Enc}_{\text{FC}}(\text{FC}^{\text{emp}}), \qquad e_{\text{FCD}} = \text{Enc}_{\text{FCD}}(\text{FCD}^{\text{emp}})$$

### 6.2 Simulated side — both statistics, symmetrically

Both stage-1 predictions are routed through the **same encoders as their empirical counterparts, with shared weights**:

$$e_{\widehat{\text{FC}}} = \text{Enc}_{\text{FC}}(\widehat{\text{FC}}), \qquad e_{\widehat{\text{FCD}}} = \text{Enc}_{\text{FCD}}(\widehat{\text{FCD}})$$

where $\widehat{\text{FC}} \in \mathbb{R}^{68\times68}$ is materialized from the bilinear head and $\widehat{\text{FCD}} \in \mathbb{R}^{100}$ comes from the monotone CDF head. Shared weights put simulated and empirical quantities in one embedding space, which is what makes their difference meaningful to the cost head.

**The two paths are not equally motivated, and it is worth being precise about why.** The region outputs $r_i$ are *not* fed to the cost MLP directly, so $e_{\widehat{\text{FC}}}$ is the only route by which region-level information reaches it — that path carries genuinely new information. $\widehat{\text{FCD}}$, by contrast, is a deterministic function of $h_{\text{CLS}}$, which the cost MLP already receives, so $e_{\widehat{\text{FCD}}}$ adds no information in the strict sense.

It earns its place as **inductive bias rather than information**: encoding the prediction into the same space as the empirical CDF makes their difference directly available, rather than requiring the cost head to re-derive it from a 128-vector. It also stops stage 1 from training a 100-output head that stage 2 discards. One extra encoder call.

### 6.3 Cost heads

$$\text{context} = \big[\,h_{\text{CLS}} \,\|\, e_{\widehat{\text{FC}}} \,\|\, e_{\text{FC}} \,\|\, e_{\widehat{\text{FCD}}} \,\|\, e_{\text{FCD}}\,\big]$$

$$(\hat c_{\text{corr}},\; \hat c_{\text{scale}},\; \hat c_{\text{KS}}) = \text{MLP}_{\text{cost}}(\text{context})$$

targeting the three DELSSOME cost terms: $1 - r(\text{FC}^{\text{sim}}, \text{FC}^{\text{emp}})$, $|\overline{\text{FC}^{\text{sim}}} - \overline{\text{FC}^{\text{emp}}}|$, and $\text{KS}(\text{FCD}^{\text{sim}}, \text{FCD}^{\text{emp}})$.

$h_{\text{CLS}}$ enters the cost MLP directly, alongside the four encodings — it is not routed through any encoder.

### 6.4 The backbone must not be frozen

DELSSOME's advantage over vanilla simulation-based inference comes from training against *empirical discrepancy*. A frozen stage-1 backbone with a cost head bolted on is a simulator emulator — structurally the thing SBI does, and it inherits SBI's exposure to model misspecification rather than DELSSOME's protection from it.

Stage 2 trains: LoRA adapters on the transformer (sweep rank 4/8/16), the full cost heads, and the empirical encoders. The load-bearing claim is *fewer target-model simulations*, not *zero backbone updates*.

### 6.5 Two analytic diagnostics

Both cost terms that compare distributions can also be computed **in closed form** from the stage-1 predictions, with no learned head. Neither is the default — errors in the predictions propagate — but both are cheap and both fail loudly rather than silently.

**KS, and this is the stronger of the two.** $\text{KS} = \max_\ell |\widehat{\text{FCD}}_\ell - \text{FCD}^{\text{emp}}_\ell|$ is a pointwise max over the 100 levels. Given both CDFs you have the KS exactly — nothing is being approximated. If analytic KS tracks the learned head closely, the monotone head is doing real work; if it does not, the stage-1 FCD supervision is not landing, which is a specific and fixable problem rather than a diffuse one.

**FC correlation.** $1 - r(\widehat{\text{FC}}, \text{FC}^{\text{emp}})$ is a correlation over 2278 edges, so it is a more indirect computation and more sensitive to rank-$k$ truncation. If the analytic route is much worse than the learned head, the bilinear prediction is not accurate enough to be carrying the stage-1 backbone — precisely the assumption stage 1 rests on. Sweep $k$ before concluding the approach fails.

---

## 7. Training procedure

| | Stage 1 | Stage 2 |
|---|---|---|
| Data | synthetic corpus, ~100,000 train models × 100 parameter sets (~10M simulations); 10,000 val and 10,000 test models with their own SCs | target-model corpus, deliberately small |
| Input | $\Theta, \Psi, C$, DAG | same, plus $\text{FC}^{\text{emp}}, \text{FCD}^{\text{emp}}$ |
| Target | simulated summary statistics | three cost terms vs. real data |
| Trains | everything | LoRA on backbone, cost heads, empirical encoders |
| SC | **vary across models** | as deployed |

**Vary SC in stage 1.** If every sample uses one group-average connectome, the learned representation entangles with it. Each synthetic model is therefore tied to one of the 64 HCP-YA training group SCs, drawn at random, so SC varies across the corpus without being a separate sampling axis (revised 2026-10-05; generation.md §9). Validation and test group SCs stay unseen in stage-1 training. The val and test synthetic models use them (generation.md §9), so held-out evaluation also tests unseen connectomes.

### 7.1 Stage 1 as implemented (2026-10-14)

Code: `train/pack.py` (training store), `train/data.py`, `nn/` (network), `train/losses.py`, `train/stage1.py`; config `configs/stage1.yaml`. Choices this document leaves open, and the decisions taken while building it:

- **Training rows.** A draw of a corpus model that is neither diverged nor flat and whose FCD is complete (every window pair present). Draws with an incomplete or empty FCD are excluded (project lead, 2026-10-14). In the val split, 3.4% of usable draws had an incomplete FCD and 0.1% an empty one.
- **Target transforms, then z-scores** (project lead, 2026-10-14). The regional statistics become asinh(mean/SD), log10 SD, asinh(skew), log(excess kurtosis + 3), node strength and lag-1 autocorrelation. FC moments become the mean, log10 SD and skewness. The pairwise targets stay as the stable arctanh of FC.
  - Why transform: observables have arbitrary units, and raw regional SD spans 15 orders of magnitude. A plain z-score would put 60% of the values within 10⁻⁴ of each other, while 0.1% of rows supplied a third of the squared error.
  - z-score statistics come from the train split: per column for the regional statistics and the FC moments, and one value pooled over all edges for the pairwise targets.
  - The FCD CDF is *not* z-scored. The monotone head predicts it as a probability, and the uncertainty weighting sets its scale in the loss.
- **Inputs.** Θ and Ψ enter as log10 of the multipliers, so 10^U(−1, 1) becomes [−1, 1]. Absent parameters are 0 and masked. The structural connectivity C is the group SC divided by its maximum.
- **Template encoder (Graphormer).** Node input is the 21 features plus learned embeddings of in- and out-degree (clipped at 16). Attention gets a learned per-head bias for the undirected shortest-path length between nodes (clipped at 16, with one more bucket for "no path"). There are 4 pre-LN layers of width d_t = 128. The readouts are taken after projecting to d.
- **Sequence.** [CLS, 68 regions, M template tokens] with three segment embeddings. Padded template positions are masked out of attention.
- **Losses.** Mean squared error per group (regional, pairwise on 256 random edges per step, FCD, FC moments), combined by uncertainty weighting. Optimisation is AdamW with linear warm-up and cosine decay, bf16 mixed precision, and gradient clipping at 1.
- **Validation.** A fixed random subset of 50,000 val rows. Logged: MSE per group, their sum (`val/total`, which also selects checkpoints), and R² of the pairwise targets over all edges. From 2026-11-05, every val row (§7.9).

### 7.2 Stage-1 results so far (2026-10-16)

Four runs of 200,000 steps (about 2 h each on one H100 or H200) in MLflow experiment `stage1`; checkpoints in `outputs/stage1/<run>/`. "Best" is the lowest val/total.

| Run | FC offset | Dropout / weight decay | Best val total | Val pairwise | R² pairwise |
|---|---|---|---|---|---|
| `stage1_v1` | no | 0 / 0.01 | 1.251 | 0.422 | 0.585 |
| `stage1_reg` | no | 0.1 / 0.05 | 1.232 | 0.426 | 0.582 |
| `stage1_offset` | yes | 0 / 0.01 | 1.169 | 0.351 | 0.656 |
| `stage1_offset_reg` | yes | 0.1 / 0.05 | **1.162** | 0.361 | 0.646 |

Against `stage1_v1`, with every model weighted equally and a 95% CI from resampling models: `stage1_offset_reg` is better on val by 0.075 [0.019, 0.128] and on unseen models by 0.21 [0.02, 0.43]. `stage1_offset` is better on val by 0.070 [0.026, 0.116]. Regularisation alone is not significant.

**Decision (project lead, 2026-10-16).** Keep the original implementation as the default (`configs/stage1.yaml`: no FC offset, dropout 0, weight decay 0.01): the gains are small, so simplicity wins. The offset remains available as `fc_offset`. Next: a scaling sweep over training models and draws per model (`train_models`, `draws_per_model`), then the corpus composition (coupled models).

**Where the error is** (generalisation diagnostic, `sim/generalisation.py`; 500 train and 500 val models, new draws 100–109, each with a seen and an unseen SC):

- **Parameters and connectomes generalise.** New draws of training models are predicted as well as training rows: total 0.51 against 0.53 for `stage1_v1`. An unseen SC adds only about 0.01.
- **Equations do not generalise.** Unseen models cost 2.6× as much: total 1.35, pairwise R² 0.57 against 0.78. The train/val gap is generalisation across equations.
- **Error is concentrated in a few models.** The hardest 5% of val models carry 56% of the error (per-model total: median 0.22, 95th percentile 4.9). They are the coupled models: median per-model error is 0.12 at mean FC < 0.05, 0.37 at 0.05–0.5, 1.77 at 0.5–0.9, and 1.34 at 0.9 or above. V = 2 makes up 66% of them, and their DAGs are larger (median 49 nodes against 36). Their error is pairwise (42%) and FC moments (35%).
- **Report figure** (`generalisation.png`; `scripts/generalisation_report_data.py`, then `plot_stage1_report.py --generalisation`). It shows a 2 × 2 matrix of equations (seen / new) × SC (seen / new). Each cell is the mean of per-model totals, so every model counts equally; the bullets above weight rows. The CI is a 95% bootstrap over models. The seen-equation cells keep only models with training rows in that checkpoint's training set; for a 10-draw run this drops 6–7 of the 477 models. `stage1_v1`: 0.63, 0.67 (seen equations; seen / new SC); 1.55, 1.57 (new equations). `d10_n300k_mlp_cat`: 0.60, 0.62 and 1.32, 1.34. Three times as many models cut the cost of new equations by about 0.23 and left seen equations almost unchanged. The gap is still about 2.2×.

### 7.3 Scaling and composition (2026-10-17 to 2026-10-19)

**Scaling.** All runs use the stage-1 defaults and 200,000 steps, and report the best val total. With all draws (~80 per model): 10k models 1.867, 30k 1.529, 100k 1.251 (`stage1_v1`). With 10 draws per model: 10k 1.927, 30k 1.644, 100k 1.282, then on the 10-draw pool (`configs/corpus_d10.yaml`, `training_store_d10`) 150k 1.163 and **300k 1.068** (pairwise R² 0.636). Distinct models matter much more than draws per model, and the curve has not flattened at 300k. The project lead therefore decided on 10 draws per model (2026-10-17).

**Composition** (150k models, 10 draws; "coupled" means the model's mean FC over its draws is above 0.05; the pool is 36.4% coupled). Paired per-model differences from the natural share on val (20k rows), with 95% CIs over models (`scripts/compare_by_regime.py`):

| Coupled share | Uncoupled models (5,003) | Coupled models (2,943) |
|---|---|---|
| 36.4% (natural; reference) | 0.799 | 1.995 |
| 50% | +0.053 [+0.004, +0.100] | −0.075 [−0.202, +0.048] |
| 70% | +0.138 [+0.080, +0.195] | −0.118 [−0.236, −0.002] |
| 85% | +0.244 [+0.175, +0.315] | −0.134 [−0.269, +0.000] |
| 300k models, natural | −0.060 [−0.101, −0.023] | −0.159 [−0.270, −0.049] |

Oversampling coupled models buys a small, saturating gain on coupled models (at most about 7%) at a steep cost on uncoupled ones (up to 31%). Doubling the number of models at the natural composition improves both regimes, and helps coupled models more than any oversampling does.

### 7.4 Zero-shot test on the reference models (2026-10-19)

MFM, FIC and Hopf at their 50 published test fits (`sim/reference_eval.py`, `configs/reference_eval.yaml`):

- **Setup.** Each card is re-expressed in the corpus convention (constant = signed median of the fits, multiplier around 1; equations unchanged, tested). MFM keeps 36 sets: 14 have a drive whose sign changes across regions. Each set is simulated twice with the corpus protocol; under it the sets keep their original-protocol mean FC (MFM 0.23, FIC 0.49, Hopf 0.30).
- **Results for `d10_n300k_natural`** (medians over sets; the noise floor is a second simulation, the baseline is the training average):

| Model | 1 − r: model / floor / baseline | d: model / floor / baseline | KS: model / floor / baseline |
|---|---|---|---|
| MFM | 0.32 / 0.08 / 0.54 | 0.17 / 0.01 / 0.12 | 0.34 / 0.09 / 0.72 |
| FIC | 0.99 / 0.06 / 0.49 | 0.13 / 0.03 / 0.36 | 0.89 / 0.14 / 0.74 |
| Hopf | 0.18 / 0.05 / 0.44 | 0.09 / 0.03 / 0.17 | 0.53 / 0.16 / 0.74 |

- **The predicted FC is nearly constant** (≈ 0.39, i.e. z ≈ 0): its range within a set is 0.03 for MFM, 0.003 for Hopf and 0.0004 for FIC. Its pattern still correlates with the simulation for MFM and Hopf. With the FC offset (100k-model runs), FIC's 1 − r drops to 0.44, but the other terms are mixed. Every variant stays far above the noise floor, which is what stage 2 is for.

### 7.5 FC heads and the cost loss (2026-10-19)

Same setup (300k models × 10 draws, 200k steps). Each run is evaluated on the same 200k test rows (`final/test/*`, the final evaluation of `train/fit.py`); the cost terms are medians between prediction and simulation, in raw units (`scripts/comparison_table.py`).

#### Held-out test models (synthetic; medians of cost terms over draws)

| model | MSE total | R² FC | 1−r coupled | d coupled | KS coupled | d uncoupled | KS uncoupled |
|---|---|---|---|---|---|---|---|
| 100k models × ~80 draws, bilinear head | 1.266 | 0.575 | 0.728 | 0.199 | 0.287 | 0.386 | 0.046 |
| 300k models × 10 draws, bilinear head | 1.083 | 0.631 | 0.724 | 0.190 | 0.286 | 0.386 | 0.050 |
| 300k × 10, bilinear head + cost loss | 1.076 | 0.628 | 0.549 | 0.183 | 0.261 | 0.386 | 0.040 |
| 300k × 10, pair-MLP head (symmetric) | 1.033 | 0.679 | 0.555 | 0.053 | 0.287 | 0.004 | 0.047 |
| 300k × 10, pair-MLP head (concat) | 1.009 | 0.690 | 0.590 | 0.045 | 0.271 | 0.005 | 0.044 |

#### Reference models at their published test fits (medians over sets)

| model | MFM 1−r | MFM d | MFM KS | FIC 1−r | FIC d | FIC KS | Hopf 1−r | Hopf d | Hopf KS |
|---|---|---|---|---|---|---|---|---|---|
| 100k models × ~80 draws, bilinear head | 0.423 | 0.161 | 0.894 | 1.042 | 0.131 | 0.897 | 0.291 | 0.084 | 0.631 |
| 300k models × 10 draws, bilinear head | 0.323 | 0.168 | 0.337 | 0.992 | 0.130 | 0.888 | 0.181 | 0.085 | 0.530 |
| 300k × 10, bilinear head + cost loss | 0.401 | 0.164 | 0.355 | 0.522 | 0.130 | 0.874 | 0.238 | 0.087 | 0.318 |
| 300k × 10, pair-MLP head (symmetric) | 0.500 | 0.097 | 0.521 | 1.159 | 0.495 | 0.899 | 0.378 | 0.252 | 0.750 |
| 300k × 10, pair-MLP head (concat) | 0.365 | 0.147 | 0.563 | 0.453 | 0.485 | 0.901 | 0.192 | 0.261 | 0.705 |
| a 2nd simulation of the same parameters | 0.077 | 0.011 | 0.092 | 0.058 | 0.029 | 0.139 | 0.048 | 0.030 | 0.156 |

**Synthetic test models.** The pair-MLP heads beat the bilinear head on every term. `mlp_concat` is best overall, and both remove the FC-level bias (*d* on uncoupled draws from 0.39 to 0.005). The cost loss improves 1 − r and KS but keeps the bilinear head's *d* bias. **Reference models.** None of the gains carries over consistently. The MLP heads predict FIC's FC level near 0 (*d* 0.49), and the cost loss is best on Hopf KS and FIC 1 − r. All runs remain far above the noise floor: zero-shot transfer to the real models is the open problem.

**Primary metric.** Target-model simulations needed to reach a given optimization regret, pretrained versus from scratch. Secondary: top-$k$ candidate recall under CMA-ES. Cost MSE is diagnostic only — a surrogate with low MSE that misorders the top candidates is useless to the optimizer.

---

## 8. Decisions taken and reversed

Logged so they are not relitigated.

| Decision | Status | Reason |
|---|---|---|
| Signed-graph message-passing region encoder (v1 §6.1) | **deferred** | Needed only for parcellation-agnosticism. Untested, and carries an over-smoothing risk. |
| $P$-width parameter MLP, as in the paper | **rejected** | Hard-codes $P = 3$. Scalar embedding + $\kappa_p$ is free in $P$ at no cost. |
| $G \cdot C[i,:]$ SC scaling, as in the paper | **rejected** | Assumes exactly one global coupling gain. |
| FiLM modulation of $\text{MLP}_{\text{SC}}$ by $m_{\text{agg}}$ | **removed** | Simplification. Consequence: template tokens become the primary structural route (§3.2). |
| $m_{\text{agg}}$ readout | **removed, then reinstated** | Dropped with the FiLM because it had no consumer, which was the wrong test. It carries coupling depth, the most discriminating structural feature in the survey, and now enters $g$ alongside $z_M$, $u$ and $o$. |
| Observation model as an out-of-band card field | **rejected** | The targets are statistics of BOLD, so the map from equations to statistics is not a function unless the network knows the observation model. It now enters through the `Out` node and two node-feature columns. |
| Observation flag on the observed `Deriv` root | **rejected** | Assumes the observable *is* a state variable. Jansen–Rit's is $y_1 - y_2$, an expression. A dedicated `Out` node attached to an arbitrary subexpression handles both. |
| CLS-only supervision for FC | **rejected** | Cannot support a correlation against arbitrary empirical FC. Bilinear head over region tokens instead. |
| Discarding $\widehat{\text{FCD}}$ after stage 1 | **rejected** | Route it through the shared FCD encoder, symmetrically with FC. Adds no information beyond $h_{\text{CLS}}$, but supplies the structure that makes the KS comparison direct — and stops stage 1 training a head that stage 2 ignores. |
| Freezing the backbone in stage 2 | **rejected** | Destroys the sim-to-real property that motivates the whole approach (§6.4). |
| Full statistic battery (~15 regional, lagged FC, edge-level FCD variance, FC spectrum, metastability, LZ complexity) | **cut** | Reduced to 6 / 1 / 103. Also removed the need for masked multi-task loss. |
| Raw constant-value column | **replaced** | Constants are now sampled log-uniformly over eight decades, so two `Const` nodes in one model can differ by $10^8$. Two columns instead: sign and $\log_{10}\lvert c\rvert$ (§2). |
| Three-column constant encoding `[sign, log(1+\|c\|), c/(1+\|c\|)]` | **rejected** | A generic recipe for a real of unknown distribution. The third column only repairs the resolution $\log(1+\lvert c\rvert)$ destroys below $\lvert c\rvert = 1$, which is half the prior. Knowing the prior is log-uniform removes the need. |
| State-variable identifier | **deferred** | Schema change with no forcing trigger yet. Structurally symmetric state-variable pairs are permitted into the corpus; if the encoder cannot separate them, that shows as a $V \ge 2$ transfer deficit. |
| Phase-1 weight transfer from the existing checkpoint | **abandoned** | The type vocabulary gained `Log` and `Out` regardless, so parity requires retraining either way. This is why the constant-encoding change costs nothing extra. |

---

## 9. Open questions

1. **Is a representation good for predicting simulated statistics the right initialization for predicting empirical discrepancy?** This is the load-bearing assumption and it is testable, not axiomatic. The experiment is the simulation-efficiency curve with the no-pretraining arm run explicitly.
2. **Do the four readouts in $g$ compose or interfere?** $g$ is now a sum of $\text{MLP}_g(\cdot)$, $z_M$, $u$, $o$ and $m_{\text{agg}}$. Each additional summand contributes less in expectation unless the MLPs rebalance, and $m_{\text{agg}}$ averages 1 to 2 nodes while $z_M$ averages 30 to 120. Cheap ablation: $g$ with and without $m_{\text{agg}}$, everything else fixed. Run it alongside the FiLM ablation.
3. **Is rank $k = 32$ enough** for the bilinear head to capture simulated FC? Sweep it; §6.5 is the diagnostic.
4. **Does removing FiLM cost accuracy at parity?** Phase 1 answers this directly — retrain MFM at $N=68$ and compare against current DELSSOME.
5. **Corpus balance over $P$.** Larger templates have more eligible coefficients, so the sampler may concentrate on $P = 4$–$5$ and leave $P = 2$ rare — which is where the mean-over-$p$ pooling is least exercised, since one of the two summands is always $\sigma$. Histogram $P$ over the first 50 models before generating any simulations. **Measured (2026-10-10)** over the valid corpus models: $P$ = 1/2/3/4/5 in 2/36/33/19/10%. The concentration feared here did not happen. $P = 2$ is the most common value, and $P = 1$ (fully noiseless models with one free coefficient) is rare.
6. ~~**Flat draws in stage 1.**~~ Decided 2026-10-12: excluded from the stage-1 loss, like divergent draws (§5.3).

### 7.6 The sinh corpus: scaling, targets, heads, size and coupled-only training (2026-10-25 to 2026-10-27)

The corpus of generation.md §4 (`sinh` policy; `corpus_sinh`, `training_store_sinh`: 100,000 train models, 4.04 M usable rows, 40% of draws; val and test 10,000 models, 0.41 M rows each). Every run: 200,000 steps, batch 256, the concatenation pair-MLP FC head (the "original" model from here on), parameters encoded as asinh(x / 1e-4) / 19.1. Metrics are each run's final evaluation (`final/<split>/*`; train = a seeded 200,000 of the rows it trained on). The numbers quoted in §7.6–7.8 come from 200,000 val and test rows. On 2026-11-08 every run's val and test were re-evaluated on every row (0.41 M each; §7.9). Test totals moved by at most 0.004 and median cost terms by at most 0.003, so no comparison changed. `comparison_table.md` and the figures now use every row; `comparison_table_200k.md` keeps the old table. Tables and figures: `outputs/report_sinh/` (`comparison_table.md`, `figures/scaling_grid.png`, one folder per run). Decided along the way: the original model uses the MLP FC head; GPU jobs go to L40S; new variants train with the cost loss (2026-10-26).

**The new corpus is much harder to fit.** The original model reaches val total 1.79 and trained-rows total 1.48 (old corpus, same head: 1.0 and 0.49). Trained rows and test differ little in the cost terms (coupled 1 − r 0.62 against 0.64, KS 0.41 against 0.43): the network does not fit the dynamics even of the models it trained on. Every draw now has its own parameter scale, and regions within a draw differ.

**Scaling** (original + cost loss, `sinh_m<M>k_d<D>_cost`). Val total: 10k models 2.36 / 2.27 / 2.22 at 10 / 30 / 100 draws; 30k 2.18 / 2.06 / 2.01; 100k 1.96 / 1.87 / 1.83. More models helps most; draws help too, less. Trained-rows totals stay at 1.5–1.9 at every scale.

**Model size** (all + cost loss, 100k models × all draws):

| model | parameters | trained rows | val | test | test R² FC | test coupled 1 − r |
|---|---|---|---|---|---|---|
| d 128, 4 + 4 layers (`sinh_m100k_d100_cost`) | 1.8 M | 1.55 | 1.83 | 1.87 | 0.46 | 0.59 |
| wide: d 256, 4 + 4 | ~6.8 M | 1.53 | 1.80 | 1.88 | 0.45 | 0.60 |
| deep: d 128, 8 + 8 | ~3.4 M | 1.54 | 1.81 | 1.87 | 0.46 | 0.59 |
| wide + deep: d 256, 8 + 8 | ~13 M | 1.49 | 1.80 | 1.84 | 0.47 | 0.59 |

Seven times the parameters changes the fit to the training rows by 0.07. Capacity is not what limits the fit.

**Targets and heads** (test; total = the four statistic groups):

- Cost loss: total 1.83 → 1.87 and R² 0.49 → 0.46, but coupled 1 − r 0.64 → 0.59 and uncoupled d 0.016 → 0.001.
- catch24 (`catch24_loss`): adding it leaves the statistics as they were (original + catch24: 1.82; + cost + catch24: 1.87). catch24 MSE 0.61 (z-scored; trained rows 0.55); per-feature R² 0.0–0.66, median 0.48. The time-reversal statistic (`CO_trev_1_num`) has R² ~ 0: in these noise-driven simulations it is sampling noise. catch24 alone trains to the same catch24 MSE (0.60).
- Latent FC head (FC autoencoder, latent 128; the frozen decoder reconstructs val FC to R² 0.968 and coupled 1 − r 0.12): worse than the pair MLP (coupled 1 − r 0.79 against 0.59). Predicting the latent vector from h_CLS is the hard part, not decoding.

**Network FC** (Yeo-7, data/networks.py: the FC of each network's averaged raw signals, 21 values; 50,000 rows per split, identical across arms):

| arm | test coupled 1 − r | test MSE (arctanh) | test d uncoupled | trained-rows coupled 1 − r |
|---|---|---|---|---|
| original (`sinh_orig`), region predictions downsampled | 0.48 | 1.73 | 0.12 | 0.47 |
| network FC only (`sinh_fcnet_only_v2`), h_CLS head | 0.37 | 1.74 | 0.05 | 0.35 |
| original + network FC (`sinh_orig_fcnet`), its head | 0.36 | 1.67 | 0.04 | 0.34 |
| original + network FC, downsampled | 0.47 | 1.77 | 0.12 | 0.46 |

Predicting network FC directly gives a better network pattern than downsampling region predictions (1 − r 0.36 against 0.47), and adding it does not hurt the region-level statistics (test total 1.86). But the MSE is no better, and training rows fit no better than test: the lower resolution makes the target easier to state, not the dynamics easier to learn. A small region-level FC bias (d 0.016) adds up to 0.12 in network FC, because a network signal sums many region pairs.

**Coupled draws only** (`sinh_coupled_only`, + cost loss; trained and validated on draws with mean FC > 0.05: 0.83 M rows from 68,686 models). Against the same-size model trained on all draws, on the same coupled rows (`final_coupled/*`):

| model | rows | total | R² FC | 1 − r | d | KS |
|---|---|---|---|---|---|---|
| all draws (`sinh_m100k_d100_cost`) | test, coupled | 5.70 | 0.24 | 0.59 | 0.16 | 0.44 |
| all draws, wide + deep | test, coupled | 5.61 | 0.25 | 0.59 | 0.15 | 0.43 |
| coupled draws only | test, coupled | **4.56** | **0.42** | **0.56** | **0.09** | **0.40** |
| all draws | trained, coupled | 4.76 | 0.38 | 0.58 | 0.12 | 0.42 |
| coupled draws only | trained, coupled | 3.44 | 0.58 | 0.54 | 0.07 | 0.37 |

Training only on coupled draws improves every term on coupled draws, by more than any change of size, head or target: the uncoupled majority (79% of rows) interferes with learning coupled FC. It also transfers to the reference models, which are all coupled: KS 0.66 / 0.58 / 0.38 for MFM / FIC / Hopf against 0.89 / 0.89 / 0.70, and d 0.11 / 0.31 / 0.04 against 0.25 / 0.49 / 0.28. Its checkpoint is from step 55,000 (0.83 M rows: it overfits sooner). It cannot be used alone, since whether a draw is coupled is known only after simulating it: hence the proposal to predict coupling from the parameters and condition the network on it.

### 7.7 Parameter tokens (2026-10-29 to 2026-11-01)

The parameter-token backbone (§3.4) against the baseline `sinh_m100k_d100_cost`, with the same data (100k models × all draws), heads (pair MLP), losses (cost loss on), optimiser and 200k steps. Test is the same 200,000 rows for every run (medians of cost terms over draws; on every row, the numbers move by at most 0.004, §7.6).

| run | train / val / test MSE total | test R² FC | test 1 − r coupled | test d coupled | test KS coupled | test d / KS uncoupled |
|---|---|---|---|---|---|---|
| region tokens (`sinh_m100k_d100_cost`) | 1.55 / 1.83 / 1.87 | 0.46 | 0.59 | 0.154 | 0.44 | 0.001 / 0.042 |
| parameter tokens, θ embedded (`sinh_ptok_emb_cost`) | 0.48 / 0.80 / 0.85 | 0.78 | 0.34 | 0.024 | 0.15 | 0.001 / 0.034 |
| parameter tokens, θ raw (`sinh_ptok_raw_cost`) | 0.50 / 0.84 / 0.89 | 0.77 | 0.34 | 0.025 | 0.16 | 0.002 / 0.034 |

- **The largest gain of any change so far.** Wider and deeper networks, other heads and other targets had all moved test total by ≤ 0.03 (§7.6); parameter tokens halve it. On coupled test draws the total falls from 5.70 to 2.40, more than training on coupled draws only managed (4.56).
- **Not overfitting.** Trained rows improve as much as test (1.55 → 0.48), so the gain is in fitting the dynamics at all, which region tokens could not (§7.6). The train–test gap is 0.36, against 0.32 for the baseline.
- **Raw vs embedded θ.** The two give the same functions and end close. Raw is slightly behind from the start and stays behind (test 0.89 against 0.85; learning curves in `outputs/report_sinh/figures/learning_curves.png`). The single-batch test (§3.4) exaggerated the gap but had its sign right.
- **Cost.** 4.0 h per run on H100 (13.4 steps/s) against 2.6 h for the baseline.
- **Remaining failure.** The worst coupled draws (90th percentile of 1 − r) are near-synchronised draws predicted as uncoupled: the errors are now mostly in deciding the regime.
- **Reference models do not improve.** At their published fits, MFM / FIC / Hopf KS are 0.88 / 0.78 / 0.89 (θ embedded) and 0.88 / 0.89 / 0.78 (raw), against 0.89 / 0.89 / 0.70 for the baseline; the 1 − r values are similar to the baseline's. The hand-written cards lie outside what the synthetic corpus covers well; coupled-only training (§7.6) remains the only change that helped them (KS 0.66 / 0.58 / 0.38).

**Network FC with parameter tokens** (Yeo-7, 50,000 rows per split, same rows as §7.6):

| arm | test coupled 1 − r | test MSE (arctanh) | test d uncoupled | trained-rows coupled 1 − r |
|---|---|---|---|---|
| region tokens, network FC only (`sinh_fcnet_only_v2`), h_CLS head | 0.37 | 1.74 | 0.053 | 0.35 |
| parameter tokens θ raw, network FC only (`sinh_ptok_raw_fcnet_only`), h_CLS head | 0.34 | 0.82 | 0.014 | 0.32 |
| parameter tokens θ embedded + cost, downsampled from region FC | 0.30 | 0.73 | 0.008 | 0.27 |
| parameter tokens θ raw + cost, downsampled from region FC | 0.31 | 0.78 | 0.011 | 0.28 |

With region tokens, predicting network FC directly beat downsampling the region predictions (§7.6). With parameter tokens the order reverses: the region-level FC is now good enough that downsampling it gives the best network FC. The direct head reads only $h_{\text{CLS}}$, which gains less from the new tokens than the region outputs do; its MSE still halves (0.82 against 1.74).


### 7.8 Parameter tokens: coupled-only training, scaling, and a coupling classifier (2026-11-01)

All runs: parameter tokens with raw θ (`embed_theta: false`), pair-MLP head, cost loss, 200k steps, unless stated. Test is the same 200,000 rows for every run (on every row, the numbers move by at most 0.004, §7.6); "coupled" rows are the draws with simulated mean FC > 0.05 (21% of draws in every split).

**Coupled-only training** (`sinh_ptok_raw_coupled_only`: 100k models, coupled draws only, 833k rows), on the same coupled test rows:

| run | test MSE total | R² FC | 1 − r | d | KS | trained-rows MSE total |
|---|---|---|---|---|---|---|
| all draws (`sinh_ptok_raw_cost`) | 2.56 | 0.700 | 0.346 | 0.026 | 0.155 | 1.29 |
| coupled draws only | 2.37 | 0.730 | 0.350 | 0.024 | 0.176 | 0.97 |
| all draws, 300k models (`sinh_ptok_raw_m300k`) | 2.09 | 0.763 | 0.336 | 0.022 | 0.147 | 1.51 |
| all draws, 300k models, 400k steps (`sinh_ptok_raw_m300k_s400k`) | 1.92 | 0.786 | 0.314 | 0.019 | 0.133 | 1.21 |

Mixed: MSE, R² and d improve a little, 1 − r does not move and KS is worse. With a fifth of the rows it overfits (best val at step 100k, rising after). With region tokens the same restriction helped much more (5.70 → 4.56, §7.6); parameter tokens already fit coupled draws, and more models help them more than specialising does.

**Scaling** (the first n models of the corpus, all their draws; the 300k-model store `training_store_sinh300k` shares val, test and z-score units with the 100k store):

| models (train rows) | train / test MSE total | test R² FC | test coupled MSE total | coupled 1 − r | coupled d | coupled KS | best val step |
|---|---|---|---|---|---|---|---|
| 10k (0.40 M) | 0.42 / 1.50 | 0.564 | 4.65 | 0.439 | 0.060 | 0.244 | 90k, then overfits |
| 30k (1.2 M) | 0.49 / 1.21 | 0.660 | 3.61 | 0.395 | 0.045 | 0.208 | 120k, then overfits |
| 100k (4.0 M) | 0.50 / 0.89 | 0.768 | 2.56 | 0.346 | 0.026 | 0.155 | 185k |
| 300k (12.1 M) | 0.55 / 0.75 | 0.815 | 2.09 | 0.334 | 0.021 | 0.147 | 190k, still falling |
| 300k, 400k steps | 0.46 / 0.68 | 0.833 | 1.92 | 0.312 | 0.019 | 0.133 | 385k (flat from ~330k) |

Each tripling of the models lowers test total by 16–26%, and the train–test gap halves (1.09, 0.72, 0.39, 0.19). Uncoupled draws are at their floor at every size (d 0.001, KS 0.034). Coupled 1 − r flattens (0.346 → 0.334 from 100k to 300k), while d and KS keep falling. At 300k the val loss was still falling at step 200k (4.2 passes), so the 200k-step run was under-trained: with 400k steps (`sinh_ptok_raw_m300k_s400k`, 8.4 passes, same cosine schedule stretched) val total falls from 0.693 to 0.637 and test total from 0.745 to 0.683 (−8%); coupled 1 − r improves too (0.334 → 0.312), so its flattening above was partly the step budget. Val flattens from about step 330k, where the cosine learning rate is already small; train total falls further (0.55 → 0.46), so the gap widens a little (0.19 → 0.22). The sizes are therefore not compared at equal training: the 100k run also had its best val near its last step (185k of 200k), and may gain from more steps as well. Figures: `outputs/report_sinh/figures/scaling_curve.png` (open markers: 400k steps), `learning_curves_scaling.png`, `learning_curves_m300k_steps.png`.

**Reference models are not improved by scale** (MFM, FIC, Hopf at their published test fits, 50 sets each; medians, `comparison_table.md`). The 400k-step 300k model gives MFM 1 − r 0.47, d 0.24, KS 0.89; FIC 0.20 / 0.49 / 0.89; Hopf 0.10 / 0.29 / 0.74, against 0.42 / 0.25 / 0.88, 0.17 / 0.49 / 0.89 and 0.12 / 0.27 / 0.78 for the 100k model. d and KS stay worse than the training-average prediction (KS about 0.80) for all three, far above the noise floor of a second simulation (KS 0.10–0.16): the hand-written equations remain outside what the synthetic corpus teaches, however many synthetic models it has. The coupled-only model, evaluated on all test draws, predicts coupling where there is none (uncoupled median d 0.11, KS 0.53, vs 0.00 and 0.03). Per-run figures: `outputs/report_sinh/{sinh_ptok_raw_coupled_only,sinh_ptok_raw_m300k,sinh_ptok_raw_m300k_s400k}/figures/`.

**Why the reference models fail: their variants (2026-11-04).** The best model predicts every fitted set as uncoupled (predicted mean FC 0.000–0.018 against simulated 0.25–0.49), at any coupling gain from 0.01× to 1000× the fitted one. The inputs are inside the training ranges (SC, parameter means and spreads, gains, constants, DAG size), and on synthetic test draws whose simulated mean FC and FCD resemble the reference simulations the model is accurate (d 0.02–0.04, KS 0.12–0.19). To separate the equation from the fitted operating point, each model was also simulated (sim/reference_eval.py, `scripts/submit_reference_variants.py`, 153 single-CPU jobs) at its 50 fitted sets with every regional map redrawn i.i.d. with the same mean and SD (*scrambled*: operating point kept, spatial structure and FIC's per-region $w_{IE}$ balance removed) and at 10,000 corpus draws of the card (*random*, `sampler.draw_parameters`), and evaluated with `scripts/reference_variants_compare.py` (`sinh_ptok_raw_m300k_s400k`; regime call = predicted mean FC > 0.05):

| rows | usable rows | coupled share | coupled recall | uncoupled recall | coupled 1 − r / d / KS | uncoupled d / KS |
|---|---|---|---|---|---|---|
| synthetic test (20k of the final-evaluation rows) | 20,000 | 0.215 | 0.883 | 0.978 | 0.30 / 0.019 / 0.13 | 0.001 / 0.033 |
| MFM fitted | 50 | 0.92 | 0.00 | (4 rows) | 0.42 / 0.27 / 0.89 | — |
| MFM scrambled | 50 | 0.48 | 0.00 | 1.00 | 0.47 / 0.13 / 0.86 | 0.016 / 0.31 |
| MFM random | 3,635 | 0.012 | 0.36 | 0.997 | 0.39 / 0.020 / 0.30 | 0.001 / 0.033 |
| FIC fitted | 50 | 0.98 | 0.00 | (1 row) | 0.20 / 0.49 / 0.89 | — |
| FIC scrambled | 50 | 0.08 | 0.00 | 1.00 | 0.53 / 0.058 / 0.57 | 0.026 / 0.15 |
| FIC random | 3,982 | 0.039 | 0.00 | 1.00 | 0.36 / 0.063 / 0.64 | 0.001 / 0.037 |
| Hopf fitted | 50 | 1.00 | 0.00 | — | 0.10 / 0.29 / 0.74 | — |
| Hopf scrambled | 50 | 1.00 | 0.00 | — | 0.09 / 0.41 / 0.74 | — |
| Hopf random | 5,565 | 0.24 | 0.53 | 0.82 | 0.18 / 0.22 / 0.84 | 0.004 / 0.088 |

(Random draws: 53%, 51% and 44% diverged, 11%, 9% and 0% flat, the corpus's usual rates.)

- **Spatial structure is not why the network fails.** It misses every coupled scrambled draw as well (24 MFM, 4 FIC, 50 Hopf). The structure matters to the simulation instead: scrambling turns MFM from 92% to 48% coupled and FIC from 98% to 8%, so the fitted maps (FIC's per-region balance above all) are what put these models in their regime.
- **FIC's coupling comes from its per-region balance, not its topography** (2026-11-04, variants `shuffled`: whole regions permuted, and `scrambled_solved`: scrambled, both with $w_{IE}$ re-solved per region by FIC's rule, `reference_eval.fic_solver`, which reproduces the fitted $w_{IE}$). Fitted 98% coupled (mean FC ≈ 0.49); shuffled 98% (≈ 0.40); scrambled with $w_{IE}$ re-solved 94% (≈ 0.24); scrambled without 8%. So the myelin/gradient arrangement barely matters: what puts FIC in its regime is $w_{IE}$ tuned in every region to that region's $w_{EE}$, $w_{EI}$ and SC input, a dependency between parameters that i.i.d. sampling never produces. The network misses all of them (coupled recall 0 in every variant).
- **Hopf fails on its equation.** At corpus parameters it is coupled as often as a typical corpus model (24%), yet the model is far worse than on synthetic test equations: coupled recall 0.53 vs 0.88, uncoupled recall 0.82 vs 0.98, coupled KS 0.84 vs 0.13. Its one gain shared by two coupling channels never occurs in the grammar (no training model has its $(V, P, K, C)$ and direct observation).
- **MFM and FIC fail in a regime their equations rarely reach.** At corpus parameters they are almost always uncoupled (1.2% and 3.9% coupled), and there the model is at the synthetic baseline (d 0.001, KS 0.033–0.037). Their coupled draws it rarely recognises (recall 0.36 and 0.00), and the fitted sets lie in that corner. Synthetic models show the same pattern. With each model's coupled share taken over all its usable draws, the recall of coupled test draws is 0.93 for models coupled in > 90% of draws, 0.90 at 50–90% and 15–50%, 0.75 at 5–15% and 0.53 at 0–5% (all 88,189 coupled test draws). Of the 300k training models, 31% never couple, 6.7% couple in 0–5% of their draws, 17% in 5–15%, 33% in 15–50%, 8.5% in 50–90% and 3.5% in > 90%; the 0–5% band supplies 1.2% of the coupled training draws (`outputs/analysis/coupled_share_recall.json`). As corpus models, MFM and FIC would sit in the 0–5% band, with recalls (0.36, 0.00) below that band's 0.53.
- So the synthetic distribution does differ from the reference models, in two specific ways: an equation structure the grammar lacks (Hopf), and regimes that are a small corner of an equation's parameter space under i.i.d. sampling, reached by the fits through structured, mutually dependent parameters (MFM, FIC). Reweighting existing draws (oversampling, coupled-only training) repeats the few coupled draws such a model has; covering that corner needs new draws there.

**Coupling classifier** (`sinh_ptok_raw_coupling_cls`, `task: coupling`, train/coupling.py): the same backbone with one MLP on $h_{\text{CLS}}$, trained on binary cross-entropy (coupled vs uncoupled) alone, 100k models. Best val BCE at step ~125k. Against it, the regime that the statistics models imply (predicted mean FC > 0.05; scripts/coupling_report_data.py) on the same test rows:

| model | AUROC | balanced accuracy (at 0.5 / best threshold) | recall coupled | recall uncoupled | recall coupled at 2.7% / 5% false coupled |
|---|---|---|---|---|---|
| classifier | 0.976 | 0.893 / 0.915 | 0.820 | 0.966 | 0.79 / 0.86 |
| statistics, 100k (`sinh_ptok_raw_cost`) | 0.957 | 0.915 / 0.919 | 0.858 | 0.973 | 0.86 / 0.89 |
| statistics, 300k (`sinh_ptok_raw_m300k`) | 0.968 | 0.927 / 0.931 | 0.879 | 0.975 | 0.89 / 0.91 |

- **A dedicated classifier does not beat the regime the statistics model already predicts.** Its higher AUROC comes from ranking at false-coupled rates ≤ 1%; at any practical operating point the statistics model calls the regime as well or better, and the 300k statistics model better still.
- **The misses are not borderline draws.** Half the coupled draws the classifier misses have mean FC > 0.26 and 9% of fully synchronised draws (FC > 0.9) are called uncoupled; recall rises only from 50% at FC 0.05–0.06 to 91% above 0.9.
- **They are new equations.** Among test models with ≥ 5 coupled draws, 4.7% have every coupled draw missed and 12% have most missed; among training models, 0.1% and 0.7%. Coupled recall is no better in models whose draws almost all couple (0.81) than in models that couple on some draws only, so the misses are not draw-level bistability.
- **The hard set is shared.** Of the classifier's 7,711 missed coupled draws, 4,627 are also missed by the 100k statistics model; 3,448 are missed by all three models. Recognising that an unseen equation synchronises remains the open problem, and more training models is so far the only lever that moves it.

### 7.9 CMA-ES draws in training, and every val and test row (decided 2026-11-05, project lead)

With `cma_draws: true`, stage 1 also uses the CMA-ES draws of generation.md §9. `scripts/pack_cmaes.py` packs them into the store beside the split they belong to, as `train_cma`, `val_cma` and `test_cma` (`train/pack.pack_cma_split`). The store is `training_store_sinh_fixed_gain`.

- **Which draws.** At most 100 per rarely coupled model; generation.md §9 gives the selection. That is about 2.2 M train rows beside 4.15 M base rows (35%), and 0.22 M val rows beside 0.42 M (34%).
- **Weight.** Every draw, base or CMA-ES, weighs the same in training and in validation. An equal weight for each part was considered and dropped for simplicity (project lead). Upweighting would repeat CMA-ES rows, and §7.3 found that oversampling coupled models hurt uncoupled ones. To give the regime more weight, raise the per-model cap instead.
- **A CMA-ES row's model.** Each CMA-ES row refers to its model's row in the base split, so it shares that model's graph and SC. It is z-scored with the train split's statistics. `draws_per_model` limits base draws only: a chosen model brings all its CMA-ES rows.
- **Validation on every val row** (`val_rows: null` in `configs/stage1_sinh.yaml`; before, a fixed random 50,000). With CMA-ES draws that is about 640,000 rows, about a minute per validation, or about 18% more run time when validating every 5,000 steps (kept, project lead). `val/total` and `val/selection` pool both parts. `val/base_total` and `val/cma_total` give each part's total.
- **Final evaluation on every row** (`final_eval_rows: null`). `final/<split>/*` still covers base draws only, so runs with and without CMA-ES draws compare directly. `final/<split>_cma/*` covers the CMA-ES draws, and `final/<split>_pooled/*` covers both.
- **Test size.** Test keeps all 10,000 models. With 1,000, a test-total difference of about 0.05 between runs (for example raw vs embedded θ, §7.7) would be within noise: the paired standard error is about 0.035, against 0.013 with 10,000 models.
- **Re-evaluating older runs.** A run evaluated before this change can be evaluated the same way with `scripts/evaluate_final.py --set final_eval_rows=null cma_draws=true`. Done on 2026-11-08 for every `stage1_sinh` statistics run, with `--splits val test` so that `final/train/*` keeps its 200,000 rows. Report data uses `scripts/model_report_data.py --set final_eval_rows=null --reference-config configs/reference_eval_sinh.yaml`. The old files are kept as `final_eval_200k.npz` and `report_data_200k.npz`.

### 7.10 CMA-ES draws: first result (2026-11-08)

`sinh_fg_ptok_raw_cost_cma` is the fixed-gain baseline `sinh_fg_ptok_raw_cost` (parameter tokens, raw θ, cost loss, 100k models, 200k steps) with `cma_draws: true`. Its best checkpoint is step 165,000; the run took 4.7 h on an H100. The baseline was re-evaluated on the same rows (`evaluate_final.py --set final_eval_rows=null cma_draws=true`). Tables: `outputs/report_sinh_fg/comparison_table.md`; figures: `outputs/report_sinh/sinh_fg_ptok_raw_cost{,_cma}/figures/`.

| test rows | baseline | + CMA-ES draws |
|---|---|---|
| base draws (421k): total MSE / R² FC | 0.957 / 0.752 | 0.995 / 0.740 |
| base, coupled draws: 1 − r / d / KS (medians) | 0.347 / 0.030 / 0.171 | 0.333 / 0.031 / 0.186 |
| CMA-ES draws (220k): total MSE | 2.83 | 2.55 |
| CMA-ES, coupled draws: 1 − r / d / KS | 0.596 / 0.107 / 0.277 | 0.510 / 0.079 / 0.228 |
| base + CMA-ES: total MSE | 1.601 | 1.530 |

- **CMA-ES draws are predicted better.** Per model, every model weighted equally, the test-CMA total falls by 0.28 ± 0.07 (95% interval).
- **Base draws are slightly worse.** The total is 0.04 higher when every draw counts equally. With every model weighted equally the change is +0.023 ± 0.025, within noise.
- **The targeted models gain nothing on their base draws.** For models with 0 < coupled share ≤ 15%, the change is +0.003 ± 0.023.
- **CMA-ES draws of unseen equations stay hard.** The total is 1.51 on the CMA-ES draws of training models and 2.55 on those of test models.

**Reference models.** At the published test fits (50 sets each; medians; noise floor in brackets):

| | MFM 1 − r / d / KS | FIC 1 − r / d / KS | Hopf 1 − r / d / KS |
|---|---|---|---|
| baseline | 0.40 / 0.25 / 0.89 | 0.24 / 0.49 / 0.89 | 0.13 / 0.11 / 0.70 |
| + CMA-ES draws | 0.51 / 0.24 / 0.89 | 0.55 / 0.49 / 0.90 | 0.53 / 0.30 / 0.89 |
| noise floor | (0.07 / 0.01 / 0.11) | (0.06 / 0.03 / 0.14) | (0.05 / 0.03 / 0.16) |

The regime call (`scripts/reference_variants_compare.py`; the share of simulated-coupled sets called coupled) gives the same picture:

| | MFM fitted / random | FIC fitted / random | Hopf fitted / random |
|---|---|---|---|
| baseline | 0 / 0.27 | 0 / 0 | 1.00 / 0.90 |
| + CMA-ES draws | 0 / 0.21 | 0 / 0 | 0 / 0.50 |
| old corpus, 300k models, 400k steps (§7.8) | 0 / 0.36 | 0 / 0 | 0 / 0.53 |

- **MFM and FIC are not helped.** Both models still predict a mean FC near 0 for the fitted sets, against a simulated 0.28 (MFM) and 0.49 (FIC). With CMA-ES draws, the FC pattern (1 − r) is worse than the training-average prediction: MFM 0.51 vs 0.48, FIC 0.55 vs 0.43.
- **Hopf: the fixed-gain baseline gets it right, and CMA-ES draws undo this.** The baseline predicts a mean FC of 0.39 for the fitted sets (simulated 0.30), with 1 − r 0.13, d 0.11 and KS 0.70. The old-corpus models never managed this (§7.8). With CMA-ES draws the prediction falls back to 0.002.
- **Caveat.** Each is a single training run, so the size of the training-seed effect on the Hopf call is not known.

### 7.11 Why CMA-ES draws did not help (2026-11-09)

Diagnostics of §7.10's two runs. They use the best checkpoints and the fixed-gain test split unless stated otherwise. Scratch analyses, not scripts:
- 560 test rows re-simulated twice with fresh initial state and noise, at the same parameters (48 CMA-ES-targeted models, 5 CMA-ES and 5 base draws each; 16 other models, 5 base draws each);
- regime calls on 4,000 CMA-ES and 10,000 base test rows;
- every saved checkpoint on the reference fits.

**What CMA-ES draws do on synthetic data.** They shift the regime call towards coupling where coupling is rare, a little:

| test rows | called coupled: baseline | + CMA-ES draws |
|---|---|---|
| CMA-ES draws (75% coupled) | 0.56 | 0.66 |
| coupled base draws of the targeted models (0 < share ≤ 15%) | 0.64 | 0.73 |
| uncoupled base draws of the targeted models (false coupled) | 0.027 | 0.044 |
| coupled / uncoupled base draws of other models | 0.86 / 0.036 | 0.87 / 0.042 |

The total MSE of the targeted models' base draws does not move (per model +0.003 ± 0.023). Their coupled draws are the hardest rows in the test set (total about 3.4 in the re-simulated sample, both runs).

**Why the reference models are not reached.**
- **FIC lies outside what CMA-ES can draw.** CMA-ES searches only the 2P levels and spreads. Regional values remain i.i.d. across regions, as in base draws. FIC's regime needs $w_{IE}$ tuned per region to that region's other parameters and SC input (§7.8).
- **MFM fails on its equation, not on the parameter family.** Its scrambled maps are i.i.d. draws at the fitted mean and SD: 24 of 50 are coupled, and both runs call none of them (predicted mean FC 0.009–0.012 vs 0.14 simulated). CMA-ES draws of other equations do not change this.
- **Hopf's baseline success is a lean, not understanding.** On random Hopf draws the baseline calls 90% of the coupled ones coupled, but also 21% of the uncoupled ones. With CMA-ES draws it calls 50% and 2.4%.
  - Within each run the call is stable: every saved checkpoint of the baseline (155k–200k) calls all 50 fitted sets coupled, and every one of the CMA-ES run (115k–200k) none.
  - It is still one run each. Hopf's equation is outside the grammar, so the extrapolation is fragile.

**What the CMA-ES draws cost.**
- **Near-duplicates.** A model's 100 kept candidates span about 1/7 of the prior's SD in each level and 1/5 in each spread (median SD 0.041 and 0.053 vs 0.29, in CMA-ES coordinates). They are 34% of the training rows but come from 20% of the models.
- **Hard to fit, but not mostly noise.** The re-simulation noise floor of coupled CMA-ES draws is 0.64, against about 0.1 for other draws. Regime flips between repeats are rare: 1% for coupled CMA-ES draws, at most 9% for uncoupled ones. Yet the CMA-ES run fits them to only 1.51 on its training models (base training rows 0.55), and 2.45 on test models. So most of their error is reducible.
- **They reweight the loss for every row.** The learned scales follow each group's mean loss over the pooled rows ($s_g^2 \approx L_g$). Relative to the baseline, the weight $1/2s_g^2$ falls to:
  - 0.40× for pairwise FC
  - 0.52× for d
  - 0.60× for regional
  - 0.64× for FCD
  - 0.70× for KS
  - 0.76× for FC moments

  It rises to 1.13× for 1 − r.

  This matches the change on base draws: pairwise, regional and FC moments a little worse, 1 − r of coupled draws a little better.
- **Where the base change sits.** Per model by coupled share (test; val in brackets), all within noise except val's never-coupled band:
  - never coupled: +0.007 ± 0.033 (+0.039 ± 0.029)
  - 0–15%: +0.003 ± 0.023 (−0.003 ± 0.025)
  - 15–50%: +0.013 ± 0.041 (−0.015 ± 0.040)
  - over 50%: +0.11 ± 0.12 (+0.12 ± 0.16)
- **Training curves.** Base val tracks the baseline until about step 120k. The gap (0.925 vs 0.94) opens only in the low-learning-rate phase.

### 7.12 The anchored corpus (2026-11-13)

The baseline recipe (`configs/stage1_sinh.yaml`, parameter tokens, θ raw, cost loss) on the anchored corpus (`outputs/training_store_anchored`, generation.md §14): 100,000 models, 6.16 M training rows (fixed-gain store 4.15 M). Two runs on an H200: `anch_ptok_raw_cost`, 200k steps = 8.3 passes, 5.0 h, best step 140k; and `anch_ptok_raw_cost_s300k`, 300k steps = 12.5 passes (the fixed-gain baseline's number of passes), 7.4 h, best step 195k. Table: `outputs/report_anchored/comparison_table.md` (`scripts/comparison_table.py --runs anchored`); figures in `outputs/report_sinh/anch_ptok_raw_cost*/figures`, learning curves against the fixed-gain baseline in `outputs/report_sinh/anch_ptok_raw_cost/figures/learning_curves_vs_fixed_gain.png`.

**What compares across corpora.** Each corpus has its own val and test models and its own normalisation. MSE totals and R² of FC do not compare: the pairwise target's SD is 0.424 on the anchored corpus and 1.596 on the fixed-gain one, whose FC variance was mostly synchronised drift. The cost terms are in raw units but over each corpus's own coupled and uncoupled draws, which are different populations: about the same coupled share of test rows (21.1% vs 21.6%), but synchronised draws (mean FC ≥ 0.9) are 0.9% of the anchored test rows against 9.1% of the fixed-gain ones. The reference models are the same simulations for every run and compare directly.

**Synthetic test draws** (every test row; median cost terms):

| | fixed-gain baseline | anchored, 200k | anchored, 300k |
|---|---|---|---|
| R² of FC, test / trained rows | 0.752 / 0.905 | 0.325 / 0.662 | 0.329 / 0.678 |
| coupled 1 − r / d / KS | 0.347 / 0.029 / 0.171 | 0.230 / 0.050 / 0.394 | 0.231 / 0.054 / 0.414 |
| uncoupled d / KS | 0.001 / 0.035 | 0.002 / 0.061 | 0.002 / 0.063 |
| coupled draws called coupled (20,000 test rows) | 0.85 | 0.71 | 0.72 |

Against the training-average reference the anchored model is well ahead on its own test draws (coupled 1 − r 0.23 vs 0.59, KS 0.39 vs 0.72).

- **Longer training does not help.** 300k steps fit the trained rows a little better (total 0.919 vs 0.969) and leave val and test where they were.
- **The gap is to new equations, and it opens early.** Val total falls from 2.44 to 2.17 in the first 20k steps and then only to 1.90; the trained rows fall from 2.4 to about 0.9. Val KS (all draws) is flat at about 0.22 from step 100k while train KS falls to 0.13. On the fixed-gain corpus val kept improving until about step 150k.
- **Val is unsteady.** R² of FC sits near 0.2 for most of training and jumps to about 0.3 late (step 140k in one run, 195k in the other); the best checkpoints are those jumps.

**Reference models.** Every fitted set is still called uncoupled.

| | fixed-gain baseline | anchored, 200k | anchored, 300k |
|---|---|---|---|
| MFM fitted (46 coupled): called coupled / 1 − r / d / KS | 0 / 0.40 / 0.25 / 0.89 | 1 / 0.60 / 0.24 / 0.89 | 1 / 0.49 / 0.25 / 0.88 |
| FIC fitted (49 coupled) | 0 / 0.24 / 0.49 / 0.89 | 0 / 0.36 / 0.49 / 0.89 | 0 / 0.39 / 0.49 / 0.89 |
| Hopf fitted (50 coupled) | 50 / 0.13 / 0.11 / 0.70 | 0 / 0.31 / 0.30 / 0.90 | 3 / 0.18 / 0.27 / 0.90 |
| random draws of the card, coupled recall: MFM (44) / FIC (157) / Hopf (1,333) | 0.27 / 0.00 / 0.90 | 0.61 / 0.00 / 0.89 | 0.61 / 0.00 / 0.89 |
| Hopf random draws, uncoupled called coupled | 0.21 | 0.27 | 0.18 |

(1 − r, d, KS: medians over the 50 fitted sets, scripts/model_report_data.py; called coupled and recall: scripts/reference_variants_compare.py, predicted mean FC > 0.05.) Predicted mean FC of the fitted sets is 0.01 (MFM), 0.00 (FIC) and 0.01 (Hopf), against 0.25, 0.49 and 0.30 simulated.

- **MFM's random draws are the one gain** (coupled recall 0.27 → 0.61, on 44 draws); its fitted and scrambled sets are still missed.
- **The fixed-gain baseline's Hopf call is lost**, as with CMA-ES draws (§7.10); §7.11 found it to be a lean.
- **Two of the three fitted sets lie outside the anchored prior.** Under `ratio_prior: upper` (ratios 0.1–10) FIC's fitted coupling ratio (0.004–0.1) is below the range, and Hopf's coefficient a (0.005–0.097) is below the rate floor with a ratio of about 38. MFM's ratio (2.5) is inside, so its miss is not a coverage gap of the ratio prior.

### 7.13 Why the reference models fail (diagnosis, 2026-11-16)

Every stage-1 model so far predicts the fitted MFM, FIC and Hopf sets as uncoupled. This section is the diagnosis; no model or corpus was changed. Scripts and results: `outputs/diagnosis_reference_20261116` (`lna.py` is the analytic tool; figure `outputs/report_anchored/figures/reference_gain_sweep.png`). Network: `anch_ptok_raw_cost`, step 140k, unless stated.

**Ruled out.**
- *Evaluation.* Predictions are de-normalised with the training store's statistics and simulations with the reference store's (`report.predict_fc_fcd`); the parameters reach the network in the same encoding as in training.
- *Inputs out of range.* The fitted gains and regional levels lie between the 15th and 90th percentile of the anchored training rows, the regional spreads between the 12th and 40th (Hopf's ω, nearly uniform over regions, at the 2nd). The one value outside the prior is Hopf's a (0.005–0.097/s), below the corpus's rate floor of 0.1/s.

**An analytic reference: the linearised network.** For one draw: the fixed point of the noise-free network (from the simulation's initial state), its Jacobian A and noise input B, and the FC the linearised network would show (equal-time covariance for direct observation; the cross-spectrum weighted by the linearised Balloon-Windkessel response over the scan's frequencies otherwise). It needs no simulation. The unoptimised script takes about 0.15 CPU-s per draw; a corpus simulation, in batches of 100 draws, takes about 2.

| | analytic FC | network |
|---|---|---|
| fitted MFM / FIC / Hopf sets, FC pattern 1 − r against simulation | 0.033 / 0.037 / 0.038 | 0.60 / 0.36 / 0.31 |
| the same, d | 0.009 / 0.058 / 0.109 | 0.24 / 0.49 / 0.30 |
| (a second simulation of the same parameters, 1 − r) | 0.070 / 0.058 / 0.048 | |
| 4,712 rows of 600 random test models: coupled or not, share right | 0.967 (of the 93.8% with a stable fixed point) | 0.905 (0.897 on all rows) |
| their coupled rows: FC pattern 1 − r / d | 0.098 / 0.012 | 0.203 / 0.044 |

So the statistics are determined by the inputs through a computation of known form (solve the fixed point, then the linear response), and the network does not carry it out for the reference models. The 6% of rows without a stable fixed point (28% of them coupled) are outside this analysis.

**FCD from the same linearisation (`fcd_lna.py`).** The FCD CDF has no closed form, but the linearised network fixes the BOLD cross-spectrum, so one surrogate Gaussian series with that spectrum (1,200 frames; a 32 times finer grid for direct observation) can be summarised by `summary.summarize` like a simulation. Median KS against the stored simulation of the fitted sets: MFM 0.119, FIC 0.183, Hopf 0.580; between two simulations of the same parameters 0.115, 0.139, 0.156; the network 0.89, 0.89, 0.90. The linearisation gives MFM's FCD at the noise floor and FIC's near it. Hopf's mismatch is not the linearisation but the time step: the simulator integrates with Euler steps of 1 ms, which weaken the damping of an oscillating mode by ω² dt / 2 (Hopf: ω of 6–12 rad/s, so the slowest mode decays at 0.048/s in the simulation against 0.109/s in continuous time). With the Euler map in place of continuous time (`discrete.py`: x ← (I + dt A) x + √dt B ξ) Hopf's analytic mean FC is 0.309 (simulation 0.302; continuous 0.174), its surrogate FCD has KS 0.167, and one surrogate's FC pattern is 1 − r = 0.046 from the simulation; MFM and FIC, which do not oscillate, are unchanged. So the simulated Hopf is not the continuous-time Hopf at these parameters, a property of the simulator worth knowing in itself. Not yet tested on synthetic draws.

**What is special about the fitted sets: they sit on a ridge.**

| slowest collective mode / local rate (1/s) | MFM | FIC | Hopf |
|---|---|---|---|
| median over the fitted sets | 1.4 / 9.8 | 0.13 / 155 | 0.11 / 1.0 |

Median mean FC of the fitted sets when one input is scaled (simulation; the analytic FC agrees, see the figure):

| | ×0.9 | ×0.95 | ×0.98 | fitted | ×1.02 | ×1.05 | ×1.1 |
|---|---|---|---|---|---|---|---|
| MFM, gain G | 0.084 | 0.114 | | 0.244 | | 0.045 | 0.040 |
| MFM, drive I | 0.040 | 0.045 | | 0.244 | | 0.107 | 0.069 |
| FIC, gain G | 0.069 | 0.116 | | 0.473 | | 0.253 | 0.193 |
| FIC, w_EE | | 0.045 | 0.083 | 0.473 | 0.157 | 0.087 | |
| Hopf, gain g | ×0.5: 0.131 | | | 0.299 | | | ×2: 0.643 |

- **MFM** is fitted just below an instability of its fixed point: 5% more or less gain halves the FC or worse. In the network's input (asinh(x / 10⁻⁴) / 19.1) a 5% change is 0.0026 on a scale of about ±1.
- **FIC** is coupled only where each region's w_IE balances its w_EE, w_EI and its SC row: a 2% change of w_EE alone takes the FC from 0.47 to 0.08–0.16. With w_IE re-solved for each gain (the model's own parametrisation) the analytic FC varies smoothly with G (0.19, 0.39, 0.53, 0.65, 0.67 at ×0.7, ×0.9, ×1, ×1.1, ×1.2). The network reads w_IE as a free regional map, in which the fitted sets are a thin surface that independent regional draws never reach (§7.8).
- **Hopf** is not on a ridge: its FC varies smoothly with g, a and ω.
- **Both networks are flat across MFM's and FIC's sweeps** (predicted mean FC 0.007–0.017 and 0.000). On Hopf the fixed-gain network follows the gain (0.21 → 0.55 from ×0.5 to ×2; simulation 0.13 → 0.64) and the anchored one is flat at 0.007.
- **The corpus has almost no draws like this.** Of the sample's coupled rows, 0.8% lose more than 70% of their analytic FC when every gain is scaled by 0.8 (MFM's fitted sets lose 82%); the median coupled row keeps 82%. Fitted sets are the output of an optimisation that climbs to the ridge; random draws land on it with probability about its width.

**The same failure on synthetic test models.** Share of coupled rows the network calls coupled (predicted mean FC > 0.05), 20,000 random test rows; in brackets on 19,568 rows it trained on:

| the model's channel | one state | two states | three or more |
|---|---|---|---|
| diffusive, at the derivative | 0.93 (0.90) | 0.60 (0.80) | 0.34 (0.67) |
| diffusive, into the transfer input | 0.85 (0.88) | 0.48 (0.76) | 0.08 (0.74) |
| direct, at the derivative | 0.79 (0.81) | 0.39 (0.80) | 0.39 (0.74) |
| direct, into the transfer input (MFM, FIC) | 0.52 (0.54) | 0.10 (0.54) | 0.19 (0.43) |
| two channels | 0.88 (0.91) | 0.54 (0.84) | 0.47 (0.88) |

- **Direct coupling into the transfer input is not learned even on the training rows** (0.54, against 0.8–0.9 for every other mechanism). It is 5.6% of the coupled rows, and such a model couples only in a window of its parameters (7% of its rows). Test rows of this kind with a simulated mean FC of 0.2–0.5 get a median predicted mean FC of 0.008: what the reference models get.
- **Models with two or more states are fitted but not generalised** (two states: 0.76–0.84 on trained rows, 0.39–0.60 on test). Among the 100,000 training models, the 45,159 one-state models share 9,825 structures and 90.5% of one-state test models have a structure seen in training; the 43,683 two-state models have 42,980 structures and 2.7% of two-state test models have a seen one; no structure with three or more states repeats. For one state the test is interpolation between seen equations; from two states on it is not.
- **Rarely coupled models are missed**: 0.37 for models with under 5% of their rows coupled, 0.82 for those with over 90%.

**The three reference models.**

| | why it is missed |
|---|---|
| MFM | one state, direct coupling into the transfer input, fitted within 5% of an instability: the mechanism the network fits worst, at a sharpness the corpus lacks |
| FIC | the same mechanism with two states (0.10 on synthetic test rows), on a balanced surface that independent regional maps do not reach |
| Hopf | two states, two channels sharing one gain (outside the grammar), a decay rate below the anchored corpus's floor. The fixed-gain corpus had slow models and its network leaned towards coupling for them (§7.11); the anchored corpus removed them |

The anchored prior made more models robustly coupled (coupling follows the designed ratio), which is what the network already learns. It did not add the reference models' regime: a narrow ridge next to an instability, reached through the transfer input.

### 7.14 The linearised network as a library module, and a pilot (2026-11-16)

Decided by the project lead: give the network the analytic FC as an input, and test a second arm with the analytic FC and FCD. This section covers the feature computation; where the features enter the network is not decided yet.

`sim/linear.py` (tests: `tests/test_linear.py`) replaces the diagnosis script of §7.13 and differs from it in three ways:

- **The simulator's map, not continuous time.** The states follow z ← (I + dt A) z + √dt B ξ, as `sim/integrate.py` steps them. Stability is that of this map.
- **Hemodynamics inside the system.** Under Balloon-Windkessel each region's four hemodynamic states, linearised at the steady state for that region's resting observable, are appended to the state vector; there is no frequency grid. FC is the stationary covariance of the map read out through the BOLD signal.
- **Exact surrogates.** Sampled every TR the map is z ← Mⁿ z + η with cov(η) = S − Mⁿ S Mⁿᵀ, so a Gaussian series with the linearised network's statistics is drawn directly and `summary.summarize` gives its FCD.

**Reference models** (50 fitted sets each; FCD from the mean CDF of 4 surrogates):

| | MFM | FIC | Hopf |
|---|---|---|---|
| FC pattern 1 − r / d against simulation | 0.033 / 0.009 | 0.037 / 0.059 | 0.025 / 0.015 |
| FCD KS against simulation | 0.124 | 0.147 | 0.113 |
| FCD KS between two simulations | 0.115 | 0.139 | 0.156 |

**Synthetic pilot** (the 4,712 test rows of §7.13; network = `anch_ptok_raw_cost`):

| outcome | share of rows | simulated coupled |
|---|---|---|
| stable | 92.0% | 19% |
| unstable under the map | 6.0% | 32% |
| no fixed point found | 2.0% | 25% |

(With the fallback added after the first pilot: where the implicit search finds no fixed point, or one the map leaves, the noise-free map itself is run for 300 s and polished. Without it: 89.3 / 6.7 / 4.0%.)

| stable rows | analytic | network |
|---|---|---|
| coupled or not, share right | 0.980 | |
| coupled rows: FC pattern 1 − r / d | 0.078 / 0.008 | 0.191 / 0.042 |
| coupled rows: FCD KS (1 surrogate / mean of 4) | 0.116 / 0.089 | 0.336 |
| uncoupled rows: FCD KS (1 surrogate / mean of 4) | 0.048 / 0.038 | 0.059 |

- Where the slowest mode decays below 0.02/s (3.5% of the stable rows) the regime is right in 82% and the coupled rows' KS is 0.17; elsewhere 98–99% and 0.08–0.09.
- By number of states, the share of rows that are stable is 96% (one), 90% (two), 88% (three).
- **A property of the corpus found on the way.** 4.7% of the rows are stable in continuous time but not under the 1-ms Euler step: two thirds of them have a mode faster than 2,000/s, Euler's limit at this step (the anchored prior caps rates at 1,000/s at nominal values, and a draw moves the levels by up to half a decade); the rest have fast oscillating modes. These simulations did not diverge, so what they show is partly the integrator.
- **Cost.** 0.12 CPU-s per row for the linearisation and FC, 0.13 for each surrogate with its FCD (0.02–0.37 and 0.08–0.25 by model size): 0.25 with one surrogate, 0.57 with four. For the anchored store's 7.4 M rows: about 250 CPU-h for FC alone, 510 with one surrogate, 1,170 with four.

**What the draws without an answer do** (the noise-free map run for 300 s from the simulation's start, first pilot's 505 such rows = 10.7%): 3.6% of all rows oscillate on their own (median period 15 ms); 2.8% flip sign every step, an artefact of the 1-ms step; 3.3% settle at a fixed point the implicit search had missed (what the fallback now recovers); 0.6% are still drifting after 300 s; 0.5% diverge without noise. The grammar allows a growth-sign $L$ diagonal (probability 0.2 per variable): rows of models with one are without an answer in 20% of cases against 10%, but they are 7% of the rows, so most such draws have leaks only and lose their fixed point through the nonlinear term, the coupling or the time step.

**Which corpus.** The same pilot on 600 random test models of the fixed-gain corpus (4,643 rows), with the fallback:

| | anchored | fixed-gain |
|---|---|---|
| stable | 92.0% | 81.3% |
| stable and slowest mode faster than 0.02/s | 88.8% | 62.5% |
| share of the coupled rows that are stable / stable and faster than 0.02/s | 88% / 82% | 64% / 24% |
| stable and faster than 0.02/s: regime right, coupled 1 − r | 0.986, 0.071 | 0.984, 0.080 |
| stable and slower than 0.02/s: regime right, coupled 1 − r | 0.827, 0.395 | 0.767, 0.743 |

Where the slowest mode is faster than 0.02/s the analysis is equally good on both corpora. The fixed-gain corpus has few coupled draws there: 40% of its coupled rows are slower (rates down to 10⁻⁴/s against an 864-s scan; §12 of generation.md found half of that corpus's coupled draws stay coupled with every gain at zero), and 36% have no answer, mostly models still drifting after 300 s.

### 7.15 Analytic statistics as network inputs (2026-11-16; implemented, features being computed)

Decided by the project lead: the anchored corpus; analytic FC, and in a second arm FC and FCD; each fed in one place or in both (the simpler one is preferred if it does as well); a learned "missing" vector for draws without an analytic answer; 4 surrogates per draw for the FCD.

**Features** (`train/analytic.py`, `scripts/submit_analytic.py`, `pack_analytic.py`): per store row, `analytic_status` (stable, unstable, none, a region without variance), `analytic_decay`, `analytic_pairwise` (arctanh of the analytic FC, z-scored at load like the pairwise target) and `analytic_fcd` (mean CDF of 4 surrogates). Submitted 2026-11-16 for the anchored store: 600 jobs of 200 store models, from the frozen checkout `outputs/analytic/code_5cda2db`. The reference-model stores get theirs from `scripts/analytic_reference.py`.

**Where they enter** (`Stage1Config.analytic`: none | fc | fc_fcd; `analytic_inputs`: heads | tokens | both):

- **heads.** The prediction starts from the analytic value and the head learns the correction. FC (the `mlp_concat` head): $\widehat{FC}_{ij} = g(h_\text{CLS})\,a_{ij} + \text{MLP}([r_i \,\|\, r_j \,\|\, h_\text{CLS} \,\|\, W_a[a_{ij}, \text{valid}]])$, symmetrised as before. FCD: $\text{softmax}(\text{MLP}(h_\text{CLS}) + \text{MLP}_a([A, \text{valid}]) + g'(h_\text{CLS}) \log(\Delta A + 10^{-4}))$, cumulated, with $A$ the analytic CDF. The gates $g, g'$ are 1 plus a linear map of $h_\text{CLS}$ that starts at zero. Without an analytic value the starting term is dropped.
- **tokens.** 68 region tokens, each an MLP of the region's row of the analytic FC (as the SC row enters a parameter token), and one global token (analytic mean FC, the slowest mode's decay rate as $\text{clip}(\log_{10}, \pm 3)/3$, whether there is an FCD, and with `fc_fcd` the analytic CDF), after the parameter tokens with a fourth segment embedding. A draw without an analytic FC gets a learned missing vector in place of each. $r_i$ stays the mean of region $i$'s parameter-token outputs.
- The regional and FC-moment heads are unchanged; with `heads` alone they see no analytic input.

Six runs are planned on the baseline recipe (`anch_ptok_raw_cost`): {fc, fc_fcd} × {heads, tokens, both}. The three `fc` runs go first (project lead, 2026-11-16), to settle one place or both.

**Features computed (2026-11-16).** 599 of the 600 jobs finished (1,130 CPU-h, 1.9 h per job, 0.9 GB); one failed on a row whose covariance equation was singular (an eigenvalue of the map at −1 within rounding, from Balloon-Windkessel's own rates at an extreme resting flow). `sim/linear.py` now also requires the map with the hemodynamic states to contract and reports a singular equation as unstable; that chunk (train models 37,200–37,399) was recomputed with the fix, the others stand (24 of 574,807 stable val rows show an FC at the arctanh clip).

| | train | val | test |
|---|---|---|---|
| rows | 6,156,118 | 619,477 | 616,459 |
| stable / unstable / none / no variance | 93.1 / 4.3 / 2.5 / 0.07% | 92.8 / 4.5 / 2.6 / 0.08% | 93.1 / 4.4 / 2.4 / 0.08% |
| 20,000 stable rows: coupled or not, share right | 0.977 | 0.977 | 0.977 |
| their coupled rows: recall, \|d\| of mean FC, FCD KS | 0.923, 0.007, 0.090 | 0.919, 0.007, 0.091 | 0.923, 0.007, 0.096 |

Reference stores (`analytic_reference.py`): every fitted MFM, FIC and Hopf set is stable; of the random draws of the cards 91% (MFM), 94% (FIC), 81% (Hopf).

**Runs** `anch_anfc_heads`, `anch_anfc_tokens`, `anch_anfc_both` submitted 2026-11-16 22:20 (L40S, jobs 3646616–8, 24 h), after an 8-step CPU run of each on the packed store. A first submission with 12 h was cancelled after 26 minutes: an L40S runs about 3.5 steps/s against 12 on the H200, so 200k steps take about 15 h.

### 7.16 Analytic inputs: results of the six runs (2026-11-17)

All six runs of §7.15 finished (L40S, about 10 h each; one seed each). Best steps: `anch_anfc_heads` 180k, `_tokens` 115k, `_both` 130k; `anch_anfcd_heads` 175k, `_tokens` 160k, `_both` 115k. Baseline: `anch_ptok_raw_cost` (§7.12).

**Synthetic test** (every test row; cost terms: medians over coupled draws):

| analytic input | where | MSE total | regional / FC moments | R² FC | 1 − r | d | KS | KS uncoupled |
|---|---|---|---|---|---|---|---|---|
| none (baseline) | | 1.944 | 0.556 / 0.576 | 0.325 | 0.230 | 0.050 | 0.394 | 0.061 |
| FC | heads | 1.728 | 0.561 / 0.594 | 0.527 | 0.112 | 0.008 | 0.403 | 0.061 |
| FC | tokens | 1.536 | 0.539 / 0.345 | 0.453 | 0.189 | 0.009 | 0.120 | 0.040 |
| FC | both | 1.487 | 0.527 / 0.337 | 0.478 | 0.111 | 0.008 | 0.118 | 0.039 |
| FC + FCD | heads | 1.750 | 0.571 / 0.629 | 0.538 | 0.112 | 0.008 | 0.113 | 0.042 |
| FC + FCD | tokens | 1.489 | 0.523 / 0.329 | 0.465 | 0.173 | 0.009 | 0.103 | 0.038 |
| FC + FCD | both | 1.535 | 0.549 / 0.342 | 0.460 | 0.111 | 0.008 | 0.105 | 0.039 |

**Reference models at their fitted sets** (medians over the coupled sets; `reference_variants_compare.py`). Every run with an analytic input calls every coupled fitted set coupled (the baseline: 1 of 46, 0 of 49, 0 of 50).

| analytic input | where | MFM 1 − r / d / KS | FIC 1 − r / d / KS | Hopf 1 − r / d / KS |
|---|---|---|---|---|
| none (baseline) | | 0.56 / 0.25 / 0.89 | 0.35 / 0.49 / 0.89 | 0.30 / 0.30 / 0.90 |
| FC | heads | 0.03 / 0.01 / 0.89 | 0.06 / 0.05 / 0.89 | 0.03 / 0.02 / 0.90 |
| FC | tokens | 0.44 / 0.01 / 0.23 | 0.18 / 0.06 / 0.20 | 0.08 / 0.02 / 0.53 |
| FC | both | 0.03 / 0.01 / 0.10 | 0.04 / 0.06 / 0.17 | 0.02 / 0.01 / 0.78 |
| FC + FCD | heads | 0.03 / 0.01 / 0.14 | 0.04 / 0.06 / 0.19 | 0.02 / 0.02 / 0.14 |
| FC + FCD | tokens | 0.20 / 0.01 / 0.11 | 0.06 / 0.06 / 0.15 | 0.08 / 0.02 / 0.13 |
| FC + FCD | both | 0.03 / 0.01 / 0.14 | 0.04 / 0.06 / 0.15 | 0.02 / 0.02 / 0.13 |
| a second simulation of the same parameters | | 0.07 / 0.01 / 0.11 | 0.06 / 0.03 / 0.14 | 0.05 / 0.03 / 0.16 |

Coupled recall on random draws of the cards (baseline → FC + FCD in the heads): MFM 0.61 → 0.84 (44 coupled draws), FIC 0.00 → 0.85 (157), Hopf 0.89 → 0.96 (1,333; uncoupled draws called coupled 0.27 → 0.22).

**One place or both.**

- **The heads carry the FC pattern.** Tokens alone leave 1 − r at 0.17–0.19 on the synthetic test and 0.20–0.44 on MFM: 2,278 edge values do not pass through 68 region vectors intact.
- **Tokens carry the global information.** With the analytic FC alone, the tokens bring the FCD (KS 0.39 → 0.12) and the FC moments (0.58 → 0.34), which the heads alone do not touch; on Hopf's fitted sets that is not enough (KS 0.53–0.78).
- **With the analytic FCD, the heads alone give all three cost terms**, on the synthetic test (0.112 / 0.008 / 0.113) and on the three reference models (at the level of a second simulation). Adding tokens changes the cost terms little (KS 0.105) and improves the regional statistics and FC moments (MSE total 1.54 against 1.75).
- The simplest architecture that reaches the reference models is therefore **analytic FC and FCD in the heads** (`anch_anfcd_heads`); `both` adds the regional and FC-moment gains.

**What the network adds to the analytic values.** In the heads-only runs the FC gate is 0.99 (5–95%: 0.97–1.00) and the correction MLP's mean contribution about 0.00 in z units, on the synthetic test and on the reference sets alike: where there is an analytic FC the prediction is the analytic FC. The 20,000 test rows by whether the row has one (90% of the coupled rows do):

| coupled rows | recall | 1 − r | d | KS |
|---|---|---|---|---|
| with an analytic answer: baseline | 0.74 | 0.215 | 0.043 | 0.354 |
| with an analytic answer: FC + FCD, heads | 0.94 | 0.100 | 0.007 | 0.101 |
| without: baseline | 0.43 | 0.678 | 0.136 | 0.810 |
| without: FC + FCD, heads | 0.50 | 0.709 | 0.135 | 0.692 |

The gain is where the linearisation applies; the draws it does not cover (unstable under the map, no fixed point) are predicted as badly as before, and with tokens more of their uncoupled draws are called coupled (0.06 → 0.11–0.20).

**An evaluation error found and fixed on the way.** The analytic FC was z-scored with the statistics of the store being read. The reference stores carry another corpus's statistics, so the first evaluation fed the network the analytic FC in other units and under-predicted its level (MFM mean FC 0.04 against 0.27 analytic and 0.28 simulated; d 0.24). `TrainingStore(analytic_norm=...)` now takes the statistics of the store the model was trained on (`Stage1Module.pairwise_norm`). The synthetic numbers were not affected.

**Report files** (2026-11-17): `outputs/report_anchored/comparison_table.md` (all runs of the anchored corpus, `comparison_table.py --runs anchored`); per run `outputs/report_sinh/anch_anf*/figures`; learning curves `outputs/report_anchored/figures/learning_curves_analytic.png`. In the curves the coupled 1 − r and d of the analytic runs are flat from the first validation: the analytic FC passes through from the start, and what training adds is the FCD (FC-only tokens) and the regional statistics.

**The draws without an analytic answer** (6.8% of the test rows). They are not worse fits to the empirical data than the others: of the 1% of 200,000 test rows with the lowest cost against their group's empirical FC and FCD, 6.3% have no analytic answer (5% best: 6.3%; 0.1% best: 10.5%, 21 rows). What the noise-free map does for 600 of them, run for 300 s: 40% oscillate on their own (median period 21 ms), 29% flip sign every step (the integrator), 20% settle at a fixed point the tool does not report, 9% are still drifting, 3% diverge. The 633 such rows among the best-fitting 5% have the same composition.

### 7.17 Draws without an analytic answer: the working policy, two fixes, and step artefacts (2026-11-17)

**Working policy** (project lead, 2026-11-17): a draw without an analytic answer is simulated. Whether a draw has one is known before any prediction.

**What those draws do.** `outputs/report_anchored/figures/no_answer_examples.png` shows one example per behaviour: the eigenvalues of the noise-free Jacobian at the fixed point with the stable disc of the 1-ms Euler map ($|1 + dt\,\lambda| < 1$), the noise-free run (the last 50 ms of 300 s at every step, and the whole 300 s), and the corpus simulation with noise. On 600 such test draws (`diag_euler.py`):

- **Flips every step** (29% of them): 94% are stable in continuous time at the fixed point; their fastest mode decays faster than Euler's limit $2/dt$ = 2,000/s (median −2,434/s), so the map alternates.
- **Oscillates on its own** (40%): 70% of those with a fixed point are stable in continuous time; the step undamps a damped oscillation (median Re λ −131/s, |Im λ| 623 rad/s, period 12 ms) or alternates as above. The remaining 30% oscillate in the model itself (median Re λ +5/s, period 300 ms).
- **Settles at a fixed point the tool missed** (20%): autodiff's Jacobian there is not finite (14 of 15 checked): a saturated logistic or Wong-Wang evaluates inf × 0 in the chain rule, while the drift and its finite differences are finite.

The observed signal of a step artefact can look ordinary (the BOLD filter averages the alternation away), but it is the integrator's, not the model's.

**Step 2: the Jacobian.** `sim/linear.py` replaces each non-finite autodiff entry by its central finite difference (drift finite). Stable rows are unchanged: their search never met a non-finite Jacobian.

**Step 3: step artefacts.** New status `integrator`: a fixed point stable in continuous time that the simulator's map does not hold (the model's own modes, or Balloon-Windkessel's at an extreme resting flow). Euler's stable region lies inside Re λ < 0, so the step can only destabilise; this status is exactly the set of draws the step, not the model, makes unstable. Such draws are excluded like diverged draws: `Stage1Config.exclude_step_artefacts` (`TrainingStore.in_use`, every row pool).

**The store patched** (120 jobs, 51 CPU-h; `analytic_features.py --patch`, `pack_analytic.py --patch`; old status and decay kept as `analytic_{status,decay}_v1.npy`). Only rows without a stable answer were recomputed (6.9%).

| share of rows | stable | integrator | unstable | none | no variance |
|---|---|---|---|---|---|
| train, before | 93.1% | — | 4.3% | 2.5% | 0.07% |
| train, after | 94.5% | 3.5% | 1.2% | 0.8% | 0.07% |
| val, after | 94.2% | 3.6% | 1.2% | 0.8% | 0.09% |
| test, after | 94.4% | 3.4% | 1.4% | 0.8% | 0.07% |

Newly answered rows (val 8,713, test 7,459): regime right 0.96; coupled rows |d| 0.012, FCD KS 0.11–0.12. Of the old "unstable" rows 76% (val) are step artefacts; of the old "none" rows 52% are now stable. Step artefacts are 31% coupled and 5% of all coupled val rows. Without an answer and not a step artefact: 2.1% of the rows (unstable 1.2%, none 0.8%, no variance 0.1%), 4% of the coupled rows.

Reference stores (`analytic_reference.py`, old status kept in `outputs/reference_eval_sinh/analytic_v1_backup`): every fitted and scrambled or shuffled set stable; random draws of the cards stable 96.7% (MFM), 98.9% (FIC), 80.8% (Hopf); integrator 2.8%, 0.6%, **19.2%** (the corpus prior's ω for Hopf reaches oscillations the step undamps).

**Re-evaluation** (no retraining; `evaluate_final.py --prefix`; every val and test row): `final_patched/` with the patched features on all rows, `final_noartefact/` with step artefacts left out. Test:

| run | MSE total: final / patched / no artefacts | R² FC | coupled 1 − r | coupled KS |
|---|---|---|---|---|
| baseline | 1.944 / — / 1.803 | 0.325 / — / 0.340 | 0.230 / — / 0.220 | 0.394 / — / 0.377 |
| FC, heads | 1.728 / 1.721 / 1.569 | 0.527 / 0.533 / 0.568 | 0.112 / 0.110 / 0.101 | 0.403 / 0.403 / 0.387 |
| FC, tokens | 1.536 / 1.502 / 1.327 | 0.453 / 0.467 / 0.505 | 0.189 / 0.188 / 0.176 | 0.120 / 0.119 / 0.112 |
| FC, both | 1.487 / 1.455 / 1.279 | 0.478 / 0.490 / 0.530 | 0.111 / 0.109 / 0.100 | 0.118 / 0.117 / 0.111 |
| FC + FCD, heads | 1.750 / 1.740 / 1.596 | 0.538 / 0.546 / 0.576 | 0.112 / 0.110 / 0.101 | 0.113 / 0.112 / 0.107 |
| FC + FCD, tokens | 1.489 / 1.455 / 1.265 | 0.465 / 0.478 / 0.525 | 0.173 / 0.171 / 0.160 | 0.103 / 0.102 / 0.097 |
| FC + FCD, both | 1.535 / 1.498 / 1.313 | 0.460 / 0.474 / 0.517 | 0.111 / 0.109 / 0.100 | 0.105 / 0.104 / 0.099 |

The patched features help a little (total −0.01 to −0.03); leaving out the 3.4% step artefacts lowers the MSE total by 8–12% for every run: they are among the hardest rows, as targets the integrator rather than the model produced. The runs were trained with them; whether training without them helps is a retraining question.

Leaving out step artefacts, 20,000 test rows (`reference_variants_noartefact.npz`): 2.3% of the remaining rows, 4.3% of their coupled rows (183), have no analytic answer. Coupled rows with an answer / without one, FC + FCD in the heads: recall 0.94 / 0.54, 1 − r 0.097 / 0.703, KS 0.099 / 0.612 (baseline: 0.73 / 0.47, 0.211 / 0.727, 0.375 / 0.705). Random draws of the cards without step artefacts, FC + FCD in the heads: coupled recall MFM 0.84, FIC 0.91, Hopf 1.00; KS 0.07, 0.07, 0.14; Hopf's uncoupled draws called coupled 0.19.

### 7.18 The analytic-only baseline (2026-11-30)

**What it is** (project lead, 2026-11-30: "treat pure analytic solutions only as another baseline"). The linearised network (§7.14) predicts every stage-1 target, and the prediction is scored exactly as a trained run's (`train/analytic_baseline.py`, `scripts/analytic_baseline_report.py`; same z-scoring, same `evaluate.summarise_rows`):

| target | analytic prediction |
|---|---|
| FC | the analytic FC (population correlation of the stationary linear process) |
| FCD | the mean FCD CDF of 4 surrogate Gaussian series (`analytic_fcd`, §7.15) |
| regional | mean = observed signal at the fixed point (BOLD steady state under Balloon-Windkessel); SD = $\sqrt{\mathrm{diag}(C S C^\top)}$; skewness and excess kurtosis 0 (Gaussian); node strength of the analytic FC; lag-1 correlation $\mathrm{diag}(C M^n S C^\top)/\mathrm{var}$ over one frame ($n$ steps) (`linear.regional_statistics`) |
| FC moments | mean, SD and skewness of the FC of each of the same 4 surrogate series, transformed and averaged |

FC moments come from the surrogates, not the analytic FC, because they are finite-sample statistics: an uncoupled network's FC spread is sampling noise, which the population FC does not have (in 5.5% of stable rows it is exactly 0, so its SD is 0). This is a design choice; the analytic FC would give the population moments.

Two new passes over the stable rows of val and test: `analytic_features.py --regional` (100 jobs) and `--moments` (100 jobs, 4 surrogates, the seeds of `analytic_fcd`), packed by `pack_analytic.py --regional / --moments` into `analytic_regional.npy` and `analytic_fc_moments.npy` (float64; `pack_stable` refuses a chunk in another dtype: 93 regional chunks first written in float32 had tiny fixed-point means and two SDs underflowed to 0, and were recomputed). About 120 CPU-h in all. Train has neither array.

**Coverage.** The baseline answers a row only where the fixed point is stable and every statistic is finite and valid; all methods are scored on exactly those rows.

| split | rows | with an answer | unstable | none | no variance | step artefact |
|---|---|---|---|---|---|---|
| val | 619,477 | 583,446 (94.2%) | 1.2% | 0.8% | 0.09% | 3.6% |
| test | 616,459 | 581,548 (94.3%) | 1.4% | 0.8% | 0.07% | 3.4% |

Besides the statuses, 74 / 108 stable rows (val / test) have no answer: 36 / 88 lose it on recomputation (status `integrator`, `none` or `no variance` under the current `sim/linear.py`; the stored status predates the contraction check of the hemodynamic map; 4 test rows with a variance at round-off level are `no variance` in one pass and not in the other, run on other nodes), 38 / 17 have no finite surrogate statistics (float32 overflow of a huge variance, or an undefined FCD window), and **3 test rows have an invalid answer**: a lag-1 autocorrelation outside [−1, 1] (`analytic_baseline.invalid_rows`). In the worst (row 339407, lag-1 −7,328) the covariance equation's relative residual is 3e2 (a correct solve: 1e-15; condition number 8e19, map radius 0.9993): `solve_discrete_lyapunov` failed without raising, and `sim/linear.py` does not check the residual. That row alone made the test regional MSE 2.62 instead of 0.34. Whether to add a residual check to `sim/linear.py` (it would change stored statuses) is open.

**Test, rows with an answer** (581,548 rows, 118,793 coupled; cost terms are medians over coupled rows; full table with val and every run: `outputs/report_anchored/analytic_baseline_table.md`):

| method | regional | FC | FCD | FC moments | MSE total | R² FC | 1 − r | d | KS |
|---|---|---|---|---|---|---|---|---|---|
| **analytic only** | **0.340** | 0.397 | 0.002 | 0.198 | 0.937 | 0.388 | **0.092** | **0.007** | **0.092** |
| no analytic input | 0.466 | 0.470 | 0.011 | 0.416 | 1.363 | 0.275 | 0.211 | 0.045 | 0.365 |
| FC + FCD, heads | 0.481 | 0.296 | 0.002 | 0.465 | 1.243 | 0.544 | 0.094 | 0.007 | 0.102 |
| FC + FCD, tokens | 0.423 | 0.274 | 0.001 | **0.133** | **0.832** | 0.577 | 0.151 | 0.007 | 0.093 |
| FC + FCD, both | 0.449 | **0.266** | 0.002 | 0.139 | 0.856 | **0.590** | 0.093 | 0.007 | 0.094 |

- **Cost terms: the baseline is as good as the best run** (0.092 / 0.007 / 0.092 against 0.093 / 0.007 / 0.094). Where the linearisation applies, the trained networks add nothing to the three cost terms.
- **Regional statistics: the baseline is better than every run** (0.34 against 0.42–0.48), although it sets skewness and kurtosis to 0. By column (test, z²): skewness 0.91 and kurtosis 0.86 are 87% of its regional error; mean 0.016, SD 0.023, lag-1 0.013 (nearly exact), node strength 0.23.
- **FC MSE: the runs with analytic inputs are better** (0.27–0.30 against 0.40), and the difference is in the slowest models: rows whose map decays slower than 0.02/s (time constant > 50 s against an 864-s series; 3.4% of rows) carry 72% of the baseline's FC error (8.4 z² against 4.9 for FC + FCD both). Above 0.1/s the baseline equals the best run (0.099 vs 0.095 at 0.1–1/s, 0.045 vs 0.042 above). The finite simulation, started near but not at the fixed point, has a sample FC the population FC does not describe; the networks learn it. The cost terms are medians and do not see these rows.
- **FC moments**: the token runs are better (0.13–0.15 against 0.20; coupled rows 0.44 against 0.77); the heads-only runs worse (0.47).

**Rows without an answer** (test 34,911, 11,297 coupled) have no baseline prediction (the working policy simulates them, §7.17). Every run is poor there: MSE total 10.0–12.2 against 0.83–1.36 on the answered rows, coupled 1 − r 0.68–0.72.

**Reference models at their fitted sets** (median 1 − r / d / KS against simulation repeat 0):

| method | MFM | FIC | Hopf |
|---|---|---|---|
| a second simulation (noise floor) | 0.07 / 0.01 / 0.10 | 0.06 / 0.03 / 0.14 | 0.05 / 0.03 / 0.16 |
| **analytic only** | 0.03 / 0.01 / 0.09 | 0.04 / 0.06 / 0.15 | 0.02 / 0.02 / 0.13 |
| FC + FCD, heads | 0.03 / 0.01 / 0.13 | 0.04 / 0.05 / 0.19 | 0.02 / 0.02 / 0.14 |
| FC + FCD, both | 0.04 / 0.01 / 0.13 | 0.04 / 0.06 / 0.15 | 0.02 / 0.02 / 0.13 |

The baseline is at the noise floor on all three models (1 − r below it: the analytic FC has no sampling noise); FIC's d spreads wider (interquartile 0.02–0.28 against 0.01–0.07 for a second simulation): the ridge of §7.13.

**Regime call** (predicted mean FC > 0.05; recall of coupled / uncoupled rows with an answer): synthetic test 0.92 / 0.99 (runs with analytic inputs 0.93 / 0.99; no analytic input 0.74 / 0.95); every fitted and scrambled MFM, FIC and Hopf set right; random draws MFM 0.86 / 1.00 (runs 0.86–0.93), FIC **0.93** / 0.99 (runs 0.83–0.85), Hopf 0.99 / 0.82 (runs 1.00 / 0.79–0.81).

**What it means.** Of what stage 1 is asked to predict, the trained networks add to the linearisation only where it does not apply: in slow models (finite-sample FC), in non-Gaussian regional shape (skewness, kurtosis, which no run predicts well either), and in rows without an answer, where they are poor. Files: `outputs/report_sinh/analytic_only/` (per-row metrics, `coverage.json`, `report_data.npz`, `comparison.npz`, `reference_variants.npz`, `figures/`); the runs' per-row metrics `outputs/report_sinh/<run>/row_metrics_{val,test}.npz` (`scripts/row_metrics_dump.py`).

### 7.19 The analytic cost inside the original fitting protocol (2026-12-04)

**Question** (project lead, 2026-12-04): can the linearised network (§7.14) replace DELSSOME as the fast cost inside CMA-ES? The paper (Zeng et al. 2026 §2.3, Figs 3 and 5, SI S2) compares two arms on the HCP-YA FIC-inversion groups: Euler CMA-ES (every child simulated) and DELSSOME CMA-ES (every child scored by the DELSSOME predictor); both validate and test by simulation. We add a third arm with the analytic cost, and compare 1 against 4 surrogate series for the FCD.

**The protocol, as the original code runs it** (`sim/protocol.py`; `tzeng:DELSSOME_plus/scripts/CBIG_{pFIC,pMFM,Hopf}_optimizer.py`):

| | |
|---|---|
| groups | train / validation / test of the FIC-inversion split, each with its OWN SC, FC and FCD CDF (`input/HCPYA/DK68/*_{train,validation,test}`; the SI says the training SC throughout, the code does not, docs/data.md §7); myelin and FC gradient from the 680 training subjects |
| search space | 10 coefficients: p1 = c0 + c1 myelin + c2 gradient, p2 likewise, G, sigma likewise; a child is valid if all 3N+1 parameters are inside the model's ranges (FIC: w_EI must not rise with myelin or fall with the gradient); invalid children are redrawn |
| CMA-ES | the original's own (not pycma): 100 generations x 100 children, 10 parents weighted 1/cost, sigma_0 0.2, its own update constants; restart only if the first generation fails |
| validation | the best child of each generation (100) simulated on the validation group (Euler at 6 ms, Hopf 1 ms; 3 simulations, FC averaged, FCD histograms summed) |
| test | the validation winner simulated on the test group (Euler at 0.5 ms, Hopf 1 ms; 3 simulations) |
| arms of the paper | Euler = `trial1`, DELSSOME = pFIC `trial3`, pMFM `trial4`, Hopf `trial2`; 50 seeds each |

**Port gate.** `scripts/export_original_cmaes.py` exports every recorded run of both arms (start draw from the torch seed, every child recovered from its parameters by least squares, costs, final state). Fed those children and costs, our `update` reproduces the saved final state of all 300 runs to 1e-8 relative (`tests/test_protocol.py`, cluster). Sampling uses numpy, so a run does not repeat the original's random numbers (the paper's arms used independent seeds too).

**The analytic arm.** A child's training cost: the linearised network at the test step (0.5 ms; Hopf 1 ms), from the original's initial state; 1 − r and d from the analytic FC; KS from the summed 10,000-bin FCD histograms of n surrogate series (n = 1 or 4). A child without an analytic answer (any status but stable, or a surrogate FCD with a window without variance) is simulated as the Euler arm would (working policy, §7.17). FIC children whose w_IE solve fails are invalid, as in the original. Validation: both the Euler validation of the paper and an analytic validation (the analytic cost of the 100 per-generation winners on the validation group) were run; each pick is tested by simulation. 50 seeds per arm, seeds `[20261204, model, seed]` (`configs/fit_protocol.yaml`; `scripts/fit_protocol.py`, `submit_fit_protocol.py`, `fit_protocol_report.py`). The original Euler and DELSSOME picks were re-simulated twice by our simulator (`fit_protocol.py retest`), so that every arm is compared under one evaluator.

**Accuracy on recorded children** (the paper's Fig. 2; 1,000 children of the 50 recorded Euler runs per model, train group; r with the recorded cost = 3 Euler simulations at the train step; `fit_protocol.py accuracy`):

| model | analytic: 1 − r | d | KS (1 / 4 surr.) | total (1 / 4) | our Euler (ceiling): total |
|---|---|---|---|---|---|
| FIC | 0.636 | 0.514 | 0.787 / 0.793 | 0.698 / 0.699 | 0.977 |
| MFM | 0.888 | 0.956 | 0.984 / 0.990 | 0.972 / 0.975 | 0.993 |
| Hopf | 0.879 | 0.991 | 0.974 / 0.988 | 0.981 / 0.987 | 0.993 |

The paper's DELSSOME on FIC: 0.97 / 0.86 / 0.92. FIC's low r is the train STEP, not the linearisation: against a 0.5-ms Euler cost (the test step; 200 of the children, `outputs/fit_protocol/fine_check/`) the analytic total has r 0.91 (1 − r 0.925, d 0.645, KS 0.966), the recorded 6-ms cost only 0.75. At 6 ms 11% of FIC's children are step artefacts (the map is unstable). MFM: the 6-ms step is harmless (r 0.99 with 0.5 ms); the analytic misses 1 − r at G >= 5 (median error of the total 0.13 vs 0.02 for the recorded cost; r 0.94 vs 0.99 below G 5); the fitted G spans 1.4-9.6.

**Results** (test cost of the pick, our simulator, mean (SD) over 50 seeds; p = two-sample t-test vs the Euler arm under our evaluator; full tables `outputs/fit_protocol/report/report.md`, figure `test_cost.png`):

| arm | FIC | MFM | Hopf |
|---|---|---|---|
| Euler CMA-ES, recorded (paper) | 0.800 (0.258) | 0.904 (0.476) | 0.504 (0.125) |
| DELSSOME CMA-ES, recorded (paper) | 0.843 (0.231) | 0.779 (0.306) | 0.527 (0.076) |
| Euler CMA-ES, ours | 0.810 (0.276) | 0.907 (0.472) | 0.492 (0.121) |
| DELSSOME CMA-ES, ours | 0.853 (0.227), p 0.39 | 0.769 (0.302), p 0.085 | 0.540 (0.069), p 0.017 |
| **analytic, 4 surrogates, Euler validation** | **0.768 (0.180)**, p 0.37 | **0.766 (0.350)**, p 0.094 | **0.494 (0.118)**, p 0.91 |
| analytic, 1 surrogate, Euler validation | 0.772 (0.140), p 0.38 | 0.811 (0.398), p 0.28 | 0.525 (0.132), p 0.19 |
| analytic, 4 surrogates, analytic validation | 0.840 (0.356) | 0.792 (0.385) | 0.492 (0.114) |
| analytic, 1 surrogate, analytic validation | 0.876 (0.358) | 0.777 (0.352) | 0.524 (0.144) |

The four procedures' test costs, total and each term, are box plots in `outputs/fit_protocol/report/test_cost_terms.{png,svg}` (user request 2026-12-07; one dot per run; analytic arms with 4 surrogates; Euler and DELSSOME re-simulated by our simulator). Mean terms 1 − r / d / KS:

| procedure | FIC | MFM | Hopf |
|---|---|---|---|
| analytic, Euler validation | 0.289 / 0.202 / 0.277 | 0.328 / 0.072 / 0.366 | 0.307 / 0.031 / 0.156 |
| analytic, analytic validation | 0.306 / 0.192 / 0.343 | 0.332 / 0.082 / 0.378 | 0.302 / 0.028 / 0.161 |
| DELSSOME | 0.314 / 0.236 / 0.303 | 0.323 / 0.087 / 0.360 | 0.309 / 0.038 / 0.193 |
| Euler | 0.302 / 0.224 / 0.284 | 0.392 / 0.094 / 0.421 | 0.318 / 0.026 / 0.148 |

FIC's analytic-validation losses are in KS (the multistable picks below). DELSSOME's Hopf deficit is in d and KS. Euler's MFM deficit is in 1 − r and KS.

Our re-simulation of the original picks reproduces their recorded test costs (means within 0.013). Noise of one test evaluation (median |difference| of two): 0.05 / 0.03 / 0.04. Children without an analytic answer (simulated instead): FIC 0.04%, MFM 0, Hopf 1.4-1.7% (status `integrator`). No run failed.

- **The analytic arm with the paper's Euler validation is as good as Euler CMA-ES on all three models** (no difference significant; means equal or lower), and as good as or better than DELSSOME (on Hopf DELSSOME is worse than Euler, p 0.017; the analytic arm is not).
- **Analytic validation (no simulation before the test) is not safe for FIC**: 11 of 50 picks (4 surrogates) test above 1.1, against 2 with Euler validation. Cause: **multistability**. In the 6 worst picks the 0.5-ms simulation sits in another state than the fixed point the linearisation found (mean BOLD 60-130 analytic SDs away, mean FC ~0.1 against the analytic 0.5; in one pick the three simulations go to three different states) (`outputs/fit_protocol/diagnosis_fic/`). The analytic cost cannot see a second attractor, and CMA-ES on it drifts into such regions late in a run (analytic-validation picks come from epochs 64-99; Euler-validation picks median epoch 60). MFM: 1 of its 4 worst analytic-validation picks is multistable; the others match the analytic prediction and fail on the test group's own SC (near a bifurcation at G 7-8.5: the validation and test groups' SC differ). Hopf: none.
- **FIC's 6-ms Euler validation fails for most analytic-run candidates** (median validation cost ~1.9 from epoch 10 on, KS 0.886): the analytic search is not held to the 6-ms step, and 54% of its analytic-validation picks have an unstable 6-ms map (Euler-validation picks 8%; the Euler arm's own children 11%). Euler validation still works because it picks among the candidates that simulate at 6 ms. Validation at the test step (0.5 ms) would remove the step from the question but costs ~4,500 s per run (as much as the training phase).

**1 or 4 surrogate series for the FCD**: paired over 50 seeds (same start draw and CMA-ES random numbers; test total, 1 minus 4, Euler validation): FIC +0.004 ± 0.024 (p 0.88), MFM +0.045 ± 0.062 (p 0.47), Hopf +0.031 ± 0.015 (p 0.047). The test KS term is worse with 1 in all three models (0.299 vs 0.277, 0.387 vs 0.366, 0.178 vs 0.156). Accuracy: KS r with the recorded cost 0.787 / 0.984 / 0.974 (1) vs 0.793 / 0.990 / 0.988 (4); median KS error vs 0.5-ms Euler 1.5-2x larger with 1. The best training cost is lower with 1 for FIC and MFM (-0.025, -0.014; the minimum over a noisier estimate). 4 surrogates cost 2.3-2.9x the training time. One surrogate suffices for FIC, is not significantly worse for MFM, and is worse for Hopf.

**Run time** (seconds per CMA-ES run on one CPU, median; training phase + Euler validation + test):

| arm | FIC | MFM | Hopf |
|---|---|---|---|
| original Euler (torch; its logs, median of 50 seeds) | 89,609 + 856 + 841 | 63,324 + 546 + 588 | 390,170 + 3,772 + 238 |
| original DELSSOME (torch; its logs, median of 50 seeds) | 55 + 1,124 + 1,167 | 42 + 791 + 808 | 53 + 3,871 + 245 |
| our Euler (JAX; estimated from 1,000 children) | ~13,500 + 149 + 45 | ~10,000 + 108 + 35 | ~45,400 + 460 + 17 |
| analytic, 1 surrogate | 3,010 + 149 + 45 | 2,168 + 108 + 35 | 1,999 + 450 + 17 |
| analytic, 4 surrogates | 7,721 + 138 + 41 | 6,331 + 109 + 35 | 4,636 + 469 + 18 |

The original rows are medians over the 50 seeds of each recorded arm, read from the runs' own logs (2026-12-07; `outputs/analytic_speed/original_timing.py` -> `original_timing.md`; Euler = logs `pFIC/trial1`, `pMFM/trial1`, `Hopf/trial1`; DELSSOME = `pFIC/trial3` (written to params trial6, copied to trial3), `pMFM/trial4`, `Hopf/trial2`; 1 CPU, torch on CPU: the original pins every tensor to the CPU). The first version of this table took the Euler times from one log (seed 10: MFM training 52,242 s against the median 63,324) and DELSSOME's training from the paper's speed-up. Measured, DELSSOME's training phase is 1,630 / 1,510 / 7,360x faster than Euler's (paper 2,000 / 1,500 / 8,000x), but its run is 97-99% the original torch Euler validation and test: 2,346 / 1,641 / 4,169 s per run, 39 / 39 / 94x faster than an Euler run. Against the original torch Euler the analytic arm (1 surrogate) is ~29x (FIC) and ~28x (MFM) faster per run, against DELSSOME's 39x; against our own JAX Euler only 4.3x (FIC, MFM) and 19x (Hopf) with 1 surrogate, 1.6-1.7x and 9x with 4. The training phase stays ~40-55x slower than DELSSOME's network, but needs no upfront cost: DELSSOME's training data took 34 / 17 / 111 h on 91 cores (~3,100 / 1,550 / 10,100 CPU-h) plus GPU training per model (paper §4.4), which pays off only after a few thousand CMA-ES runs (training phases compared; FIC, MFM; ~18,000 for Hopf; rough: different hardware). The analytic code is unoptimised: per FIC child ~0.13 s for the linearisation (fixed point, Jacobian, a 408-state discrete Lyapunov solve) and ~0.12 s per surrogate (series and FCD); batching the 100 children of a generation was not tried.

**Run time by phase, the four procedures, current code** (user, 2026-12-07; `outputs/analytic_speed/procedure_timing.py` -> `procedure_timing.md`). Seconds per run on one CPU, median of 50 runs. Analytic rows come from the batched code (§7.20; runs `<model>_analytic4_sim`, commit 0b5e093, 4 surrogates). Original rows come from their own logs (torch). Validation: each generation's best child (100), checked either by Euler (6 ms FIC/MFM, 1 ms Hopf) or by the analytic cost. Test: one pick, 3 Euler simulations. A run's `test_s` covers both picks, so it is divided by the number of tests.

| procedure | FIC train / val / test = total | MFM | Hopf |
|---|---|---|---|
| analytic, Euler validation | 5,118 / 173 / 24 = 5,317 | 3,563 / 108 / 18 = 3,686 | 2,910 / 444 / 8 = 3,365 |
| analytic, analytic validation | 5,118 / 40 / 24 = 5,185 | 3,563 / 25 / 18 = 3,605 | 2,910 / 17 / 8 = 2,935 |
| analytic 1 surrogate, Euler validation | 1,404 / 155 / 23 = 1,582 | 1,664 / 124 / 20 = 1,806 | 1,150 / 442 / 8 = 1,630 |
| analytic 1 surrogate, analytic validation | 1,404 / 13 / 23 = 1,439 | 1,664 / 11 / 20 = 1,694 | 1,150 / 6 / 8 = 1,164 |
| DELSSOME (original) | 55 / 1,124 / 1,167 = 2,351 | 42 / 791 / 808 = 1,641 | 53 / 3,871 / 245 = 4,191 |
| Euler (original) | 89,609 / 856 / 841 = 91,107 | 63,324 / 546 / 588 = 64,397 | 390,170 / 3,772 / 238 = 394,218 |

- **Training phase.** The analytic cost is 17-134x faster than Euler but 55-93x slower than DELSSOME's network.
- **Validation and test.** Most of the difference here is implementation, not procedure. Our JAX Euler validates 100 candidates in 108-444 s, against 546-3,871 s for the original torch Euler on the same work. Our test takes 8-24 s against 238-1,167 s. Analytic validation takes 17-40 s.
- **Whole runs, as measured.** DELSSOME is 2.2x faster than the analytic procedures with 4 surrogates for FIC and MFM. The analytic procedures are 1.2-1.4x faster for Hopf, where DELSSOME's torch validation dominates.
- **One surrogate** (runs `<model>_analytic1_sim`; the user asked for these rows): training 1,404 / 1,664 / 1,150 s, 2.5-3.6x less than with 4; analytic validation also 3x cheaper (13 / 11 / 6 s). Whole runs 1,439-1,806 s: faster than the original DELSSOME run for FIC (1.5x) and Hopf (2.6-3.6x), about equal for MFM. Hopf's training IQR is wide (979-1,919 s) because simulating no-answer children takes 34% of the training phase in the median run (max 93%); with the redraw route it is 1,114 s [1,102-1,136]. Quality cost of 1 surrogate (above): none for FIC, n.s. for MFM, Hopf test +0.031 (p 0.047).
- **Same simulator (estimate).** If validation and test used our JAX simulator, a DELSSOME run would take 168-505 s, 7-21x less than an analytic run. Its training data (~3,100 / 1,550 / 10,100 CPU-h) would pay off only after ~2,200 / 1,600 / 12,700 runs against 4 surrogates, or ~8,400 / 3,400 / 33,200 against 1 (GPU training of the network not counted). The HCP protocol uses 50 runs per model; PNC used 285.
- **GPU.** On one H100, 4 surrogates take 0.9-1.5 s per generation after ~2 min compilation (10-generation check runs).
- **No-answer route.** The training-phase median barely moves between routes. Under the simulate route, simulating Hopf's no-answer children is 21% of the training phase (max 84%); the redraw route replaces those simulations with analytic redraws.
- **PNC.** Per group (5 runs x 50 generations): 2,133 s training, then 140 s Euler validation + 10 s E/I simulation, or 21 s analytic validation + 0.7 s fixed-point E/I. The original PNC logs are owner-only, so there is no original PNC time.

**What it means.** The analytic cost can replace both Euler integration and DELSSOME inside CMA-ES's training phase without loss of fit, for any model the compiler handles, with no training data or network. It must keep a simulation-based validation: the linearisation cannot see multistability, and the optimiser finds those regions. Open (the project lead's to decide): 1 or 4 surrogates; the validation step for FIC (6 ms as the paper, 0.5 ms, or an analytic shortlist simulated at 0.5 ms); a cheap multistability check (e.g. a second fixed-point search from another start) in the analytic cost; optimising the analytic code.

Files: `src/delssome_fm/sim/protocol.py`, `configs/fit_protocol.yaml`, `scripts/{export_original_cmaes,fit_protocol,submit_fit_protocol,fit_protocol_report}.py`, `tests/test_protocol.py`; outputs `outputs/fit_protocol/` (`original/` exports, `<model>_analytic{1,4}/seed*.npz` runs, `retest/`, `accuracy/`, `fine_check/`, `diagnosis_fic/`, `report/`). ~390 CPU-h on the cluster (315 jobs).

### 7.20 A batched analytic cost for CMA-ES (2026-12-05)

The project lead's decisions after §7.19: no multistability check for now; validation and test stay Euler; make the analytic cost fast inside CMA-ES, on a GPU where that helps, with the code still running on CPU alone.

**What changed.** `sim/linear_batch.py` (`BatchLinear`) computes the linearised network for all children of a generation at once (jit + vmap, float64, any JAX device). `protocol.AnalyticCost.costs` calls it once per generation; `analytic_costs` (and with it the training phase and the analytic validation) uses it. The steps:

- *Fixed point*: linear.py's search (linearly implicit Euler steps of growing size, then Newton, the same residual test), run over the whole chunk. Jacobians follow `linear.jacobian`: autodiff, with a non-finite entry (a saturated Wong-Wang or logistic: inf × 0) replaced by its central finite difference. The finite differences are computed only when some draw of the chunk needs them.
- *Covariance* of the Euler map M = I + dt A with Q = dt B Bᵀ by doubling: S ← S + P S Pᵀ, P ← P² from P = M, until ‖P‖_F ≤ 1e-8. It uses matrix products only, so it runs on a GPU, where scipy's Schur-based Lyapunov solver does not. Convergence proves the map contracts (linear.py's eigenvalue test).
- *Block structure*: with Balloon–Windkessel the map is block lower triangular (model states; each region's 4 hemodynamic states depend on its own observable only). The products use the blocks (P11, P21, per-region 4×4 P22): about 5× fewer operations for FIC's 408 states.
- *Surrogate series*: as `linear.surrogate`, with one frame's map M^n assembled from the doubling's powers. The start and kick covariances are factored by eigh with linear._factor's floor, and eigenvector signs are fixed so that devices agree.
- *FCD*: window statistics from float64 prefix sums; the window × window correlation matrix in 7 × 7 blocks (upper 28 only) in float32 at full precision (no TF32); the histogram counted directly from bin indices.
- *Deferral*: every draw that linear.py would treat specially is handed back to `LinearModel.linearise` one by one, so linear.py remains the one definition of each status (`stable`, `unstable`, `integrator`, `none`). These are draws whose search fails (linear.py then runs the noise-free map for 300 s and polishes with Newton), whose BW resting flow is ≤ 0, that have no noise input, whose map does not contract (‖P‖ > 1e12 or no convergence in 50 doublings), or that have a region with zero variance.

- *Training fallback*: a child without an analytic answer is simulated (the working policy) by its own `EulerCost` with a batch of `n_dup` = 3. The validation evaluator's batch of 30 padded one child's 3 simulations to 30, which made such a child cost 10× too much (Hopf: 49 s instead of 7 s; same cost to the last digit, since simulation j of child i draws its own noise). This waste was also in the §7.19 runs.

Random numbers come from `jax.random`: one key per child, a `fold_in` chain of [seed, model, run, stage, generation] and the child's index, then the surrogate index. A batched surrogate is therefore a different draw of the same Gaussian process than linear.py's numpy one, so runs made before and after this change differ after the first generation.

**Correctness** (`tests/test_linear_batch.py`: 7 fast tests, 3 cluster tests):

| quantity | batch vs linear.py |
|---|---|
| FC | 1e-12 (FIC, 24 children) |
| covariance S | 5e-12 relative |
| one-frame map M^n | 3e-13 relative |
| statuses | identical (incl. unstable, `integrator`, BW high flow, saturated logistic) |
| surrogate lag-0 / lag-1 covariance | within 3% of S and M^n S (40,000 frames) |
| FCD counts vs `summary.fcd_cdf` on the same series | ≤ 1e-4 of the total |
| protocol (cluster test, FIC/MFM/Hopf) | statuses equal; 1 − r and d to 1e-8 |
| saturated logistic (autodiff Jacobian not finite) | answered by the batch; FC equal to linear.py's |

KS has the same distribution as linear.py's. The check used children where CMA-ES ends up: one child each from generations 60-99 of 20 recorded runs per model, 16 single-surrogate KS values per path (`outputs/analytic_speed/ks_equiv.py`):

| model | children | mean KS, per-child / batch | paired difference ± SE | χ² of per-child z (df) |
|---|---|---|---|---|
| FIC | 20 | 0.3477 / 0.3475 | −0.0002 ± 0.0058 | 23.1 (20) |
| MFM | 17 | 0.4290 / 0.4315 | +0.0025 ± 0.0037 | 11.8 (17) |
| Hopf | 19 | 0.2615 / 0.2655 | +0.0039 ± 0.0055 | 10.0 (19) |

An FIC run of 3 generations (1 surrogate) matched the previous code:
- Generation 0 had the same children and statuses.
- 1 − r and d agreed to 1.3e-13.
- KS: means 0.8714 vs 0.8699, correlation 0.992 over children.

Batch size does not change results beyond rounding.

**Speed on one CPU core** (`taskset`, single-threaded XLA; ms per child in one generation of 100, batched vs per-child):

| model | 1 surrogate | 4 surrogates |
|---|---|---|
| FIC | 113-141 vs 243 (1.7-2.2x) | 257-296 vs 775 (2.6-3.0x) |
| MFM | 76-78 vs 173 (2.2x) | 209-216 vs 524 (2.4-2.5x) |
| Hopf | 64-84 vs 321 (3.8-5.0x) | 180-196 vs 493 (2.5-2.7x) |

Per-generation analytic time in the 3-generation FIC run was 17 / 11 / 11 s, against 33.5 / 30.3 / 30.3 s before. The first generation includes compilation.

FIC per child (1 surrogate):

| stage | time (ms) |
|---|---|
| linearisation | 16 |
| doubling (18 products) | 20 |
| factors and series | 32 |
| FCD | 38 |

The FCD's window correlation matrix (~1,118² windows × 2,278 pairs, ~1.4 GFLOP per series) is close to the core's float32 limit. It is now the largest stage, and each extra surrogate adds it again. On CPU the batch is 4 children per call and 1 series per FCD step (`protocol.BATCH["cpu"]`). The chunks are small because a chunk's doubling runs as long as its slowest draw.

**Whole CMA-ES runs on the cluster** (commit e96fb0a; 3 models × 1 and 4 surrogates × seeds 0-4, one CPU each, against the same seeds of the §7.19 runs; medians; `outputs/fit_protocol/<model>_analytic<S>_batch2/`, table `outputs/analytic_speed/runs_batch2_e96fb0a.md`):

| model | S | training s (new / old) | Euler validation s | test s | run s (new / old) | speed-up |
|---|---|---|---|---|---|---|
| FIC | 1 | 1,072 / 2,951 | 132 / 149 | 40 / 45 | 1,254 / 3,173 | 2.5x |
| FIC | 4 | 3,014 / 7,193 | 139 / 138 | 41 / 43 | 3,219 / 7,441 | 2.3x |
| MFM | 1 | 1,385 / 2,155 | 104 / 107 | 33 / 37 | 1,530 / 2,316 | 1.5x |
| MFM | 4 | 3,068 / 6,466 | 98 / 110 | 33 / 36 | 3,221 / 6,667 | 2.1x |
| Hopf | 1 | 970 / 1,369 | 464 / 475 | 17 / 18 | 1,459 / 1,873 | 1.3x |
| Hopf | 4 | 1,840 / 3,563 | 439 / 505 | 16 / 19 | 2,311 / 4,121 | 1.8x |

- *Node speed.* Cluster nodes differ in speed by up to ~40%. 25 of these 30 runs ran on node4, the slowest, while the old runs were spread over node4-6. The same MFM generation takes the same time with the old and the new code on one local core, but 9-10 s per generation on node4 against 6.8-7.0 s on node5. The single-core table above is the clean comparison.
- *What is left.* Hopf's run is now dominated by the paper's Euler validation (300 simulations at 1 ms, ~450 s) and by simulating its `integrator` children (0-180 per run, ~7.7 s each since the fallback fix, 25 s before). MFM's remaining deferrals are draws whose fixed-point search fails; linear.py then runs the noise-free map for 300 s (~0.35 s per draw).
- *Agreement of whole runs.* Generation 0 was identical in all 30 runs: same children and statuses, 1 − r and d to 8e-13, the same mean KS. Runs whose children were never deferred reproduce exactly, test costs included (all FIC seeds; Hopf seeds 2 and 4; MFM seed 0). A run with a deferred child changes from there on: that child's surrogates come from numpy, the others' from `jax.random`.
- *Test costs.* The new runs' mean test cost is higher in all 6 arms, but mostly through single seeds, e.g. MFM seed 4 at 2.26 after a normal validation cost of 0.69 (the near-bifurcation failure on the test group's SC, §7.19). Training and validation minima are alike: mean best training cost new / old FIC 0.56 / 0.57, MFM 0.43 / 0.42, Hopf 0.42 / 0.41. The KS check above shows the cost is the same random function. Five seeds cannot resolve differences of ~0.05 between runs (run SD 0.14-0.47).

**GPU.** The same code runs on a GPU with batches of 100 children and 32 series per FCD step (`BATCH["gpu"]`; set `JAX_PLATFORMS=cuda,cpu`, or `submit_fit_protocol.py --gpu`). The Euler validation then simulates its epochs × n_dup = 300 runs in one batch, and the test also runs on the GPU. Children the batch defers go through linear.py on the host CPU (`AnalyticCost.host`): that path takes one draw at a time, and its 600,000-step fallback would take seconds as a GPU loop. `fit_protocol.py` sets `jax_default_matmul_precision` to float32, so that the simulator's float32 coupling does not drop to TF32. GPU results (job 3784376, H100 NVL, 2026-12-06; `outputs/jobs/analytic_gpu_bench_*.out`):

| model | ms per child, 1 / 4 surrogates (H100) | one CPU core | generation of 100 (H100) |
|---|---|---|---|
| FIC | 36 / 41 (first call 2 min: compilation) | 113-141 / 257-296 | 1.0-1.1 s |
| MFM | 10 / 11 | 76-78 / 209-216 | 0.8-0.9 s |
| Hopf | 34 / 35 | 64-84 / 180-196 | 0.8-0.9 s |

Per stage (FIC, chunk 100, 4 surrogates), ms per child: linearisation 1.1, doubling 0.35, factors and series 1.7, FCD 1.0. The rest of a generation is the per-child path of deferred children on the host CPU and Python overhead. A 10-generation run with Euler validation and test took 204-220 s on the GPU, of which ~115 s was compilation, so a 100-generation run should take ~5 min (25-55 min on one CPU core).

Agreement: the same 10-generation runs (seed 2, 4 surrogates) repeated on CPU give identical generation 0 children and statuses. 1 − r and d agree to 1e-13 and KS to ≤ 1.1e-3 (float32 rounding moves FCD values across bin edges). Euler validation costs agree to 5e-6. Validation picks and their Euler test costs are the same (FIC 0.908, MFM 1.494, Hopf 1.901). From generation 1 on the children are no longer bit-identical: rounding-level cost differences change the CMA-ES update, as different random numbers would.

Files: `src/delssome_fm/sim/linear_batch.py`, `src/delssome_fm/sim/protocol.py` (`AnalyticCost.costs`, `BATCH`), `scripts/{fit_protocol,submit_fit_protocol}.py`, `tests/test_linear_batch.py`; benchmark scripts in `outputs/analytic_speed/`.

### 7.21 PNC: the analytic CMA-ES replicates the original pFIC E/I findings (2026-12-07)

The project lead asked whether the analytic CMA-ES (redraw route, 4 surrogates) reproduces the original pFIC findings on PNC: E/I falls with age, and is higher in the low overall-accuracy groups than in the high ones.

**Protocol** (commit 0100d1c; `configs/fit_protocol_pnc.yaml`, `configs/sim_pnc.yaml`, `scripts/fit_protocol_pnc.py`, `scripts/submit_fit_protocol_pnc.py`). It follows the original's `CBIG_CMAES_main_pFIC.py --mode train_val_EI` with its PNC `.ini`:
- Groups: 29 age groups and 14 high/low overall-accuracy pairs, `input/PNC/...`, each with its own training and validation FC/FCD and SCs.
- Scans: TR 3 s, 124 frames, FCD window 20.
- Search: per group, 5 CMA-ES runs of 50 generations with 100 children. The w_EI range comes from the training FC (`protocol.fc_range`, the original's `get_wei_range`). Children whose w_EI SD is below 0.3 are rejected.
- Validation: each generation's best child is validated by Euler at 6 ms (the original's `dt_validation`). The group's best validated child goes to the E/I step.
- E/I: 3 simulations at 0.5 ms on `SC_EI`, with S_E and S_I averaged over every step after the 5,000-step warm-up (`protocol.EIRatio`, as `CBIG_pFIC_get_EI.get_EI_ratio`).
- Our E/I at the linearised network's fixed point is also saved (`protocol.analytic_ei`).
- Statistics: the original's `analysis_PNC.py` (`scripts/pnc_ei_report.py`). Run on the original's own saved E/I files, it reproduces their recorded numbers exactly.

57 single-CPU jobs ran from worktree `outputs/fit_protocol_pnc/code_0100d1c`, given priority in the queue. Output: `outputs/fit_protocol_pnc/<cohort>/groupNN.npz`; report: `outputs/fit_protocol_pnc/report/report.md` and `pnc_ei.png`.

**Result: both findings replicate.**

| arm | age: r (p), regions (FDR) | cognition: p, regions, pairs low > high | Cohen's d (low − high) |
|---|---|---|---|
| ours, simulated E/I (the original's rule) | −0.532 (0.003), 68/68 | 0.0014, 68/68, 12 of 14 | 0.72–1.33 |
| ours, fixed-point E/I | −0.532 (0.003), 68/68 | 0.0017, 68/68, 11 of 14 | 0.72–1.32 |
| ours, pick by analytic validation, fixed-point E/I | −0.604 (0.0005), 68/68 | 0.0044, 66/68, 13 of 14 | 0.41–1.01 |
| original Euler (trial2) | −0.642 (0.0002), 68/68 | 0.0072, 66/68, 11 of 14 | 0.19–1.08 |
| original DELSSOME (trial3) | −0.628 (0.0003), 68/68 | 0.0074, 66/68, 11 of 14 | 0.54–1.08 |
| original DELSSOME, network validation (trial4) | −0.547 (0.002), 68/68 | 0.011, 67/68, 11 of 14 | 0.57–0.94 |

Agreement with the original Euler arm. Group-mean E/I over all 57 groups correlates r 0.934 (DELSSOME trials 0.91–0.94). The regional age-slope map correlates r 0.996 (DELSSOME 0.77–0.98). The regional Cohen's d map correlates r 0.73; it is 0.88 with the analytic-validation pick (DELSSOME −0.31 to 0.90).

**Run facts.**
- Time per group: training median 2,133 s (427 s per run), Euler validation 140 s, E/I 11 s.
- Redraws: median 5 children per group were redrawn for lack of an analytic answer.
- The E/I simulations never diverged.
- 17 of 285 runs failed. In each, the CMA-ES step size grew from 0.2 to 0.9–1.15 in the first 2–16 generations. Then only 0.002–0.005% of draws were valid, mostly because almost none fell inside the group's narrow w_EI range ([3.5, 5] in the oldest groups). So 2 M draws did not yield 100 valid children. This is the original's own rejection rule. Every group kept at least 2 runs.

**The 6-ms validation is uninformative in 10 groups:** age 21 and 23–27, high 12–14, low 13 (the oldest, highest-w_EI groups). Every validated candidate scores above 1.5 under 6-ms Euler (FCD KS ≈ 0.73, FC r ≈ 0), while the analytic cost of the same children on the validation data is 0.55–0.75.

The cause: under the 6-ms step, the simulation from the original's initial state falls into a high-activity state. In group 24, S_E is 0.65–0.70 and S_I 0.40–0.43 (frame means), against FIC's designed S_E = 0.161, and mean FC is 0.01. At 0.5 ms the same children stay at the designed state (mean FC 0.44, FC r 0.50).

For some of these children the linearised 6-ms map is still stable at the designed state (8 of 12 generation bests in group 24). **Corrected 2026-12-07 (below): the high-activity state is not a state of FIC.** It is a period-2 cycle of the 6-ms Euler map: S_I alternates every step (group 24 runs (2,49), (3,49), (4,40): 0.57–0.61 / 0.23–0.24), and the continuous model started there returns to S_E 0.161–0.168. FIC's fast inhibitory modes (−320 to −350 /s at the designed state) sit at forward Euler's 6-ms limit −2/dt = −333 /s. Where the 6-ms map is stable at the designed state, the cycle coexists with it and noise switches the run into it. The original's Euler arm trained at 6 ms and so never chose such parameters. Our analytic training never sees the 6-ms simulation.

The E/I is not affected: it is computed at 0.5 ms, where the network stays at the designed state. Our fitted w_EI matches the original's (group 24: mean 3.98 vs 4.00). In these 10 groups the validation pick is close to arbitrary among the generation bests.

Picking by analytic validation instead (`AnalyticPick` in the report script; the E/I read off the fixed point, no new simulation) gives the third row above. Its age effect is closer to the Euler arm's.

Which validation rule this route should use is the project lead's decision. The options are the original's 6-ms Euler, Euler at 0.5 ms (about 12x the steps), or analytic validation (§7.19: unsafe where FIC is multistable at the fine step).

**FIC's E/I is set by w_EI at the fixed point.** pFIC solves w_IE per region so that the network has a fixed point with an excitatory rate of 3 Hz (`sim/fic.py`, as the original):
- S_E* = 0.1613 in every region;
- S_I* in region i depends only on w_EI,i (a 1-D root);
- w_IE absorbs w_EE, G and the SC.

So the fixed-point E/I_i = 0.1613 / S_I*(w_EI,i) is a decreasing function of w_EI alone, with no simulation and no SC. It is valid when that designed point is stable. Stability does depend on the network (Jacobian eigenvalues). When the point is unstable the network settles in a nearby stable state (S_E 5–9% off), which `linear.py` finds by running the noise-free map from the start state.

Checked on the original's saved results (57 groups × 68 regions; the formula uses only the saved chosen parameters; scripts in `outputs/fit_protocol_pnc/diagnosis/`):
- Formula E/I within 1% of the simulated E/I: 84.0% of regions in the Euler arm (trial2), 92.5% in DELSSOME (trial3).
- With the stability correction (the settled state): 95.1% and 97.2% within 1%, 99.3% and 99.6% within 5%.
- The trial2 groups with mismatched regions: 22 of 24 have an unstable designed point (largest eigenvalue +0.004 to +1.3/s, real). The other 2 are stable but slow (decay 0.04–0.06/s), so a 7-min simulation has not settled. In 22 of the original Euler arm's 57 fits, the network does not sit at FIC's designed state.
- Replacing the simulated E/I with the formula in the original's analysis leaves the findings unchanged. Age r −0.642 becomes −0.642 (trial2), −0.628 becomes −0.629 (trial3). Cognition p 0.0072 becomes 0.0021 (trial2). Age-slope maps correlate 0.98–1.00.
- Our runs: simulated and fixed-point E/I agree with group-mean r 1.000.

So in pFIC the E/I map is essentially a monotone re-expression of the fitted w_EI map. The age and cognition effects on E/I are effects on w_EI.

Figures, drawn in MATLAB as the original's (`scripts/pnc_ei_figures.py` exports the report's statistics to `report_data.mat` and runs `scripts/matlab/pnc_ei_plots.m`; output in `outputs/fit_protocol_pnc/report/figures/`). Since 2026-12-07 (user) every figure compares four procedures, as the HCP cost box plots (§7.19): analytic CMA-ES with 6-ms Euler validation, analytic CMA-ES with analytic validation, the original DELSSOME CMA-ES (trial3, Euler validation as in the HCP comparison; trial4 = network validation is left out) and the original Euler CMA-ES (trial2, the reference of the agreement plots). Other arms: `--arms`.
- E/I vs age (pFIC figure 4B style) and paired high/low box plots (5C).
- DK68 maps of the regional age slope, Cohen's d and mean E/I (4C, 5D). They are adapted from lifespan_EI's `vis_DK68_param_with_mask`: inflated fsaverage6, Yeo-7 boundaries, `cool` colour map (flipped for d), black medial wall, silver grey for FDR q >= 0.05. Colour scales are shared by the arms, fixed by the user (2026-12-07) for the age slope (-0.08 to -0.03 per year) and Cohen's d (0.54 to 1.08); values outside are drawn in the end colour. That affects 8 regions of the analytic pick's age slopes (down to -0.096), 28 of the 6-ms pick's d (up to 1.33) and 2 of Euler's d. Mean E/I uses the arms' range.
- Each other procedure vs Euler, regional scatter (DELSSOME trial3: age-slope map r 0.979, Cohen's d r 0.901).
- Network box plots as pFIC figures 4D / 5E (user, 2026-12-07; `network_boxplot_{age_slope,cognition_d}.{png,svg}`): every region, DK68 padded to Desikan 72 and grouped by Yeo-7 network at fsaverage5 vertices (`CBIG_pFIC_ROI2network`, so a region weighs by its vertex count), one panel per procedure with its own y range. Outliers more than half the whisker span beyond the whiskers fall outside the y range and are not drawn (the boxes still include them; the log names them, the titles no longer do, user): the left and right cuneus's d in the analytic-validation (0.41, 0.45) and Euler (0.19, 0.20) panels. Fonts: ticks 24 pt bold, titles 23, y labels 30 (user). Network medians, age slope: all four rank Som, DA, Vis steepest, then VA, Lim, and Default, Control shallowest; the two analytic procedures and Euler in exactly the same order (DELSSOME swaps DA and Som). Cohen's d: Control and Default are highest in all four. Sensory networks are lowest in the analytic-validation, DELSSOME and Euler picks (Som, DA, Vis below VA, Lim). The 6-ms pick is flatter: Som, DA, VA ~0.92-0.99, Vis 1.05.
- Combined surface-map figures (`<map>_maps.png`, MATLAB and freeview) show the four procedures in a 2 x 2 grid in the box plots' order (user, 2026-12-07; `scripts/matlab/pnc_grid_images.m`, which replaces the vertical stack).

The same maps drawn by freeview, as the paper maps (`CBIG_pFIC_draw_surface_maps.m`): `bash scripts/matlab/render_freeview_maps.sh <report_data.mat> <out_dir> [map ...]`, 2.7 min for all nine (output in `outputs/fit_protocol_pnc/report/figures_freeview/`).
- `cognition_d_own` (user, 2026-12-07): Cohen's d with each analytic CMA-ES arm on its own colour scale, Q1-Q3 of its FDR-significant regions rounded outwards (6-ms validation 0.95-1.15, analytic validation 0.918-0.995; 16-17 regions saturate at each end, so the colour bar ends read ≤ / ≥). DELSSOME and Euler keep 0.54-1.08. On the shared scale the 6-ms pick saturates (28 regions above 1.08) and the analytic pick sits in a narrow band. Both renderers now draw one colour bar per arm (`pnc_ei_map_values` returns a scale per arm). The spatial patterns agree with Euler's better by rank than linearly: Spearman 0.846 / 0.913 (6-ms / analytic validation; DELSSOME 0.918) against Pearson 0.731 / 0.884 / 0.901. The 6-ms pick's lower Pearson r comes mostly from the cunei (see below).
- Surface and layout: fsLR-164k very inflated surface, Yeo-7 boundaries two vertices thick, medial wall and boundaries in the surface colour 5,25,5, the original's camera, lateral views above the colour bar and medial views below.
- Steps: MATLAB writes one annot pair per map and arm (`pnc_ei_freeview_maps.m` 'prepare', 76 s), freeview takes the 36 screenshots (53 s), and MATLAB assembles them ('assemble', 35 s). Map definitions are shared with the trisurf maps (`pnc_ei_map_specs.m`, `pnc_ei_map_values.m`).
- Parallel screenshots: each screenshot is its own freeview process, 12 at a time with 2 Mesa threads each, all on one Xvfb. They are pixel-identical to sequential renders (checked on the 6 mean-E/I lateral views). Rendering them one by one took about 3.5 min. Cluster jobs would add queue waits and a MATLAB start per job to a run of under 3 min, and would put X servers on compute nodes.
- Differences from the original:
  - Colours are linear in the value over the scale the arms share. The original colours each distinct value by its rank, so its two-ended colour bar does not describe the steps in between, and arms cannot share a scale.
  - Regions are projected to fsLR once, not per map.
  - White background: this freeview's default is black, and the paper maps were white (likely from the authors' freeview preferences). The script flood-fills pure black from the image corners. The medial wall is never pure black, so only the background changes.
  - Screenshots are magnified, with the same framing: lateral 3x, medial 4x. Each medial view is then scaled to the width of the same hemisphere's lateral view. At the original camera the medial views come out ~15% smaller, because freeview turns the camera about the scene origin rather than the hemisphere's centre.
- Display: freeview needs an X server. In the sandbox Xvfb cannot create its unix socket (`/tmp/.X11-unix` is owned by nobody), so it listens on TCP only. Access is limited by an xauth cookie in a private temporary directory, and Xvfb is stopped when the script exits.
- Environment fixes inside the script:
  - Mesa software OpenGL is forced, because glvnd picks NVIDIA's EGL, which crashes Xvfb on a node without a GPU.
  - `?h.white_orig` is linked as `?h.white`: freeview 7.4 exits with status 1 when the white surface is missing.

Our age slopes are slightly shallower than Euler's under the 6-ms pick (map r 0.996) and slightly steeper at the steep end under the analytic pick (0.991). For Cohen's d, the steepest-declining regions also agree (both cunei; postcentral). Euler's two weakest cognition regions are the cunei (d 0.19/0.20, not FDR-significant). The analytic pick reproduces this (0.41/0.45, not significant). The 6-ms pick does not (0.87/0.90): that is most of its lower d-map agreement (0.73 vs 0.88).

Files: `scripts/{fit_protocol_pnc,submit_fit_protocol_pnc,pnc_ei_report,pnc_ei_figures}.py`, `scripts/matlab/` (`pnc_ei_plots.m`, `render_freeview_maps.sh` and their helpers), `configs/{fit_protocol_pnc,sim_pnc}.yaml`, `src/delssome_fm/sim/protocol.py` (`fc_range`, `p2_min_std`, `EIRatio`, `analytic_ei`), `src/delssome_fm/sim/integrate.py` (`state_means`); diagnosis scripts in `outputs/fit_protocol_pnc/diagnosis/`.

**FIC multistability and the 6-ms artefact (2026-12-07, user: figures for the supervisor).** Write-up and four figures in `outputs/fit_protocol/report/fic_multistability/` (`fic_multistability.md`); data and plotting scripts `outputs/fit_protocol/diagnosis_fic/multistability_{lib,population,examples,pnc_check,figures}.py`. Two separate effects:

- *Real multistability.* FIC's w_IE makes the 3-Hz state a fixed point; it neither makes it stable nor unique. One region with the others held at 3 Hz can have 1 or 3 crossings, and the 3-Hz crossing can be the unstable one. In the network, the seed-46 analytic-validation pick (HCP test SC, 0.5 ms, start S_E 0.161) goes to a second stable state (14 regions above S_E 0.3, mean 0.26) in 2 of 3 noise realisations; both states are stable fixed points (0.5-ms map radius 0.9999 / 0.9989). Over each generation's best child on the validation SC (5,000 per arm): designed point unstable in continuous time 48.0% (Euler arm) / 49.8% (analytic runs); a second stable state found from high-activity starts 72.8% / 76.9% (a lower bound: two starts searched).
- *The 6-ms artefact.* Forward Euler is stable for a mode only if λ > −2/dt (−333 /s at 6 ms); FIC's fast inhibitory modes are at −320 to −350 /s. The 6-ms run then ends in a period-2 cycle (example B, run 27 generation 58: S_I 0.18 / 0.46, S_E 0.54 / 0.58, 67 regions high; the continuous model from there returns to 3 Hz), also where the 6-ms map is stable at the designed state and noise switches the run (example C, run 16 generation 93, radius 0.9985). 6-ms-unstable start state: Euler arm 8.7%, analytic runs 31.8% (generations 50-99: 7.6% vs 41.6%); 6-ms validation total > 1.5: 3.0% vs 63.7% (Euler arm: 14.4% in generations 0-9, 0.9% in 50-99, as its 6-ms training cost removes them; analytic: 58-65% at every stage). Examples B and C: 6-ms validation 1.99 / 1.74, analytic validation 0.59 / 0.62.

So 6-ms validation rejects analytic-run candidates mostly for the integrator, and analytic validation misses the real second states (§7.19). Options listed for the project lead (not decided): 0.5-ms Euler validation (~2,100 s per FIC run, estimate), or an analytic shortlist simulated at 0.5 ms (~250 s, estimate). Rejecting every candidate with a second stable state would remove ~3/4 of both arms.
