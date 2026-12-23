## Search space

EqGPT samples equations from a fixed vocabulary of terms, then fits their
coefficients against data. The single-case evolution path uses one field `u`,
time axis `t` and one to three spatial axes named `x`, `y` or `z`. In evolution mode the prefix `S ut +` fixes the
left-hand side, and right-hand-side terms combine atoms by multiplication,
division and addition. The vocabulary comes with KD; no candidate-term library
is supplied by the caller.

Sampling masks tokens containing `t`, tokens referring to absent axes,
derivatives beyond the active provider's order, tokens without an IR mapping,
`masked_tokens` and, under a sketch, tokens the sketch excludes. On a time axis and one spatial axis `x`, the evolution
finite-difference path admits these 21 atoms: `u`, `ux`, `uxx`, `uxxx`, `ux^2`,
`u^2`, `u^3`, `x`, `x^2`, `x^4`, `sin(u)`, `sinx`, `exp(x)`, `(uux)x`,
`(uux)xx`, `(u^3)xx`, `(u^4)xx`, `(1/u)xx`, `(u^-2*ux)x`,
`(u(u^2)xx)xx` and `(uxx+ux/x)^2`. Higher atomic x-derivatives exceed that
provider's cap; mixed space-time terms, explicit time dependence, `sqrt` and
`sinh` are not in this search space.

Sentence gates give zero reward to the term combinations `{u, sin(u)}`,
`{u, sinh(u)}`, `{sin(u), sinh(u)}`, `{u, u^2, u^3}` and `{x, sinx}`.
Another gate requires every declared axis to occur unless the sentence contains
`Laplace`. It tests substrings of the joined sentence, so `exp(-y)` also
counts as containing `x`; under a sketch, axes carried by pinned terms count
as present. The pinned `ut` covers time, so an evolution candidate must also
represent its spatial axes. These gates act before fitting.

For a steady problem on scattered `(x, y)` coordinates, configure `steady`,
`steady_activation` and `start_words=["S"]` together. This mode trains its own
surrogate before search. `sparsity_alpha` has no default in this mode; the
published cases use 1.0. `EqGPTConfig.steady_preset` also sets the scoring region
of the dataset it is named after and is for that dataset only.
Boundary deletion (`steady_boundary_delete_num`) counts cells on a grid that by
default consists of the distinct coordinate values in the data, so a grid row
or column without data points is missing from it. `steady_boundary_grid` gives
the grid explicitly, and the presets that enable boundary deletion set it; the
dataset name does not affect the grid.

## Method

The proposer is a decoder-only transformer with six layers, eight heads,
model dimension 768 and a context of 50, over 56 vocabulary tokens plus a pad
slot. It is pretrained on equations collected from mathematical handbooks.
Sampling alternates between a term token and `E`, `+`, `*` or `/`. With
probability `exploration_rate`, a token is drawn uniformly from the legal set;
otherwise the transformer evaluates the current prefix.

Each accepted sentence converts to KD IR terms, and the platform executes
one column per term. Least squares fits the relation and the reward combines
centered R² with a penalty on the column count. Each epoch merges candidates
into a reward-deduplicated elite pool of at most `top_k` entries. The size
of its first fill is retained for the rest of the run. It then fine-tunes on that
pool with Adam at `finetune_lr` for `finetune_steps` steps. One epoch is one KD
iteration, controlled by `generations`. On the bundled data with one spatial axis,
a default grid search takes 7 to 9 minutes with 4 CPU threads, 11 to 23 minutes
with one, and less than 2 GB of memory.

## Result interpretation

The reward is `R² * (1 - sparsity_alpha * log10(k))`, where `k` counts distinct
columns including the pinned left-hand-side column. R² measures the derivative
fit in evolution mode. The penalty lowers the attainable reward as columns
are added; it is not an NMSE alone. A zero reward can result from a sentence
gate, while a negative reward is a fitted relation worse than predicting the
mean. Candidates that fail execution or matrix construction can be discarded
before reaching the pool; no candidate is an invalid result.

`sparsity_alpha` decides how much a further term has to improve the fit. For a
small `sparsity_alpha` and an R² near 1, a second right-hand-side term raises the
reward only if it raises R² by about 0.18 times `sparsity_alpha`, and a third by
about 0.12 times. On a grid the parameter has a default. Lower it when a small term
of the law is missing from the equation, and raise it when the equation carries
extra terms with small coefficients.

`model.best_expr_` lists structural terms without fitted coefficients.
`model.result_.equation` carries the native fitted coefficients aligned with
those terms. Evolution-mode final coefficients and NMSE are evaluated on the
full coefficient domain against the un-negated time derivative; that domain
can differ from the sampled reward domain. IR uses names such as `u_x`,
`u_xx`, `n2(u)`, `diff_x(mul(u, u_x))` and `diff2_x(mul(u, u_x))`, rather
than the vocabulary's `ux`, `uxx`, `u^2`, `(uux)x` and `(uux)xx`.

The per-epoch record includes pool reward statistics and fine-tuning loss.
A low reward warrants checking whether the required atoms and combinations
are expressible before increasing the sample budget. On clean grid data, with
the default `sparsity_alpha`, a search that has found the law ends with a
reward above 0.99; a lower one, such as 0.85, means that the law has not been
found, and more `generations` can help. Because the prior was trained on named
textbook equations, a familiar law can be proposed from that prior as well as
selected by its fit to data.

## Python setup

### Pretrained model

The checkpoint is downloaded from the KD Hub mirror on first use and cached.
An uncached run needs network access. `KD_EQGPT_ASSET_DIR` can point to a local
directory containing `gpt_model/PDEGPT_wave_breaking.pt`; the Python API also
accepts `EqGPTConfig(weights_path=...)` or `asset_dir`. The mirror is
`timeoutHao/KD-data`, with a pinned revision and SHA-256 verification.
Multi-case wave mode also needs `WaveBreaking.pkl` and per-case surrogates.
Surrogates resolve through `v1_asset_dir`, then `KD_V1_WAVE_ASSETS`, then the
Hub mirror. The pickle is not downloaded: in a source checkout its default
is `data/hf-knowledgediscover/WaveBreaking.pkl` relative to the repository.
Wheel users should supply `wave_pkl_path`. Both `wave_pkl_path` and
`v1_asset_dir` are Python-only configuration fields.
The dataset passed to `fit` in this mode must equal the data of the primary
case (`primary_case`): axis order, field names and every coordinate and field
value are compared, and only the name may differ.

## References

Xu et al. (2025). "Generative discovery of partial differential equations by learning from math handbooks". *Nat. Commun.* 16, 10255. [Paper](https://doi.org/10.1038/s41467-025-65114-2)

Code: [woshixuhao/EqGPT](https://github.com/woshixuhao/EqGPT)

<div style="font-size: 0.85em" markdown="1">

Implementation notes. KD drives the published checkpoint through its own sampler and reward. The
unused decoder-encoder attention submodule is omitted; forward equivalence
was checked on checkpoint logits, and the vocabulary is copied byte for byte.
Sampling follows the same legal mechanism without reproducing the reference's
random stream. Evolution mode uses platform finite differences where the
reference used autograd surrogates, which changes the available high-order
atoms. Malformed and length-truncated sentences are discarded; degenerate
reward matrices receive zero, and least squares uses `rcond=None`.
The reference's fixed elite-pool size is configurable as `top_k`.

The plugin runs the single-case pipeline and the multi-case wave-breaking
pipeline, where one structure is fitted across 12 experiments. Multi-case
reward averages the cases scored successfully.

</div>
