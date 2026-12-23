Input data selects between the grid modes and tabular mode, and `pinn`
selects between the two grid modes; there is no `mode` parameter. The grid
vocabulary is built from the input: every field (the target is the
left-hand side, not a token), the spatial axes as coordinates, `add`, `mul`,
`div`, `n2`, `n3`, and `diff_<axis>`, `diff2_<axis>` and `diff3_<axis>` for
each spatial axis. It has no `sin`, `cos` or `t`, so on a grid a law with a
trigonometric factor or an explicit time dependence is outside what
`run_discovery` can find with this instrument. Spatial axes other
than `x` and `y` are refused. The vocabulary a run actually searched is
sealed in its record: `run_spec.config.searched_vocabulary` in `record.json`
holds the operators, the state and coordinate variables, and the engine's
token names and arities (on a sketch run, the library narrowed to the
sketch). Read it there rather than reconstructing it from the parameters
you passed.
`library` requires the separate typed Python route and is unavailable through
`run_discovery`. `savgol_window` is the available preprocessing control for
noisy grids.

On grid data, `pinn` selects PINN mode (`mode2`): pass a JSON object of the
keys listed under Parameters, `{}` for all defaults. The first retraining
phase follows generation `n_iterations` (its row in the Parameters table gives
the default of `mode2`). A fresh call whose `generations` do not exceed it has
no retraining phase, so pass a smaller `n_iterations` with a short search.
`n_iterations`, `stability_selection` and `stability_queue_capacity` take
effect only with `pinn`. Plan the time as three parts: the pretraining,
`pretrain_epoch` times the number of observations (`obs_ratio` of the grid
points); the search, evaluations (`batch_size` times `generations`) times the
number of collocation points; and each retraining phase, `pinn_epoch` times the
number of observations and collocation points (and of local samples when
`local_sample` is on). One fit at the defaults took 32 to 53 minutes on five
1-D problems (medians, one thread of a busy server): 22 to 29 minutes in the
search, 8 to 20 in the pretraining and 1 to 2 in the one retraining phase.

On data with 1, 5 and 10 % noise, PINN mode at the defaults returned the right
terms with every coefficient within 10 % in 27 of 27 fits on Burgers,
Chafee-Infante and convection-diffusion. On KdV (3 fits) and Allen-Cahn (12
fits) it found the right terms, but the largest coefficient error was 24 to 32 %
and 9 to 31 %, on clean data as well, because the coefficients are fitted on the
network's derivatives; the Allen-Cahn laws also held extra terms, most with
coefficients around 1e-8. On clean data search without `pinn`.

A call with `pinn` accepts a sketch: its pins
are deducted from every rebuilt collocation target and enter the PINN
residual, and its anchors are fitted on every rebuilt evaluator.

A PINN-mode run is continued, adjusted, rolled back and forked with
`resume_from_run_id` like a run without `pinn`. The child keeps the parent's
network and does not pretrain. Generations are counted along the lineage, not
per call: the first retraining phase follows generation `n_iterations`
counted from the start of the first call, and the child's `generations` add
to that count. A parent that ended exactly on a retraining boundary (with the
default cycle length, a count that is a multiple of `n_iterations`) has not
run that phase; the child runs it first, before its first generation. That
phase is preparation, as pretraining is in a fresh call. The clean-stop clock
starts at fit entry, so pretraining and an owed retraining phase come out of
the cap; neither is cut short, and a search whose cap preparation spent
still runs one generation and seals a record.
The parent sends SIGTERM at the cap plus 120 seconds from the worker's start,
including preparation; a call still running then is terminated and returns a
failure. A retraining phase reached
later in the call starts no further training epoch once the cap is reached;
the run then ends after the next generation with a sealed record. A fork
(`reseed`) keeps the parent's observation and collocation points; its search
and the local samples follow the new seed.

Plan evaluations as `batch_size` times generations. A small batch and a few
generations are a probe, not a recovery budget: with the default batch size and
number of generations a run draws 50000 expressions on a grid and 25000 on a
table. On noise-free benchmark
problems with batch 128 and epsilon 0.05 (not the defaults), eight
cold-started segments found the equation on 6 seeds where one continuous run
did not and the reverse on 22. Eight segments that carry the network and
optimizer state gave 11 against 13 against one continuous run, and 23 against
9 against eight cold-started segments. Raising the evaluation
cap from 8000 to 96000 (112000 on one of the two that stayed at 0/3)
left four problems at 0/3, 0/3, 1/3 and 1/3, from 0/3
each. Reward combines fit with
complexity and is not a recovery criterion. Read the split law and its aligned
coefficients when the display is a nested genotype. Valid proposals with an
unchanged best score record no improvement; neither a flat curve nor an
improving final iteration establishes representability or recovery.
