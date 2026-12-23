Use `population`, the facade spelling; `num` is not a JSON parameter.
Each field and its first derivative along each non-target axis can be a leaf,
while only the left-hand-side field is the default regression column.
AIC ranks candidates within the same dataset. A low native NMSE does not
establish recovery, and derivative spellings are not merged; use atomic
terminals where they exist.

Generation cost grows with grid points, spatial axes and population. Each
generation scores at most `2*int(population*p_cro) + population - 1`
candidates (crossover children plus mutated members; duplicates are not
scored), about 1.4 to 1.6 times the population over a default search. The
default population is 40 on a grid and 20 on a table. On four noise-free
benchmark grids at 50 generations, 40 found the full equation in 240 of 240
runs and 20 in 227 of 240, for about twice the CPU time; 80 further seeds with
40 gave 79. Autograd trains before the first generation; select it with `derivatives="autograd"`
and inject a trained surrogate to avoid fresh training. A
`smooth_input(method="network")` field is a separate derived input, searched
like any other input, not a surrogate SGA injects.
`restart_interval` redraws the population every k generations with seed +
1000*j. A fork's reseed stride can overlap that restart seed schedule;
choose fork seeds with that overlap in mind. With k = 5 and population 10 on
noise-free benchmark problems, restarting found the equation on 23 seeds
where one continuous run of the same evaluation count did not and the
reverse on 4 (two problems), and 38 against 19 on five more problems.
Resuming runs from their checkpoints with continue, retune or fork
decisions found it on 3 seeds where one continuous run did not and the
reverse on 2. The restart comparisons date from 2026-09-18/19 and used
scripts before built-in `restart_interval` (2026-10-05); the checkpoint
resume/fork comparison dates from 2026-09-18. All predate the 2026-10-07
STRidge first-round empty-support correction and have not been remeasured
on the current code.
