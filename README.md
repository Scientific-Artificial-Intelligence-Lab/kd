<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/kd-mark-dark.svg">
  <img src="https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/kd-mark.svg" alt="" width="72">
</picture>

<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/kd-title-dark.svg">
  <img src="https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/kd-title.svg" alt="Knowledge Discovery" height="42">
</picture>
</h1>

Discovering governing equations from data

[![PyPI](https://img.shields.io/pypi/v/sail-kd?style=flat-square&color=46256b&label=pypi)](https://pypi.org/project/sail-kd/)
[![Documentation](https://img.shields.io/badge/documentation-online-21918c?style=flat-square)](https://scientific-artificial-intelligence-lab.github.io/kd/documentation/)
[![Python](https://img.shields.io/badge/python-3.11%2B-46256b?style=flat-square)](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-46256b?style=flat-square)](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/LICENSE)

[Website](https://scientific-artificial-intelligence-lab.github.io/kd/) ·
[Documentation](https://scientific-artificial-intelligence-lab.github.io/kd/documentation/) ·
[Getting started](https://scientific-artificial-intelligence-lab.github.io/kd/start/) ·
[User guide](https://scientific-artificial-intelligence-lab.github.io/kd/guide/) ·
[Tutorials](https://scientific-artificial-intelligence-lab.github.io/kd/examples/) ·
[API reference](https://scientific-artificial-intelligence-lab.github.io/kd/api/)

</div>

**KD** discovers the governing partial differential equation from a field
sampled on a spatiotemporal grid. The same `Model.fit` also takes a plain
feature table and returns a scalar expression `y = f(X)`.
Five in-house algorithms (SGA, DLGA, DISCOVER, EqGPT, LLM4ED) and two external
baselines (PySR, PySINDy) run behind one `kd.Model` API, with a common dataset
interface, visualization and HTML reports.

## Discover an equation in the browser

The local web interface takes you from a dataset to a fitted equation, its
diagnostics and a comparison with other runs. Select data, configure a search,
follow its progress and inspect the result in one workspace.

<a href="https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/docs/images/ui-walkthrough.mp4">
<img src="https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/ui-result.png" width="960" alt="Completed Burgers search in KD; click to follow the first-search video from startup through data loading, parameter entry and results">
</a>

Click the image for a step-by-step first search: start KD, load Burgers from
the catalog, enter the search parameters, watch the progress and open the result.
The 81-second MP4, recorded with KD 0.10.0, shows the actual mouse clicks,
typed values and page transitions, with accelerated playback and shortened waits.
[Open the recorded walkthrough (MP4)](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/docs/images/ui-walkthrough.mp4),
[open the KD Studio preview](https://scientific-artificial-intelligence-lab.github.io/kd/demo/),
or [follow the written steps](https://scientific-artificial-intelligence-lab.github.io/kd/guide/web-interface/).

### Install and open a workspace

In an activated Python 3.11+ environment on Linux, WSL or Windows:

```bash
uv pip install "sail-kd[ui]==0.11.0" --torch-backend=auto
kd-ui --workspace ./kd-ui-workspace
```

Open the URL printed in the terminal to load data, configure searches, inspect
results and compare runs. Uploads and run history are stored in the workspace;
restart with the same workspace path to reopen them. The
[installation guide](https://scientific-artificial-intelligence-lab.github.io/kd/start/installation/)
covers environment setup and pip installation. With [uv](https://docs.astral.sh/uv/),
`--torch-backend=auto` selects a PyTorch build for the available hardware.

| Step | What you do |
|------|-------------|
| **Data** | Choose a bundled dataset or load a file, map its arrays and inspect the field. |
| **Search** | Choose derivatives, discovery methods and the coefficient fit, set parameters and seeds, and follow the best expression and score history. |
| **Result** | Read the equation and coefficients; inspect residuals, the forward error, the drop-one-term test and the subdomain test. |
| **Compare** | Remeasure runs on the same data, compare their equations and keep their configurations and reports. |

Python scripts use the same algorithms through `kd.Model`. The experimental
[`kd-agent` controller](https://scientific-artificial-intelligence-lab.github.io/kd/guide/controller/)
uses a configured language-model endpoint to organize searches and write reports.

## Python quick start

For Python use, install the base package:

```bash
uv pip install sail-kd --torch-backend=auto
```

For a source checkout, clone this repository's `trunk` branch and run `uv sync`.
The [installation guide](https://scientific-artificial-intelligence-lab.github.io/kd/start/installation/)
also covers CPU/CUDA builds and optional components.

Discover Burgers' equation from the bundled 256 × 201 field:

```python
import kd

dataset = kd.load_burgers()
model = kd.Model(algorithm="sga", seed=0)
model.fit(dataset)

print(model.result_.equation)  # u_t = 0.1*u_xx - 0.5*(u**2)_x
```

The search runs at its default settings and takes one to two minutes on a laptop CPU.
It recovers the Burgers equation: `0.5*(u**2)_x` is `u*u_x`, so the printed law is

$$u_t = -u\,u_x + 0.1\,u_{xx}$$

<div align="center">
<img src="https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/burgers-discovery.gif" width="820" alt="Burgers discovery: a moving time marker on the true field and the true profile compared with the predicted profile from the discovered PDE's forward solution">
</div>

The animation follows the field through time. The marker on the left selects
the profile shown on the right, where the observations are compared with the
forward solution of the discovered PDE. The solution uses this fit's coefficients,
starts from the dataset's initial condition and uses its periodic spatial boundary.
The [full field comparison](https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/burgers-discovery.png) includes the residual.

[First fit](https://scientific-artificial-intelligence-lab.github.io/kd/examples/getting_started/)
explains the result and its diagnostics. `model.report("out/burgers")` writes an
HTML report with convergence, residuals, field comparisons and search diagnostics.

Your own data enters through `kd.load`, which takes a catalog id or a file path.
Inspect a file's arrays first, then name its coordinates and fields:

```python
kd.inspect_file("run.mat")
dataset = kd.load("run.mat", coords={"x": "x", "t": "t"},
                  fields={"u": "usol"}, lhs="u_t")
```

[Use your own data](https://scientific-artificial-intelligence-lab.github.io/kd/data/shape/#load-a-dataset-from-a-file)
also covers registered layouts such as PDEBench HDF5, sample selection and
`PDEDataset.from_arrays` for arrays already in memory.

## Algorithms

The five in-house algorithms are refactored re-implementations of methods
developed in the Scientific Artificial Intelligence Lab. Swap the `algorithm=`
string to switch; all seven share one dataset interface and one result object.
Each linked page covers the method, its parameters and setup.

| Algorithm | `algorithm=` | Origin | Approach |
|-----------|--------------|--------|----------|
| [**SGA-PDE**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/sga/) | `"sga"` | Chen et al. 2022 | Genetic algorithm over symbolic expression trees |
| [**DLGA-PDE**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/dlga/) | `"dlga"` | Xu et al. 2020 | Neural-network surrogate + genetic algorithm |
| [**DISCOVER**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/discover/) | `"discover"` | Du et al. 2024 | LSTM controller + policy gradient |
| [**EqGPT**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/eqgpt/) | `"eqgpt"` | Xu et al. 2025 | Pretrained GPT proposes candidate PDEs, followed by reward-guided fine-tuning |
| [**LLM4ED**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/llm4ed/) | `"llm4ed"` | Du et al. 2024 | An LLM proposes candidate equations as text, scored by a sparse-regression reward |
| [**PySR**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/pysr/) | `"pysr"` | External, Cranmer 2023 | Genetic programming over expression trees |
| [**PySINDy**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/pysindy/) | `"pysindy"` | External, de Silva et al. 2020 | Native STLSQ sparse regression over a KD term library |

SGA-PDE, DISCOVER, LLM4ED, PySR and PySINDy also accept feature tables. Every algorithm
accepts a [sketch](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/examples/21_sketch_discovery.py) for a PDE on gridded data,
apart from EqGPT's multi-case wave and steady modes; a sketch
specifies known terms and constrains the unknown remainder. Algorithm settings
can be passed as `Model` keywords;
[the API reference](https://scientific-artificial-intelligence-lab.github.io/kd/api/config/)
documents their types, defaults and programmatic configuration schemas.

## First choice, checks and noise

SGA-PDE, DISCOVER and PySINDy are the first choice for data on a grid. On clean data,
two of them that find the same equation confirm each other, and
`model.report("out/burgers")` compares the integrated equation with the data. When they
disagree, try another `seed`, more `generations` or a third algorithm.

| Algorithm | Typical time of one default fit, bundled data with one spatial axis |
|-----------|--------------------------------------------------------------------|
| SGA-PDE | one to two minutes on a laptop CPU for the Burgers data |
| DISCOVER | one to two minutes on a laptop CPU for the Burgers data; 15 to 60 minutes with `pinn={}` |
| EqGPT | 7 to 9 minutes with 4 threads |
| DLGA-PDE | hours, because it trains a network first; [short setting](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/dlga/#usage): about a minute. [`examples/data`](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/examples/data) holds two trained networks for the bundled Burgers data: `kd.Model(algorithm="dlga", surrogate_model="examples/data/burgers_dlga_network.pt")` uses the one for the clean data. `kd.surrogate_field(noisy, kd.models.load_field_model("examples/data/burgers_noise15_network.pt"))` returns the values of the other one, for `noisy = kd.add_noise(kd.load_burgers(), 0.15, seed=2026)`; search them with SGA-PDE |
| LLM4ED | depends on the language-model endpoint |
| PySR | 6 to 9 minutes with 4 threads |
| PySINDy | seconds |

`fit` denoises grid data in which it finds noise. From about 1.5 % noise on it also says that
the equation can be wrong. The next step is then a second search that takes its derivatives from
a neural network fitted to the data, and `kd.forward_error` compares the two equations:

```python
# DISCOVER's network mode, 15 to 60 minutes:
second = kd.Model(algorithm="discover", pinn={}, seed=0).fit(dataset)

# Or a search of the values of a trained network: about 10 minutes with 4 CPU threads,
# about 20 seconds on an A100 with device="cuda":
from dataclasses import replace
recipe = replace(kd.models.DLGA_NN_1, max_epochs=5000)
smooth = kd.network_smooth(dataset, recipe=recipe, seed=0)
second = kd.Model(algorithm="sga", seed=0).fit(smooth.dataset)
```

[Noisy data](https://scientific-artificial-intelligence-lab.github.io/kd/data/noise/)
gives the complete steps, which also fit the coefficients to the noisy data themselves
(`kd.refit_terms(..., method="weak")`). The table counts the right equations; "Default" and
"With refit" give DISCOVER, SGA-PDE and PySINDy, each of 10 fits, and "All steps" the example
on that page with SGA-PDE and with PySINDy, each of 10. The refit does not take every term: 28
of the 80 SGA-PDE equations behind "All steps" kept the coefficients of their fit.

| Data | Default, 1 % noise | Default, 5 % | Default, 10 % | With refit, 5 % | With refit, 10 % | DISCOVER, `pinn={}`, 1, 5 and 10 % | All steps, 5 and 10 % |
|---|---|---|---|---|---|---|---|
| Burgers | 8, 10, 10 | 0, 0, 0 | 0, 0, 0 | 8, 0, 8 | 6, 0, 6 | 9 of 9 | 10, 10 |
| KdV | 10, 9, 10 | 0, 0, 0 | 0, 0, 0 | 6, 8, 10 | 4, 2, 10 | 0 of 3 (1 and 5 %) | 10, 10 |
| Chafee-Infante | 10, 10, 10 | 3, 3, 3 | 0, 0, 0 | 9, 9, 10 | 6, 8, 10 | 9 of 9 | 7, 10 |
| Allen-Cahn | 10, 10, 10 | 10, 9, 10 | 9, 10, 10 | 10, 9, 10 | 9, 10, 10 | 0 of 9 | 9, 10 |

AI assistants find the same guide in
[llms.txt](https://scientific-artificial-intelligence-lab.github.io/kd/llms.txt) and in
`help(kd)`.

## Tabular data

`Model.fit` also accepts a `TabularDataset`: a plain feature table, searched for
`y = f(X)` with no fields, no derivatives and no term library to supply. The
example below uses the bundled TLC-CC measurements, 74 chromatography conditions.
The search takes about 9 minutes on a laptop processor. At seed 0 its front contains
the published form r/(a*R_F + b), with a and b close to the published 0.147 and
0.0114.

```python
import kd

dataset = kd.load_tlc_cc(target="start")  # X = (R_F, r), y = V_S
model = kd.Model("discover", generations=200, seed=0,
                 batch_size=1000, reward_alpha=0.005, max_length=15).fit(dataset)

for entry in model.result_.pareto_front():
    print(entry.complexity, entry.loss, entry.scale, entry.expression)
```

The Pareto front records accuracy and expression size. Each entry holds the raw
candidate in `entry.expression` and its fitted outer coefficient in `entry.scale`;
both are needed to read the fitted expression. SGA-PDE, DISCOVER, LLM4ED, PySR
and PySINDy run in tabular mode. [Column chromatography](https://scientific-artificial-intelligence-lab.github.io/kd/examples/two_engines/)
compares the DISCOVER and PySR fronts and their recovered coefficients with the
published formula.

## ODE trajectories

Time series of an ODE system load with `kd.load(..., kind="trajectory")`. The
file below is a long table with one row per sample: a trajectory id column
(`run`), a time column (`time`) and one column per state. Trajectories may
differ in length and time grid.

```python
import kd

trajectories = kd.load(
    "trajectories.csv",
    kind="trajectory",
    coords={"t": "time"},
    fields={"x": "position", "v": "velocity"},
    trajectory_id="run",
)
table = kd.trajectories_to_tabular(trajectories, "v", trim=2)
model = kd.Model("sga", seed=0).fit(table)
```

`kd.trajectories_to_tabular` differentiates each trajectory in time and returns
a feature table with every state as an input and the derivative of one state,
here `dv_dt`, as the target; `trim=2` drops two samples at each end of every
trajectory. The fit gives the law of that one state. Integrating the system
forward needs one law per state, so the projection and the fit are repeated for
`x`.

## Examples and datasets

<table>
<tr>
<td width="50%">
<a href="https://scientific-artificial-intelligence-lab.github.io/kd/examples/wave_breaking/"><img src="https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/card-wave-breaking.png" alt="Wave-tank measurements and the published EqGPT equation"></a>
<b><a href="https://scientific-artificial-intelligence-lab.github.io/kd/examples/wave_breaking/">Breaking waves</a></b><br>
<sub>Reproduce the structure of the published EqGPT equation on 12 wave-tank experiments; KD fits the coefficients.</sub>
</td>
<td width="50%">
<a href="https://scientific-artificial-intelligence-lab.github.io/kd/examples/two_engines/"><img src="https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/card-two-engines.png" alt="DISCOVER and PySR Pareto fronts for chromatography measurements"></a>
<b><a href="https://scientific-artificial-intelligence-lab.github.io/kd/examples/two_engines/">Column chromatography</a></b><br>
<sub>Compare DISCOVER and PySR on 74 measured conditions and locate the published formula on each Pareto front.</sub>
</td>
</tr>
</table>

The
[KdV walkthrough](https://scientific-artificial-intelligence-lab.github.io/kd/examples/kdv_walkthrough/)
follows an SGA-PDE search on the KdV field and explains the discovered terms and
the report.

The simulated datasets come from this lab's PDE-discovery papers, including
SGA-PDE, EqGPT and LLM4ED. The catalog runs from Burgers and KdV to 2D Burgers,
Klein-Gordon and the Fisher family. KD also bundles two experimental datasets:
wave-tank surface elevations and chromatography retention volumes, used with
the permission of the authors. The
[dataset catalog](https://scientific-artificial-intelligence-lab.github.io/kd/data/datasets/)
provides equations, grids, measurement protocols, sources and licenses;
[the dataset API](https://scientific-artificial-intelligence-lab.github.io/kd/api/datasets/)
also covers synthetic generators and downloads.

[All tutorials](https://scientific-artificial-intelligence-lab.github.io/kd/examples/)
and [runnable scripts](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/examples/) cover every algorithm, including
[tabular regression](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/examples/12_symbolic_regression.py) and
[algorithm comparison](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/examples/09_compare_algorithms.py).

## Discovery with a sketch

When part of the law is already known, `fit(dataset, sketch=...)` states that
part and searches the remainder. A pinned term is subtracted from the regression
target before the search and restored with its coefficient in the solution.
An anchored term fixes the structure while leaving its coefficient free.
A hole declares how many terms may fill it and what forms they may take,
including derivative order, operators, fields and axes.

With the quick start's `dataset` and `model`, this sketch pins the advection
term with its coefficient and leaves one hole for a single term of derivative
order at most 2:

```python
sketch = kd.Sketch(pinned={"u*u_x": -1.0},
                   holes=[kd.Hole(max_terms=1, max_deriv_order=2)])
model.fit(dataset, sketch=sketch)
```

`model.result_.equation` contains the pinned term, and
`model.result_.sketch_outcome` reports the clause-by-clause verdict and, when
the law satisfies every clause and fits the data, the certified solution.

Every algorithm accepts a sketch when it searches an evolution PDE on gridded data,
including DISCOVER's PINN mode, except EqGPT's multi-case wave mode. EqGPT's
steady mode also refuses sketches. `kd.instrument_schemas()`
declares the support of each mode clause by clause. The
[Burgers sketch example](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/examples/21_sketch_discovery.py) pins the advection term,
searches for the missing diffusion term and explains how the result is checked
against the sketch and the data.

PySINDy and LLM4ED also accept sketches on feature tables, including tables
projected from ODE trajectories. The [Sketch guide](https://scientific-artificial-intelligence-lab.github.io/kd/guide/sketch/)
covers supported clauses, saving specifications and passing them to the controller.

For second-order time targets such as `u_tt`, SGA, DISCOVER, PySR and PySINDy
accept `target_lhs_order=2` when it matches the dataset's left-hand side.
The [configuration reference](https://scientific-artificial-intelligence-lab.github.io/kd/api/config/)
describes the available modes and parameters.

## Further use

| Capability | Guide or example |
|------------|------------------|
| **Experimental controller**: configure a language-model endpoint, search a dataset and receive a Markdown report with `kd-agent` | [Controller guide](https://scientific-artificial-intelligence-lab.github.io/kd/guide/controller/) |
| **Figures and HTML reports**: inspect convergence, residuals, field comparisons and algorithm-specific diagnostics | [Visualization](https://scientific-artificial-intelligence-lab.github.io/kd/viz/) |
| **Checkpoint and resume**: save search state and continue from a recorded checkpoint | [Resume guide](https://scientific-artificial-intelligence-lab.github.io/kd/design/resume/) |
| **Batch experiments**: run an algorithm × dataset plan with recorded environments and consensus reports | [Batch guide](https://scientific-artificial-intelligence-lab.github.io/kd/design/batch/) |
| **Term evaluation**: fit candidate terms or validate them with per-term rejection reports | [Term API](https://scientific-artificial-intelligence-lab.github.io/kd/api/terms/) |
| **Dataset preview**: inspect axes, spacing, field statistics and the left-hand side before searching | [Data requirements](https://scientific-artificial-intelligence-lab.github.io/kd/data/shape/) |

## Citation and acknowledgements

For research using KD, cite the original works for the methods and datasets you
use. The five lab algorithms are refactored re-implementations of these methods;
their algorithm pages provide the papers and references:

- **SGA-PDE**: Chen et al., *Phys. Rev. Research* **4**, 023174 (2022);
  [original code](https://github.com/YuntianChen/SGA-PDE).
- **DLGA-PDE**: Xu et al. (2020);
  [paper and references](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/dlga/#references).
- **DISCOVER**: Du et al. (2024);
  [original code](https://github.com/menggedu/DISCOVER).
- **EqGPT**: Xu et al., *Nat Commun* **16**, 10255 (2025);
  [original code](https://github.com/woshixuhao/EqGPT).
- **LLM4ED**: Du et al., *Phys. Fluids* **36**, 097121 (2024);
  [original code](https://github.com/menggedu/EDL).

KD also builds on [PySR](https://github.com/MilesCranmer/PySR),
[PySINDy](https://github.com/dynamicslab/pysindy),
[SymPy](https://github.com/sympy/sympy) and
[PyTorch](https://github.com/pytorch/pytorch).
Dataset attribution and redistribution terms are in [NOTICE](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/NOTICE).

## License

[Apache-2.0](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/LICENSE). Copyright 2026 Mao, Hao and the Scientific Artificial
Intelligence Lab.
