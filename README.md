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

**KD** is a Python package for equation discovery. It finds a partial differential equation
from a field sampled in space and time, an ordinary differential equation from trajectories,
and an expression `y = f(X)` from a table. Five algorithms developed in the Scientific
Artificial Intelligence Lab (SGA-PDE, DLGA-PDE, DISCOVER, EqGPT, LLM4ED) and two external
packages (PySR, PySINDy) run through one `kd.Model` interface.

<div align="center">
<img src="https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/search-kdv.gif" width="838" alt="Above, a search on the KdV data with a short candidate equation from each generation. Below, its result u_t = -u*u_x - 0.0025*u_xxx, the true equation, and the solution of the result beside the data.">
</div>

SGA-PDE at its default settings on the KdV field that ships with KD, seed 7. The upper part
replays the search. The grey equations are candidates, a short one from each generation with
its coefficients rounded to two digits, and generation 12 of 50 finds the equation. The lower
part shows the result, which agrees with the true equation, and its solution beside the data.

## Python quick start

```bash
pip install sail-kd
```

```python
import kd

dataset = kd.load_burgers()
model = kd.Model(algorithm="sga", seed=0).fit(dataset)
print(model.result_.equation)  # u_t = 0.1*u_xx - 0.5*(u**2)_x
model.report("out/burgers")
```

The search takes one to two minutes on a laptop CPU. Since `0.5*(u**2)_x` is `u*u_x`, the
printed equation is the Burgers equation, `u_t = -u*u_x + 0.1*u_xx`. `model.report` writes
an HTML page with the equation, its solution beside the data, the residuals and the
progress of the search. [First fit](https://scientific-artificial-intelligence-lab.github.io/kd/examples/getting_started/) explains the result, and the
[installation guide](https://scientific-artificial-intelligence-lab.github.io/kd/start/installation/) covers uv, the CPU and CUDA builds of PyTorch
and the optional components.

## Examples

<table>
<tr>
<td width="50%" valign="top">
<a href="https://scientific-artificial-intelligence-lab.github.io/kd/examples/wave_breaking/"><img src="https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/card-breaking-waves.png" alt="Surface elevation measured in one of the wave-tank experiments, over time and position"></a>
<b><a href="https://scientific-artificial-intelligence-lab.github.io/kd/examples/wave_breaking/">Breaking waves</a></b><br>
<sub>EqGPT on measurements from 12 wave-tank experiments. The run reproduces the structure of the published breaking-wave equation, and KD fits its coefficients to each experiment.</sub>
</td>
<td width="50%" valign="top">
<a href="https://scientific-artificial-intelligence-lab.github.io/kd/gallery/coefficients/"><img src="https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/card-adjust-coefficients.png" alt="The KdV equation with a scale under each coefficient, and the data, the solution of the changed equation and their difference"></a>
<b><a href="https://scientific-artificial-intelligence-lab.github.io/kd/gallery/coefficients/">Adjust the coefficients</a></b><br>
<sub>Drag a coefficient of the recovered KdV or Burgers equation. The browser solves the changed equation and shows where the solution differs from the data.</sub>
</td>
</tr>
</table>

The [gallery](https://scientific-artificial-intelligence-lab.github.io/kd/gallery/) shows further recovered equations with their movies, among them
Allen-Cahn, Klein-Gordon, the Burgers equation in two dimensions and the Lorenz system. The
[tutorials](https://scientific-artificial-intelligence-lab.github.io/kd/examples/) are notebooks with recorded outputs, and [`examples/`](https://github.com/Scientific-Artificial-Intelligence-Lab/kd/blob/trunk/examples/)
holds runnable scripts.

## Discover an equation in the browser

KD Studio is the local web interface of KD. A search there has six steps: Data, Prepare,
Search, Verify, Compare and Report.

<a href="https://scientific-artificial-intelligence-lab.github.io/kd/demo/"><img src="https://raw.githubusercontent.com/Scientific-Artificial-Intelligence-Lab/kd/trunk/docs/images/studio-result.png" width="838" alt="KD Studio after a search on the Burgers data: the equation, three checks of it, and the data beside the solution of the equation"></a>

```bash
pip install "sail-kd[ui]"
kd-ui --workspace ./kd-ui-workspace
```

Open the full URL printed in the terminal. Data, runs and reports are kept in the workspace
folder and are there again at the next start. KD Studio runs on Linux, WSL and Windows.

The [preview](https://scientific-artificial-intelligence-lab.github.io/kd/demo/) opens in the browser without an installation and shows recorded
results. The [KD Studio quick start](https://scientific-artificial-intelligence-lab.github.io/kd/start/web-ui/) describes a first search, and a
[video of 81 seconds](https://cdn.jsdelivr.net/gh/Scientific-Artificial-Intelligence-Lab/kd@trunk/docs/images/ui-walkthrough.mp4)
shows one, recorded with KD 0.10.0.

## Use your own data

`kd.load` reads CSV, NumPy, MATLAB and HDF5 files. `kd.inspect_file` lists the arrays of a
file, whose names are then assigned to the coordinates and the field:

```python
kd.inspect_file("run.mat")
dataset = kd.load("run.mat", coords={"x": "x", "t": "t"},
                  fields={"u": "usol"}, lhs="u_t")
```

[Use your own data](https://scientific-artificial-intelligence-lab.github.io/kd/start/python/#use-your-own-data) goes from a file to a report.
[Data requirements](https://scientific-artificial-intelligence-lab.github.io/kd/data/shape/) describes the supported layouts, including scattered
points, PDEBench files and arrays in memory.

KD also ships with datasets. Most of the simulated ones are the benchmark data of the lab's
papers on equation discovery, from Burgers and KdV to 2-D Burgers and Klein-Gordon. Two are
experimental, wave-tank surface elevations and chromatography retention volumes, and are
used with the permission of their authors. The [dataset catalog](https://scientific-artificial-intelligence-lab.github.io/kd/data/datasets/) gives
the equations, grids, sources and licenses.

## Algorithms

| Algorithm | `algorithm=` | Approach | Origin | Time of one default fit |
|-----------|--------------|----------|--------|-------------------------|
| [**SGA-PDE**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/sga/) | `"sga"` | Genetic algorithm over symbolic expression trees | Chen et al. 2022 | 1 to 2 minutes |
| [**DISCOVER**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/discover/) | `"discover"` | LSTM controller trained by policy gradient | Du et al. 2024 | 1 to 2 minutes |
| [**DLGA-PDE**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/dlga/) | `"dlga"` | Neural-network surrogate and genetic algorithm | Xu et al. 2020 | hours; minutes with a [trained network](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/dlga/#usage-with-a-trained-network) |
| [**EqGPT**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/eqgpt/) | `"eqgpt"` | Pretrained GPT proposes equations, reward-guided fine-tuning | Xu et al. 2025 | 7 to 9 minutes |
| [**LLM4ED**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/llm4ed/) | `"llm4ed"` | A language model proposes equations as text, scored by sparse regression | Du et al. 2024 | depends on the endpoint |
| [**PySR**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/pysr/) | `"pysr"` | Genetic programming over expression trees | External, Cranmer 2023 | 4 to 9 minutes |
| [**PySINDy**](https://scientific-artificial-intelligence-lab.github.io/kd/algorithms/pysindy/) | `"pysindy"` | STLSQ sparse regression over a KD term library | External, de Silva et al. 2020 | seconds |

The times are for bundled data with one spatial axis on a CPU, with 4 threads for EqGPT and
PySR. All seven algorithms take the same grid dataset and return the same result object, so
only `algorithm=` changes from one to another. PySR needs the extra `sail-kd[pysr]`, EqGPT
downloads its pretrained model at the first use, and LLM4ED needs the address and key of a
model endpoint.

SGA-PDE, DISCOVER and PySINDy are the first choice for data on a grid. On clean data, two of
them that find the same equation confirm each other. When they disagree, try another `seed`,
more `generations` or a third algorithm.

## Further uses

- **Noisy data.** `fit` searches a denoised copy when it finds noise in grid data, and from
  about 1.5 % noise on it says that the equation can be wrong. [Noisy data](https://scientific-artificial-intelligence-lab.github.io/kd/data/noise/)
  gives the next steps. In a test on four equations with 5 and 10 % noise, these steps
  returned the right equation in 40 of 40 cases with PySINDy and in 36 of 40 with SGA-PDE.
- **Tables.** Five of the algorithms also search for `y = f(X)` in a
  [feature table](https://scientific-artificial-intelligence-lab.github.io/kd/data/shape/#tabular-data). [Column chromatography](https://scientific-artificial-intelligence-lab.github.io/kd/examples/two_engines/)
  applies DISCOVER and PySR to 74 measured conditions and locates the published formula
  among the results of both.
- **ODE trajectories.** `kd.load(..., kind="trajectory")` reads
  [time series](https://scientific-artificial-intelligence-lab.github.io/kd/data/shape/#ode-trajectories) of different lengths and time grids, and each
  state gets its own equation. The [Lorenz example](https://scientific-artificial-intelligence-lab.github.io/kd/gallery/lorenz/) recovers all three.
- **Partly known equations.** A [sketch](https://scientific-artificial-intelligence-lab.github.io/kd/guide/sketch/) fixes the known terms and limits the
  number and the form of the unknown ones.
- **Second order in time.** SGA-PDE, DLGA-PDE, DISCOVER, PySR and PySINDy fit equations for
  `u_tt` with `target_lhs_order=2`, as in the [Klein-Gordon example](https://scientific-artificial-intelligence-lab.github.io/kd/gallery/klein-gordon/).
- **Long runs and batches.** A search can be [saved and resumed](https://scientific-artificial-intelligence-lab.github.io/kd/design/resume/), and
  `kd.harness` runs [several algorithms on several datasets](https://scientific-artificial-intelligence-lab.github.io/kd/design/batch/).
- **Single steps.** The same package [fits given terms](https://scientific-artificial-intelligence-lab.github.io/kd/api/terms/) without a search and
  draws [single figures](https://scientific-artificial-intelligence-lab.github.io/kd/viz/) of the report.
- **Language-model agent.** The experimental [`kd-agent`](https://scientific-artificial-intelligence-lab.github.io/kd/guide/controller/) uses a
  configured model endpoint to run searches and write a report.

[llms.txt](https://scientific-artificial-intelligence-lab.github.io/kd/llms.txt) and
`help(kd)` give AI assistants a guide to the package.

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
