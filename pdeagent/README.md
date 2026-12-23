# kd-agent

`kd-agent` is a command-line agent that finds the equation governing a data set
with [KD](https://github.com/Scientific-Artificial-Intelligence-Lab/kd). A
language model inspects the data, chooses one of KD's algorithms and its
parameters, runs the search and reads the result. It can then continue that
search, start another one, refit the coefficients or submit an equation. KD
performs all computations on the data. Each run writes a Markdown report with
the submitted equation, its coefficients and every search of the run, including
the searches that failed.

The source is the Python package `kdagent` in `src/kdagent`. It is distributed
with KD as the experimental `agent` extra.

## Install and run

```bash
python -m pip install "sail-kd[agent]"
kd-agent setup
kd-agent run --dataset burgers "Find the equation governing this data."
```

`kd-agent setup` asks for a language-model endpoint, its base URL, a model and
an API key. `kd-agent run` prints the path of the report when it finishes. The
[agent guide](https://scientific-artificial-intelligence-lab.github.io/kd/guide/controller/)
describes data files, interactive sessions, Sketches, usage notes and the other
options, and the
[agent example](https://scientific-artificial-intelligence-lab.github.io/kd/guide/agent-example/)
shows a session that saves a search and resumes it.

## Experience Library

The Experience Library is a JSON file that summarizes earlier searches on
problems with known equations. Each entry describes data by features such as the
number of axes, the number of points and a noise estimate. For data with these
features, the entry gives one configuration of an algorithm, the fraction of
searches that recovered the terms of the reference equation, the coefficient
error and the cost.

```bash
kd-agent run --data my_data.npz --memory experience.json \
    "Find the equation governing this data."
```

With `--memory`, the agent receives the entries that match the features of its
own data. The entries do not contain the names of the problems or data files.

A library is built in three steps: run the agent on problems with known
equations, grade the searches, and aggregate the graded searches.

### 1. Run the agent on known problems

```bash
export PYTHONHASHSEED=0
kd-agent run --data burgers.npz --workspace runs/burgers \
    "Find the equation governing this data."
kd-agent run --data heat.npz --workspace runs/heat \
    "Find the equation governing this data."
```

The files `burgers.npz` and `heat.npz` stand for the data of two problems whose
equations are known. A file with the arrays `x`, `t` and `u` loads without
further options.

`PYTHONHASHSEED` must be an integer. It is recorded with every search, and
searches without it cannot enter the library. Use one workspace per run: a
second session in the same workspace replaces its `trace.jsonl`, which is needed
for grading.

### 2. Grade the searches

The following script compares the equation found by each search with the
reference equation and writes `graded.jsonl`. It reads runs that were started
with `--data` on gridded data, and reference equations of the form `u_t = ...` or
`u_tt = ...`. Run it with the KD version that ran the searches, because it
records the version and the algorithm parameters of the current installation.
Run it before the workspaces are moved or renamed, because it records their
present path as `producing_workspace`.

```python
import json
from pathlib import Path

import kd

# workspace: (problem key, reference equation)
PROBLEMS = {
    "runs/burgers": ("burgers", "u_t = -u*u_x + 0.1*u_xx"),
    "runs/heat": ("heat", "u_t = 0.05*u_xx"),
}


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_input(workspace, dataset_id):
    """The data report and task kind that kd-agent stored for an input."""
    path = workspace / "inputs" / f"{dataset_id}.json"
    stored = json.loads(path.read_text())
    report = stored["summary"]["report"]
    del report["name"]
    return report, stored["task_kind"]


def read_replies(workspace):
    """The reply to each search call, by run_id."""
    replies = {}
    for row in read_lines(workspace / "trace.jsonl"):
        if row["run_type"] == "tool" and row["name"] == "run_discovery":
            output = row["outputs"]["output"]
            message = output if "content" in output else output["update"]["messages"][0]
            if message["content"].startswith("{"):
                reply = json.loads(message["content"])
                replies[reply["provenance"].get("run_id")] = reply
    return replies


def grade(law, equation, report):
    """Compare a law with the reference equation term by term."""
    names = {
        "axes": [axis["name"] for axis in report["axes"]],
        "fields": [field["name"] for field in report["fields"]],
    }
    reference = kd.law_from_equation(equation, **names)
    result = {"structure": False, "max_relative_error": None, "heldout_nrmse": None}
    if law is None:
        return result
    lhs = law["lhs"]
    if f"{lhs['field']}_{lhs['axis'] * lhs['order']}" != reference.lhs:
        return result
    try:
        verdict = kd.judge_law(
            law["support"], law["coefficients"],
            reference.terms, reference.coefficients,
            **names, small_term_rtol=0.001, coeff_rtol=0.05,
        )
    except ValueError:  # the law has a term that judge_law does not compare
        return result
    result["structure"] = verdict.structure_ok
    result["max_relative_error"] = verdict.max_relative_error
    return result


def graded_searches(folder, problem_key, equation):
    workspace = Path(folder).resolve()
    replies = read_replies(workspace)
    for search in read_lines(workspace / "tree.jsonl"):
        if search["event"] != "segment":
            continue
        reply = replies[search["run_id"]]
        provenance = reply["provenance"]
        budget = reply["budget"]["time_budget_seconds"]
        cap = provenance["time_cap_seconds"]
        searched = search["selection_forward"]["input"]
        root = searched["chain"][0]
        root_report, task_kind = read_input(workspace, root["dataset_id"])
        search_report, _ = read_input(workspace, searched["dataset_id"])
        line = {
            "problem_key": problem_key,
            "group": problem_key,
            "workspace": folder,
            "producing_workspace": str(workspace),
            "run_id": search["run_id"],
            "record_hash": None,
            "producer": "search",
            "task_kind": task_kind,
            "root_input": {**root, "report": root_report},
            "search_report": search_report,
            "facade_params": provenance["params"].get("facade_effective", {}),
            "defaults_applied": provenance["params"]["defaults_applied"],
            "conditions": {
                **provenance["execution_conditions"],
                "soft_seconds": cap if budget is None else budget,
                "budget_tier": None if budget is None
                else "full" if cap >= budget / 2 else "short",
            },
            "grade": None,
            "wall_seconds": provenance["wallclock_seconds"],
        }
        if search["status"] == "completed":
            record = workspace / search["run_dir"] / "record.json"
            line["record_hash"] = json.loads(record.read_text())["record_hash"]
            line["grade"] = grade(search["law"], equation, root_report)
        else:
            line["failure"] = {
                **reply["failures"][0],
                "search_started": provenance.get("search_started"),
            }
        yield line


lines = [{
    "format": "kd-agent-graded-searches-v1",
    "rules_version": "judge-law-v1",
    "instrument_schema_sha256": kd.instrument_schema_digest(),
    "examinee_version": f"kd-{kd.__version__}",
    "groups": {problem[0]: "train" for problem in PROBLEMS.values()},
}]
for folder, problem in PROBLEMS.items():
    lines.extend(graded_searches(folder, *problem))
Path("graded.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
```

[`kd.judge_law`](https://scientific-artificial-intelligence-lab.github.io/kd/api/recovery/)
compares the terms and coefficients of two equations without data. With
`small_term_rtol=0.001`, it ignores terms of the found equation whose coefficient
is below 0.1 % of the largest one. A search that found an equation with another
left-hand side counts as not recovered.

### 3. Build the library

```bash
kd-agent experience build --graded-runs graded.jsonl \
    --out experience.json --log build-log.json
```

The command reads the graded file and the workspaces it names. It runs no
search, calls no language model and does not need the `agent` extra. `--log`
writes the problems behind each entry and the reason for every line that was
left out. `--min-support N` keeps only the entries that rest on at least `N`
distinct problems; the default is 1.

To add later searches, append their lines to `graded.jsonl`, add new problems to
the `groups` of its header, and build the library again.

Store the library and the log outside the workspaces of later runs: the model
can read the files in its workspace, and `--memory` refuses a library that lies
there. After a KD upgrade that changes algorithms or parameters, `kd-agent run`
asks for the library to be built again from the graded file.

## Format of the graded searches

The script in step 2 writes this format and shows where a workspace stores the
values. `graded.jsonl` is a JSON Lines file: the first line is a header, and
each further line describes one search. Paths are relative to the directory of
the file.

### Header

| Key | Content |
|---|---|
| `format` | `"kd-agent-graded-searches-v1"` |
| `rules_version` | A name for the grading rule. All grades of a file follow one rule. |
| `instrument_schema_sha256` | The value of `kd.instrument_schema_digest()` in the installation that ran the searches. |
| `examinee_version` | A name for the software version that ran the searches. |
| `groups` | Every problem group of the file, mapped to `"train"` or `"eval"`. |

A group with the value `"eval"` is withheld from the library, for example to
test the library on that problem. The file must not contain a search of this
group, and the additional header key `group_problems` maps every group to a list
with its single problem key, such as `{"burgers": ["burgers"], "heat": ["heat"]}`.
The library records the names of the withheld groups under `excluded_groups`.

### Searches

| Key | Content |
|---|---|
| `problem_key` | The problem. All data files, noise levels and seeds of one problem have the same key, and support is counted in distinct keys. |
| `group` | A group of the header. Every search of a problem belongs to the same group. |
| `workspace` | Path of the workspace. |
| `producing_workspace` | Absolute path of the workspace when the search ran. If the workspace was moved, a resumed search with another path here stops the build. |
| `run_id` | The `run_id` in the search's line in `tree.jsonl`. |
| `record_hash` | Hash of the search record; `null` for a failed search. |
| `producer` | `"search"`, or `"refinement"` for a refit (see below). |
| `task_kind` | `"pde-evolution"`, `"pde-steady"`, `"tabular-regression"` or `"ode"`. The build leaves out completed SGA-PDE and DISCOVER searches of the kind `"tabular-regression"`. |
| `root_input` | The data given to the agent: `dataset_id`, `file_sha256` and `report`, the result of `kd.preview_report` as a dictionary without the key `name`. |
| `search_report` | The same report for the data that were searched. It differs from the root report if the agent smoothed the data first. |
| `facade_params` | Settings of `kd.Model` that are not part of the record; `{}` for a call that names no registered algorithm. |
| `defaults_applied` | Parameters that the agent did not set and `kd-agent` filled in. |
| `conditions` | The computing conditions, described below. |
| `grade` | The grade, described below; `null` for a failed search. |
| `failure` | Only for a failed search: `code`, `detail` and `search_started`. |
| `wall_seconds` | Time of the search in seconds, or `null`. |

`conditions` has exactly five keys: `device` (`"cpu"` or `"cuda"`),
`blas_threads` (a positive integer), `python_hash_seed` (a nonnegative integer),
`soft_seconds` and `budget_tier`. `soft_seconds` is the time budget of the run
(`--time-budget-minutes`) in seconds. Without a budget it is the time limit of
the search, or `null` if the search had none. `budget_tier` is `"full"` if the
time limit of the search was at least half of the budget, `"short"` if it was
less, and `null` without a budget.

Searches under different conditions form separate entries of the library, and so
do searches with and without a Sketch. An entry from a search with a Sketch
contains that Sketch, including its terms.

`grade` has three keys. `structure` is `true` if the search found exactly the
terms of the reference equation. `max_relative_error` is the largest relative
error of the coefficients, and `heldout_nrmse` the normalized error on held-out
data; both are `null` if they were not measured. The grade describes the
equation returned by the search itself, not an equation that the agent edited or
submitted later.

If the agent refitted the coefficients of a search, `refinements.jsonl` contains
a receipt. The refit is graded on a line of its own, which repeats the line of
the search with `"producer": "refinement"`, the `refinement_id` and `law_sha256`
of the receipt, the grade of the refitted equation and `"wall_seconds": null`.

A search and its continuation from a checkpoint have one line each. The build
counts them as one search, with the grade of the continuation and the
evaluations and times of both. If one of the two failed after it had started,
they never count as a recovered search. Both lines are left out if the
continuation ran to its end and one of these holds: the first search was
killed before KD wrote the `manifest.json` in its `run_dir`, `checkpoints` in
this directory is a link to other storage, or a copy of the workspace lacks its
`checkpoints/manifest.json`.

### Checks

The build compares the hashes and the identity of the data in each line with the
files in the workspace. It takes the other values, such as `task_kind`, the two
reports and `conditions`, as written.

The build stops and writes no library if the header is incomplete, if a line is
empty or not valid JSON, if a line breaks the rules for groups above, if a hash
does not match the files of the workspace, or if these files contradict each
other. Any other fault concerns a single line, and the log names the line and
the reason. The line is then left out or, for example without a valid `grade`,
its search counts as not recovered.

A search that failed after it had started counts as not recovered. A call that
KD refused before the search started has no influence on the recovery rates. If
`kd.Model` rejects its arguments again during the build, for example an
algorithm or parameter name that does not exist, the library lists the call so
that later runs can avoid it. The log counts the other refused calls.
