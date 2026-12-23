
from __future__ import annotations

import base64
import html
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import sympy
from jinja2 import Environment, FileSystemLoader

from kd.core.expr.sympy_bridge import expression_text, to_latex
from kd.core.jsonsafe import JSON_INDENT_SPACES
from kd.data.denoising import DENOISE_CONFIG_KEY
from kd.data.trajectory_regression import PROJECTION_PREFIX
from kd.viz._math_svg import MathTypesetError, math_svg
from kd.viz._result_data import _coefficients_word, _equation_lhs, _sketch_fit_note
from kd.viz.equation_display import (
    STRUCTURE_ONLY_NOTE,
    EquationDisplay,
    expression_display,
    latex_display,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from kd.search.result import ExperimentResult

logger = logging.getLogger(__name__)

_TEMPLATES_DIR = Path(__file__).parent / "templates"


_FIGURE_DESCRIPTIONS = {
    "convergence": "The best score reached after each iteration of the search.",
    "term_presence": (
        "The terms in the best equations of each iteration. A row is a term, a "
        "column is an iteration, and a filled cell means that at least one of "
        "those equations contains the term. Gray columns had no valid equation."
    ),
    "search_score_distribution": (
        "The scores of the best equations of each iteration: their median, middle "
        "half and full range. Only the best equations are counted, not all "
        "candidates of the iteration."
    ),
    "parity": (
        "Predicted against observed values of the left-hand side. Points on the "
        "diagonal agree exactly."
    ),
    "equation": "The discovered equation with its fitted coefficients.",
    "equation_tree": (
        "The operators and derivatives that make up the discovered equation."
    ),
    "coefficient_bar": "The fitted coefficients with their sign and size.",
    "residual": (
        "Predicted minus observed values of the left-hand side: how often each "
        "size occurs, and where on the grid it occurs."
    ),
    "field_comparison": (
        "The observed field, the field obtained by integrating the discovered "
        "equation from the first observed time, and their difference."
    ),
    "pde_residual_field": (
        "The left-hand side computed from the data, the right-hand side of the "
        "discovered equation, and their difference. Nothing is integrated here."
    ),
    "time_slices": (
        "Observed and integrated field at a few times; dashed lines are the "
        "integrated equation."
    ),
    "error_heatmap": ("Integrated minus observed field over space and time."),
    "pareto_front_table": (
        "The best equation found at each complexity, with its loss. With a scale, "
        "the equation is that number times the expression. A list of terms stands "
        "for their sum, with coefficients that are fitted afterwards and are not "
        "listed; the same terms found at several complexities are one row, at the "
        "lowest."
    ),
}


_ACRONYMS = {"Pde": "PDE", "Nmse": "NMSE", "Llm": "LLM", "Rms": "RMS"}


_HEADINGS = {"coefficient_bar": "Coefficients", "pareto_front_table": "Pareto Front"}


@dataclass
class ReportResult:

    figures: list[Path] = field(default_factory=list)
    data_files: list[Path] = field(default_factory=list)
    report: Path | None = None
    warnings: list[str] = field(default_factory=list)

    def _repr_html_(self) -> str:
        if self.report is None:
            items = "".join(
                f"<li><code>{html.escape(str(p))}</code></li>" for p in self.figures
            )
            return f"<p>Figures rendered, no report page:</p><ul>{items}</ul>"
        page = html.escape(self.report.read_text(encoding="utf-8"), quote=True)
        frame_style = "width:100%;height:820px;border:0"
        return (
            f'<iframe srcdoc="{page}" style="{frame_style}"></iframe>'
            f"<p>Report: <code>{html.escape(str(self.report))}</code></p>"
        )


@dataclass(frozen=True)
class FigureSpec:

    path: Path
    title: str | None = None
    description: str | None = None


def _universal_figure_spec(path: Path) -> FigureSpec:
    return FigureSpec(path, description=_FIGURE_DESCRIPTIONS.get(path.stem))


@dataclass
class _FigureEntry:

    title: str
    data_uri: str
    description: str = ""


def _figure_title_from_path(path: Path) -> str:
    if path.stem in _HEADINGS:
        return _HEADINGS[path.stem]
    words = path.stem.replace("_", " ").replace("-", " ").title().split(" ")
    return " ".join(_ACRONYMS.get(word, word) for word in words)


def _build_figure_entries(
    figures: Sequence[Path | FigureSpec],
) -> list[_FigureEntry]:
    entries: list[_FigureEntry] = []
    for figure in figures:
        spec = figure if isinstance(figure, FigureSpec) else FigureSpec(path=figure)
        data_uri = _encode_figure(spec.path)
        if data_uri is None:
            continue
        entries.append(
            _FigureEntry(
                title=spec.title or _figure_title_from_path(spec.path),
                data_uri=data_uri,
                description=spec.description or "",
            )
        )
    return entries


def _encode_figure(path: Path) -> str | None:
    if not path.exists():
        logger.warning("Figure file not found: %s", path)
        return None

    suffix = path.suffix.lower()
    raw = path.read_bytes()

    if suffix == ".svg":
        mime = "image/svg+xml"
    elif suffix == ".png":
        mime = "image/png"
    else:
        mime = "application/octet-stream"

    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _build_json_summary(result: ExperimentResult) -> str:
    data = result.to_dict()

    for key in ("actual", "predicted"):
        if key in data:
            arr = data[key]
            if isinstance(arr, list) and len(arr) > 20:
                data[key] = f"[{len(arr)} elements]"

    final_eval = data.get("final_eval")
    if isinstance(final_eval, dict):
        for key in ("residuals", "coefficients"):
            arr = final_eval.get(key)
            if isinstance(arr, list) and len(arr) > 20:
                final_eval[key] = f"[{len(arr)} elements]"
    return json.dumps(data, indent=JSON_INDENT_SPACES, default=str)


def _display_algorithm(result: ExperimentResult) -> str:
    return str(result.config.get("algorithm") or result.algorithm_name)


def _best_expression_display(result: ExperimentResult) -> EquationDisplay:
    return latex_display(result, label=_display_algorithm(result))



_PROVIDER_WORDS = {
    "finite_diff": "finite differences",
    "autograd": "autograd derivatives",
}


@dataclass(frozen=True)
class _MathText:

    text: str
    tex: str | None
    svg: str | None = None


def _math_text(text: str, tex: str | None) -> _MathText:
    if tex is None:
        return _MathText(text, None)
    try:
        return _MathText(text, tex, svg=math_svg(tex))
    except MathTypesetError as exc:
        logger.debug("Equation shown as plain text offline (%s): %s", exc, tex)
        return _MathText(text, tex)


@dataclass(frozen=True)
class _TermRow:

    term: _MathText
    published: str
    truth: str


def _dataset_title(result: ExperimentResult) -> str:
    if result.dataset_name.startswith(PROJECTION_PREFIX):
        return f"trajectory data for {result.lhs_label}"
    return result.dataset_name


def _run_sentence(result: ExperimentResult) -> str:
    parts = [f"{_display_algorithm(result)} on {_dataset_title(result)}"]
    seed = result.config.get("seed")
    if seed is not None:
        parts.append(f"seed {seed}")

    if result.iterations != 1:
        parts.append(f"{result.iterations} iterations")
    if result.early_stopped:
        parts.append("stopped early")
    provider = _PROVIDER_WORDS.get(str(result.config.get("provider_kind")))
    if provider is not None:
        parts.append(provider)
    sentence = ", ".join(parts) + "."
    denoised = result.config.get(DENOISE_CONFIG_KEY)
    if denoised is None:
        return sentence
    removed = " and ".join(
        f"{100 * field['noise_level']:.2g}% noise from {name}"
        for name, field in denoised["fields"].items()
    )
    return (
        f"{sentence} KD removed {removed} before the search; the scores and "
        "figures on this page refer to the denoised data."
    )


def _law_text(result: ExperimentResult, display: EquationDisplay) -> _MathText:
    from kd.viz.plots._comparison_cells import _fitted_formatted

    if not display.is_math:
        return _MathText(display.text, None)
    if display.note == STRUCTURE_ONLY_NOTE:
        return _math_text(expression_display(result.best_expression).text, display.text)
    formatted = _fitted_formatted(result)
    assert formatted is not None
    return _math_text(
        f"{formatted.lhs} = {expression_text(formatted.rhs)}", display.text
    )


def _truth_text(truth: str, target: str) -> _MathText:
    from kd.viz.plots.equation_card import solved_for

    display = expression_display(truth, sig_figs=0)
    if display.degraded:
        return _MathText(truth, None)
    if truth.count("=") == 1 and truth.split("=")[0].strip() != target:
        solved = solved_for(truth, target)
        if solved is not None:
            return _math_text(
                f"{target} = {expression_text(solved)}",
                f"{to_latex(target)} = {sympy.latex(solved)}",
            )
    tex = " = ".join(to_latex(part.strip()) for part in truth.split("=", 1))
    return _math_text(display.text, tex)


def _term_rows(
    result: ExperimentResult, truth: str | None
) -> tuple[list[_TermRow], list[str]]:
    from kd.viz.plots.equation_card import _truth_comparison

    rows, normalization, notes = _truth_comparison(result, truth)
    if normalization is not None:
        notes = [*notes, normalization]
    return [
        _TermRow(
            term=_math_text(expression_display(key).text, to_latex(key)),
            published=f"{published:.6g}",
            truth=f"{expected:.6g}",
        )
        for key, published, expected in rows
    ], notes


def _display_config(value: Any, *, key: str = "") -> Any:
    if isinstance(value, dict):
        return {name: _display_config(item, key=name) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_display_config(item, key=key) for item in value]
    if isinstance(value, str) and key in {"library", "terms", "term_ir", "expression"}:
        display = expression_display(value)
        return (
            display.text if display.note is None else f"{display.text} ({display.note})"
        )
    return value


def generate_report(
    result: ExperimentResult,
    figures: Sequence[Path | FigureSpec],
    output_path: Path,
    *,
    plugin_figures: Sequence[Path | FigureSpec] | None = None,
    warnings: list[str] | None = None,
    ground_truth: str | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)






    json_summary = _build_json_summary(result)
    expression = _best_expression_display(result)
    term_rows, term_notes = _term_rows(result, ground_truth)

    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=True,
    )
    template = env.get_template("report.html")
    config = _display_config(result.config)

    html = template.render(
        dataset_title=_dataset_title(result),
        dataset_name=result.dataset_name,
        algorithm_name=_display_algorithm(result),
        run_sentence=_run_sentence(result),



        law=_law_text(result, expression),
        law_note=expression.note,
        truth=(
            None
            if ground_truth is None
            else _truth_text(ground_truth, _equation_lhs(result))
        ),
        term_rows=term_rows,
        coefficients_word=_coefficients_word(result),
        term_notes=term_notes,
        best_score=f"{result.best_score:.6g}",


        score_label=result.score_kind,
        lhs_label=result.lhs_label,
        r2=f"{result.final_eval.r2:.6f}",
        nmse=f"{result.final_eval.nmse:.4g}",
        fit_note=_sketch_fit_note(result),
        iterations=result.iterations,
        early_stopped=result.early_stopped,
        config=config,
        figures=_build_figure_entries(figures),
        plugin_figures=_build_figure_entries(plugin_figures or []),
        warnings=warnings or [],
        json_summary=json_summary,
    )

    output_path.write_text(html, encoding="utf-8")
    logger.debug("Generated HTML report at %s", output_path)
    return output_path
