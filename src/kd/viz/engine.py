"""VizEngine: orchestration layer for rendering experiment visualizations."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import torch
from matplotlib.animation import PillowWriter

from kd.core.equation import (
    DEFAULT_LHS_LABEL,
    Evolution,
    Form,
    render_lhs_label,
)
from kd.core.oom import is_cpu_alloc_failure
from kd.data.schema import DataTopology
from kd.viz.axes import FULL_FIGURE
from kd.viz.extension import HomogeneousVizExtension, VizExtension
from kd.viz.integration_assembly import build_integration_result
from kd.viz.plots.animation import plot_field_animation
from kd.viz.plots.coefficient import coefficient_bar_figsize, plot_coefficient_bar
from kd.viz.plots.comparison import (
    plot_score_bar,
    plot_summary_table,
    render_overlaid_convergence,
    summary_table_figsize,
)
from kd.viz.plots.convergence import has_one_score, plot_convergence
from kd.viz.plots.equation import plot_equation
from kd.viz.plots.equation_tree import plot_equation_tree
from kd.viz.plots.error_heatmap import plot_error_heatmap
from kd.viz.plots.field import plot_field_comparison
from kd.viz.plots.pareto_table import pareto_table_figsize, plot_pareto_table
from kd.viz.plots.parity import plot_parity
from kd.viz.plots.pde_residual import plot_pde_residual_field
from kd.viz.plots.residual import plot_residual
from kd.viz.plots.search_trajectory import (
    plot_search_score_distribution,
    plot_term_presence,
)
from kd.viz.plots.time_slices import plot_time_slices
from kd.viz.report import (
    FigureSpec,
    ReportResult,
    _figure_title_from_path,
    _universal_figure_spec,
    generate_report,
)
from kd.viz.style import DPI, FIGSIZE_SINGLE, style_context

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from kd.core.integrator import IntegrationResult
    from kd.data.schema import PDEDataset
    from kd.search.result import ExperimentResult


    _FigSize = tuple[float, float] | Callable[[ExperimentResult], tuple[float, float]]

logger = logging.getLogger(__name__)

_DEFAULT_DPI = DPI
_SVG_FORMAT = "svg"
_UNIVERSAL_FIGSIZE = FIGSIZE_SINGLE
_COMPARISON_FIGSIZE = FIGSIZE_SINGLE
_PLUGIN_FIGSIZE = FIGSIZE_SINGLE

_EQUATION_FIGSIZE = (FIGSIZE_SINGLE[0], 1.8)

_TABLE_FIGURES = frozenset({"pareto_front_table", "comparison_summary"})








_AUTOGRAD_DOMAIN_NOTE = (
    "Domain note: this run fitted derivatives in an autograd / NN-smoothed "
    "domain. Forward time integration necessarily applies "
    "finite-difference spatial derivatives to the evolved states (the same "
    "finite-difference stencils as the data pipeline; no autograd surrogate exists for "
    "integrator states). Integrating autograd-fitted coefficients with "
    "finite-difference derivatives is an inherent approximation of this plot: "
    "final_eval (fit quality in the autograd domain) and field-comparison "
    "metrics (physical recovery in the finite-difference domain) measure "
    "different things and may disagree on noisy data. This is expected, not a "
    "discovery error."
)





_INTEGRATION_DEGRADED_NOTE = (
    "Integration-dependent plots (field comparison, time slices, error "
    "heatmap) are rendered in degraded form; other plots and metrics are "
    "unaffected."
)



_TIME_ORDER_NOTE = (
    "KD integrates equations of first order in time. The left side of this "
    "equation is {lhs}, so the report has no field comparison, time slices or "
    "error heatmap."
)


_REPORT_SECONDS = 60.0
_INTEGRATION_TIMEOUT_NOTE = (
    "The time integration of the equation did not finish within the "
    f"{_REPORT_SECONDS:g} s that a report allows for it."
)






_NO_DATASET_NOTE = (
    "no dataset provided: dataset-dependent plots skipped (field comparison, "
    "PDE residual field, time slices, error heatmap) and "
    "the residual panel has no spatial layout (1-D panels only, no grid "
    "inference)"
)
_NO_ALGORITHM_NOTE = "no algorithm provided: plugin and form-specific plots skipped"




_ANIMATION_TOPOLOGY_NOTE = (
    "field animation requires a 2D-spatial+time dataset; skipping field_animation.gif"
)


def _scatter_aware_field_shape(
    dataset: Any,
) -> tuple[tuple[int, ...] | None, bool]:
    """Resolve ``(field_shape, no_grid)`` for the residual-panel plots.

    Single source for ``render_all``'s residual path and
    ``_render_pde_residual``:
    Anything whose topology is not explicitly GRID has no grid. In particular,
    SCATTERED carries point coordinates, TABULAR carries row columns, and a
    missing dataset proves no spatial shape. Treat every non-GRID input as
    shapeless (``field_shape=None``) and forbid the square-shape guess
    (callers pass ``infer_grid=not no_grid``) so the panels degrade to a
    DISCLOSED fallback ("No spatial data" / 1D line panels) rather than
    fabricating a square heatmap from a coincidentally-square residual count.
    """

    no_grid = getattr(dataset, "topology", None) is not DataTopology.GRID
    try:
        field_shape = None if no_grid else dataset.get_shape()
    except (ValueError, AttributeError):
        field_shape = None
    return field_shape, no_grid


def _new_axes(name: str, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    """The figure and axes the engine hands a Tier-1 plot called ``name``."""
    fig = plt.figure(figsize=figsize, dpi=_DEFAULT_DPI)
    if name in _TABLE_FIGURES:
        return fig, fig.add_axes(FULL_FIGURE)
    return fig, fig.add_subplot()


def _drop_card_heading(fig: Figure, heading: str) -> None:
    """Keep a single-panel figure from repeating its report card heading.

    The report prints ``heading`` above the figure, so a title line that
    starts with it loses those words: a line that says nothing else is
    removed, and a disclosure after it stays (``Error Heatmap (DIVERGED at
    t=0.3)`` becomes ``DIVERGED at t=0.3``). Multi-panel figures keep their
    panel titles, which name the panels rather than the figure.
    """
    panels = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    if len(panels) != 1:
        return
    title = panels[0].title
    lines = [_without_heading(line, heading) for line in title.get_text().split("\n")]
    title.set_text("\n".join(line for line in lines if line))


def _without_heading(line: str, heading: str) -> str:
    """``line`` minus a leading ``heading`` (case-insensitive) and its brackets."""
    if not line.casefold().startswith(heading.casefold()):
        return line
    rest = line[len(heading):].strip()
    if rest.startswith("(") and rest.endswith(")"):
        rest = rest[1:-1].strip()
    return rest[:1].upper() + rest[1:]


class VizEngine:
    """Orchestrates rendering of universal, plugin, and comparison plots.

    The engine creates figures, applies styling, delegates to individual
    plot functions, saves output, and closes figures to avoid resource
    leaks. After rendering plots it generates an HTML report with
    inline SVG figures and equations typeset as inline SVG by Matplotlib
    mathtext, which MathJax from a public CDN replaces with its own
    typesetting when the page is online.

    Args:
        output_dir: Directory for rendered output. Created if missing.
        style: Extra matplotlib rcParams merged on top of DEFAULT_STYLE.
    """

    def __init__(
        self,
        output_dir: Path,
        style: dict[str, Any] | None = None,
    ) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._style = dict(style) if style else {}






        with style_context(self._style):
            pass





    def render_all(
        self,
        result: ExperimentResult,
        *,
        algorithm: Any | None = None,
        dataset: Any | None = None,
        animate: bool = False,
        include_ground_truth: bool = True,
    ) -> ReportResult:
        """Render universal plots, plugin plots, and HTML report.

        Args:
            result: Completed experiment result.
            algorithm: If it implements VizExtension, plugin plots
                are rendered with per-plot error isolation.
            dataset: If provided (PDEDataset), enables field comparison
                (u-field True/Predicted/Residual) and PDE residual field.
            animate: When True, render a 2D field animation GIF for
                2D-spatial+time datasets. Defaults to False.
            include_ground_truth: When False, the page omits the dataset's
                reference equation and the term table derived from it; the
                fitted law and the data figures are unchanged. Defaults to
                True.

        Returns:
            ReportResult with generated figure paths, HTML report
            path, and warnings. Omitting ``dataset`` / ``algorithm``
            (or requesting ``animate`` on non-2D data) skips the
            corresponding figure families; each skip is disclosed in
            ``report.warnings`` rather than silently shrinking the
            figure set. A time integration still running 60 s after the
            start of the report is stopped, and its figures say so. An
            equation of higher order in time has no figure of an integrated
            field, which one warning explains.
        """
        deadline = time.monotonic() + _REPORT_SECONDS


        field_shape, no_grid = _scatter_aware_field_shape(dataset)

        report = self.render_universal(
            result, field_shape=field_shape, infer_grid=not no_grid, dataset=dataset
        )






        tabular = getattr(dataset, "topology", None) is DataTopology.TABULAR
        if not tabular or result.equation is not None:
            path, warnings = self._render_one(
                "coefficient_bar",
                partial(plot_coefficient_bar, dataset=dataset),
                result,
                figsize=partial(coefficient_bar_figsize, dataset=dataset),
            )
            if path is not None:
                report.figures.append(path)
            self._merge_warnings(report, warnings)



        if tabular:
            notes = ["tabular data: field-grid plots skipped (no grid topology)"]
            if animate:
                notes.append(_ANIMATION_TOPOLOGY_NOTE)
            self._merge_warnings(report, notes)
        elif dataset is not None:
            self._render_field_comparison(
                result, dataset, report, deadline=deadline, animate=animate
            )
        else:
            notes = [_NO_DATASET_NOTE]
            if animate:
                notes.append(_ANIMATION_TOPOLOGY_NOTE)
            self._merge_warnings(report, notes)


        universal_figures = [_universal_figure_spec(path) for path in report.figures]

        if algorithm is None:
            self._merge_warnings(report, [_NO_ALGORITHM_NOTE])



        homogeneous_specs = self._render_homogeneous_plots(result, algorithm, report)


        plugin_specs = homogeneous_specs + self._render_plugin_plots(algorithm, report)



        html_path = self._output_dir / "report.html"
        generate_report(
            result,
            universal_figures,
            html_path,
            plugin_figures=plugin_specs,
            warnings=report.warnings,
            ground_truth=(
                getattr(dataset, "ground_truth", None) if include_ground_truth else None
            ),
        )
        report.report = html_path

        return report

    def render_universal(
        self,
        result: ExperimentResult,
        *,
        field_shape: tuple[int, ...] | None = None,
        infer_grid: bool = True,
        dataset: PDEDataset | None = None,
    ) -> ReportResult:
        """Render universal plots from an ExperimentResult.

        Tier 1 (engine creates fig+ax): convergence, parity, equation.
        Tier 2 (plot creates its own figure): residual (histogram + heatmap)
        and recorded search trajectory (term presence + native score distribution).

        ``coefficient_bar`` (which needs no dataset) and the field-comparison
        Tier 2 plots (which do) are handled by ``render_all``.

        Args:
            result: Completed experiment result.
            field_shape: Optional field shape (e.g., ``(nx, nt)``) used to
                reshape 1D residuals into a 2D heatmap. When omitted the
                spatial-residual panel falls back to a square-shape guess
                and shows "No spatial data" if that fails.
            infer_grid: When ``field_shape`` is omitted, whether to allow the
                square-shape guess. ``False`` (set by ``render_all`` for
                SCATTERED data) forces "No spatial data" instead of a
                fabricated grid.
            dataset: The data of the run, for the equation tree.

        Returns:
            ReportResult with generated figure paths and warnings.
        """
        report = ReportResult()


        tier1_specs: list[tuple[str, Any, _FigSize]] = [
            ("parity", plot_parity, _UNIVERSAL_FIGSIZE),
            ("equation", plot_equation, _EQUATION_FIGSIZE),
            (
                "equation_tree",
                partial(plot_equation_tree, dataset=dataset),
                _UNIVERSAL_FIGSIZE,
            ),
        ]
        if result.has_pareto_front():
            tier1_specs.append(
                ("pareto_front_table", plot_pareto_table, pareto_table_figsize)
            )

        if not has_one_score(result):
            self._render_tier1(
                [("convergence", plot_convergence, _UNIVERSAL_FIGSIZE)], result, report
            )
        if result.has_search_trajectory():
            self._render_search_trajectory(result, report)
        self._render_tier1(tier1_specs, result, report)


        path, warnings = self._render_tier2(
            "residual",
            plot_residual,
            result=result,
            field_shape=field_shape,
            infer_grid=infer_grid,
        )
        if path is not None:
            report.figures.append(path)
        self._merge_warnings(report, warnings)

        return report

    def _render_tier1(
        self,
        specs: list[tuple[str, Any, _FigSize]],
        result: ExperimentResult,
        report: ReportResult,
    ) -> None:
        """Render each ``(name, plot function, figure size)`` into ``report``."""
        for name, plot_fn, figsize in specs:
            path, warnings = self._render_one(name, plot_fn, result, figsize=figsize)
            if path is not None:
                report.figures.append(path)
            self._merge_warnings(report, warnings)

    def _render_search_trajectory(
        self, result: ExperimentResult, report: ReportResult
    ) -> None:
        """Render recorded history without a live plugin or checkpoint payload."""
        for name, plot in [
            ("term_presence", plot_term_presence),
            ("search_score_distribution", plot_search_score_distribution),
        ]:
            path, warnings = self._render_tier2(name, plot, result=result)
            if path is not None:
                report.figures.append(path)
            self._merge_warnings(report, warnings)

    def render_comparison(
        self,
        results: list[ExperimentResult],
        *,
        labels: list[str] | None = None,
    ) -> ReportResult:
        """Render multi-run comparison plots.

        Generates:
        - Overlaid convergence curves
        - Score bar chart
        - Summary table (expression, metrics, iterations)

        Args:
            results: List of completed experiment results.
            labels: Custom labels for each run. Falls back to
                ``algorithm_name`` from each result.

        Returns:
            ReportResult with generated figure paths and warnings.
        """
        report = ReportResult()


        path, warnings = self._render_comparison_one(
            "comparison_convergence",
            render_overlaid_convergence,
            results,
            labels=labels,
            figsize=_COMPARISON_FIGSIZE,
        )
        if path is not None:
            report.figures.append(path)
        self._merge_warnings(report, warnings)


        path, warnings = self._render_comparison_one(
            "comparison_scores",
            plot_score_bar,
            results,
            labels=labels,
            figsize=_COMPARISON_FIGSIZE,
        )
        if path is not None:
            report.figures.append(path)
        self._merge_warnings(report, warnings)


        path, warnings = self._render_comparison_one(
            "comparison_summary",
            plot_summary_table,
            results,
            labels=labels,
            figsize=summary_table_figsize(len(results)),
        )
        if path is not None:
            report.figures.append(path)
        self._merge_warnings(report, warnings)

        return report





    def _render_homogeneous_plots(
        self,
        result: ExperimentResult,
        algorithm: Any | None,
        report: ReportResult,
    ) -> list[FigureSpec]:
        """Render producer-owned plots only for an explicit HOMOGENEOUS form.

        Returns:
            One ``FigureSpec`` per successfully rendered plot, carrying the
            title and description the producer declared on its ``PlotInfo``.
        """
        if algorithm is None or not isinstance(algorithm, HomogeneousVizExtension):
            return []
        declared = algorithm.list_homogeneous_plots()
        if not declared:


            return []
        equation = result.equation
        if equation is None or equation.form is not Form.HOMOGENEOUS:



            reason = (
                "result carries no equation (invalid run)"
                if equation is None
                else f"equation form is {equation.form.name}, not HOMOGENEOUS"
            )
            self._merge_warnings(
                report,
                [f"Steady-state plots ({len(declared)}) skipped: {reason}"],
            )
            return []

        specs: list[FigureSpec] = []
        for plot_info in declared:
            subplot_kw = (
                {"projection": plot_info.projection}
                if plot_info.projection is not None
                else None
            )


            with style_context(self._style):
                fig, ax = plt.subplots(
                    figsize=_PLUGIN_FIGSIZE,
                    dpi=_DEFAULT_DPI,
                    subplot_kw=subplot_kw,
                )
            try:
                with style_context(self._style):
                    plugin_warnings = algorithm.render_homogeneous_plot(
                        plot_info.name, ax, result
                    )



                if plugin_warnings:
                    self._merge_warnings(report, plugin_warnings)
                path = self._output_dir / (
                    f"homogeneous_{plot_info.name}.{_SVG_FORMAT}"
                )
                _drop_card_heading(fig, plot_info.title)
                fig.savefig(path, format=_SVG_FORMAT, bbox_inches="tight")
                specs.append(
                    FigureSpec(
                        path=path,
                        title=plot_info.title,
                        description=plot_info.description,
                    )
                )
                report.figures.append(path)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                if is_cpu_alloc_failure(exc):
                    raise
                msg = f"Homogeneous plot '{plot_info.name}' failed: {exc}"
                logger.warning(msg)
                report.warnings.append(msg)
            finally:
                plt.close(fig)
        return specs

    def _render_plugin_plots(
        self,
        algorithm: Any | None,
        report: ReportResult,
    ) -> list[FigureSpec]:
        """Render plugin plots if algorithm implements VizExtension.

        Per-plot error isolation: a failing plugin plot does not prevent
        other plots or the report from being generated.

        Returns:
            One ``FigureSpec`` per successfully rendered plugin figure,
            carrying the title and description the plugin declared on its
            ``PlotInfo`` descriptor.
        """
        plugin_specs: list[FigureSpec] = []
        if algorithm is None:
            return plugin_specs




        if not isinstance(algorithm, VizExtension):
            msg = (
                f"Algorithm {type(algorithm).__name__} implements no "
                "VizExtension; 0 plugin plots rendered"
            )
            logger.warning(msg)
            report.warnings.append(msg)
            return plugin_specs
        plot_infos = algorithm.list_plots()
        if not plot_infos:
            msg = (
                f"Algorithm {type(algorithm).__name__} implements VizExtension "
                "but declared zero plots; 0 plugin plots rendered"
            )
            logger.warning(msg)
            report.warnings.append(msg)
            return plugin_specs

        for plot_info in plot_infos:
            if not plot_info.has_data:
                continue



            with style_context(self._style):
                fig, ax = plt.subplots(
                    figsize=_PLUGIN_FIGSIZE,
                    dpi=_DEFAULT_DPI,
                    subplot_kw={"projection": plot_info.projection},
                )
            try:
                with style_context(self._style):
                    plugin_warnings = algorithm.render_plot(plot_info.name, ax)






                if plugin_warnings:
                    self._merge_warnings(report, plugin_warnings)
                path = self._output_dir / f"plugin_{plot_info.name}.{_SVG_FORMAT}"
                _drop_card_heading(fig, plot_info.title)
                fig.savefig(path, format=_SVG_FORMAT, bbox_inches="tight")
                plugin_specs.append(
                    FigureSpec(
                        path=path,
                        title=plot_info.title,
                        description=plot_info.description,
                    )
                )
                report.figures.append(path)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                if is_cpu_alloc_failure(exc):
                    raise
                msg = f"Plugin plot '{plot_info.name}' failed: {exc}"
                logger.warning(msg)
                report.warnings.append(msg)
            finally:
                plt.close(fig)

        return plugin_specs

    def _render_field_comparison(
        self,
        result: ExperimentResult,
        dataset: PDEDataset,
        report: ReportResult,
        *,
        deadline: float,
        animate: bool = False,
    ) -> None:
        """Render field comparison and Tier 2 plots that need dataset."""



        lhs_note = self._maybe_lhs_assumption_note(result, dataset)
        if lhs_note:
            self._merge_warnings(report, [lhs_note])










        if getattr(dataset, "topology", None) == DataTopology.SCATTERED:
            notes = ["scattered data: field-grid plots skipped (no grid topology)"]



            if animate:
                notes.append(_ANIMATION_TOPOLOGY_NOTE)
            self._merge_warnings(report, notes)
            return



        order_note = self._maybe_time_order_note(result)
        if order_note is None:
            integration_result = self._integrate(
                result, dataset, report, deadline=deadline
            )
            self._render_integrated(
                "field_comparison",
                plot_field_comparison,
                dataset,
                integration_result,
                report,
            )
        else:
            from kd.core.integrator import IntegrationResult

            integration_result = IntegrationResult(success=False, warning=order_note)
            self._merge_warnings(report, [order_note])


        if animate:
            path, warnings = self._render_animation(
                dataset=dataset,
                integration_result=integration_result,
            )
            if path is not None:
                report.data_files.append(path)
            self._merge_warnings(report, warnings)


        self._render_pde_residual(result, dataset, report)

        if order_note is None:
            for name, plot_fn in (
                ("time_slices", plot_time_slices),
                ("error_heatmap", plot_error_heatmap),
            ):
                self._render_integrated(
                    name, plot_fn, dataset, integration_result, report
                )

    def _integrate(
        self,
        result: ExperimentResult,
        dataset: PDEDataset,
        report: ReportResult,
        *,
        deadline: float,
    ) -> IntegrationResult:
        """Integrate the equation and put what the reader must know in ``report``."""
        try:
            integration_result, prune_notes = build_integration_result(
                result, dataset, deadline=deadline
            )
        except ValueError as exc:





            from kd.core.integrator import IntegrationResult

            integration_result = IntegrationResult(success=False, warning=str(exc))
            prune_notes = []
        self._merge_warnings(report, prune_notes)

        if integration_result.timed_out:
            integration_result = replace(
                integration_result, warning=_INTEGRATION_TIMEOUT_NOTE
            )





        if not integration_result.success:
            self._merge_warnings(
                report,
                [
                    integration_result.warning or "Integration failed",
                    _INTEGRATION_DEGRADED_NOTE,
                ],
            )





        autograd_note = self._maybe_autograd_domain_note(result)
        if autograd_note:
            self._merge_warnings(report, [autograd_note])
        return integration_result

    def _render_integrated(
        self,
        name: str,
        plot_fn: Any,
        dataset: PDEDataset,
        integration_result: IntegrationResult,
        report: ReportResult,
    ) -> None:
        """Render one Tier 2 plot of the integrated field into ``report``."""
        path, warnings = self._render_tier2(
            name, plot_fn, dataset=dataset, integration_result=integration_result
        )
        if path is not None:
            report.figures.append(path)
        self._merge_warnings(report, warnings)

    @staticmethod
    def _merge_warnings(report: ReportResult, warnings: Iterable[str]) -> None:
        """Append warnings to the report, skipping exact duplicates.

        Several Tier 2 plots consume the same IntegrationResult and each
        forwards its warning — correct for standalone plot calls, but at
        report level a shared failure is a single fact and is reported
        once. Identical strings carry no extra information when repeated.
        """
        for msg in warnings:
            if msg not in report.warnings:
                report.warnings.append(msg)

    @staticmethod
    def _maybe_time_order_note(result: ExperimentResult) -> str | None:
        """Why the integrator does not apply, for an order above one in time."""
        equation = result.equation
        if not isinstance(equation, Evolution) or equation.lhs_spec.order == 1:
            return None
        return _TIME_ORDER_NOTE.format(lhs=render_lhs_label(equation.lhs_spec))

    @staticmethod
    def _maybe_autograd_domain_note(result: ExperimentResult) -> str | None:
        """Return the autograd-domain note, or ``None`` if not applicable.

        The note applies when the result config says the fit searched on
        autograd derivatives (``provider_kind == "autograd"``). The Runner
        records there the source an algorithm declares for itself, so a plugin
        that builds its own autograd provider (SGA under ``use_autograd``,
        DISCOVER under ``pinn``) is covered by the same key.
        """
        if result.config.get("provider_kind") != "autograd":
            return None
        return _AUTOGRAD_DOMAIN_NOTE

    @staticmethod
    def _maybe_lhs_assumption_note(
        result: ExperimentResult, dataset: Any
    ) -> str | None:
        """Return a disclosure note when ``result.lhs_label`` is an assumption.

        Mirrors the no-declaration condition of ``Runner._lhs_label``'s final
        fallback: when neither the algorithm (``final_eval.lhs_name``) nor the
        dataset (``lhs_field``/``lhs_axis``) declared the regression target,
        the label reaching equation and residual panels is the hardcoded
        ``DEFAULT_LHS_LABEL``, and the report must say so.
        The label itself is the first gate: a
        non-default label — a homogeneous result's ``"0"``, a directly
        constructed custom label — cannot be the hardcoded guess this note
        claims it is. Do NOT key this on ``final_eval.form``: that field is a
        transient dispatch signal that does not survive save/load (review
        finding, 2026-08-06).
        """

        if result.lhs_label != DEFAULT_LHS_LABEL:
            return None
        lhs_name = result.final_eval.lhs_name
        if isinstance(lhs_name, str) and lhs_name:
            return None
        lhs_field = getattr(dataset, "lhs_field", "")
        lhs_axis = getattr(dataset, "lhs_axis", "")
        if (
            isinstance(lhs_field, str)
            and lhs_field
            and isinstance(lhs_axis, str)
            and lhs_axis
        ):
            return None
        return (
            f"LHS label {result.lhs_label!r} is a default assumption: neither "
            "the algorithm (final_eval.lhs_name) nor the dataset "
            "(lhs_field/lhs_axis) declared the regression target"
        )

    def _render_pde_residual(
        self,
        result: ExperimentResult,
        dataset: PDEDataset,
        report: ReportResult,
    ) -> None:
        """Render PDE residual field (u_t actual vs predicted)."""



        field_shape, no_grid = _scatter_aware_field_shape(dataset)

        path, warnings = self._render_tier2(
            "pde_residual_field",
            plot_pde_residual_field,
            result=result,
            field_shape=field_shape,
            dataset=dataset,
            infer_grid=not no_grid,
        )
        if path is not None:
            report.figures.append(path)
        self._merge_warnings(report, warnings)

    def _render_tier2(
        self,
        name: str,
        plot_fn: Any,
        **kwargs: Any,
    ) -> tuple[Path | None, list[str]]:
        """Render a Tier 2 plot (creates its own Figure).

        Returns:
            Tuple of (saved file path or None on error, warnings).
        """
        figs_before = set(plt.get_fignums())
        fig = None
        try:
            fig, warnings = plot_fn(**kwargs, style=self._style)
            path = self._output_dir / f"{name}.{_SVG_FORMAT}"
            _drop_card_heading(fig, _figure_title_from_path(path))
            fig.savefig(
                path,
                format=_SVG_FORMAT,
                bbox_inches="tight",
                dpi=_DEFAULT_DPI,
            )
            return path, warnings
        except Exception as exc:

            for num in set(plt.get_fignums()) - figs_before:
                plt.close(num)
            msg = f"Plot '{name}' failed: {exc}"
            logger.warning(msg)
            return None, [msg]
        finally:
            if fig is not None:
                plt.close(fig)

    def _render_animation(
        self,
        *,
        dataset: PDEDataset,
        integration_result: IntegrationResult,
    ) -> tuple[Path | None, list[str]]:
        """Render the optional 2D field animation GIF."""
        if not self._can_render_animation(dataset):
            logger.warning(_ANIMATION_TOPOLOGY_NOTE)
            return None, [_ANIMATION_TOPOLOGY_NOTE]
        if not PillowWriter.isAvailable():
            msg = "PillowWriter unavailable; skipping field_animation.gif"
            logger.warning(msg)
            return None, [msg]

        figs_before = set(plt.get_fignums())
        animation = None
        try:
            animation, warnings = plot_field_animation(
                dataset,
                integration_result,
                style=self._style,
            )
            if animation is None:
                return None, warnings
            path = self._output_dir / "field_animation.gif"
            writer = PillowWriter(fps=8)
            animation.save(path, writer=writer)
            return path, warnings
        except Exception as exc:
            for num in set(plt.get_fignums()) - figs_before:
                plt.close(num)
            msg = f"Animation 'field_animation' failed: {exc}"
            logger.warning(msg)
            return None, [msg]
        finally:
            if animation is not None:
                fig = getattr(animation, "_fig", None)
                if fig is not None:
                    plt.close(fig)

    @staticmethod
    def _can_render_animation(dataset: PDEDataset) -> bool:
        """Return True for 2D-spatial+time datasets."""
        return (
            dataset.axis_order is not None
            and dataset.lhs_axis in dataset.axis_order
            and len(dataset.spatial_axes) == 2
        )

    def _render_one(
        self,
        name: str,
        plot_fn: Any,
        result: ExperimentResult,
        *,
        figsize: _FigSize = _UNIVERSAL_FIGSIZE,
    ) -> tuple[Path | None, list[str]]:
        """Create figure, apply style, call plot_fn, save, close.

        Per-plot error isolation: a failing plot does not prevent other
        plots or the report from being generated. A size that depends on the
        result is given as a function of it, so its errors are isolated too.

        The Axes is created INSIDE the style context: axis/tick label sizes
        fix at Axes creation, so a figure born outside the context keeps
        default sizes no matter what the plot function later applies
        (023-D3 revision). The engine's context exits before ``plot_fn``
        runs; the fn then applies the SAME merged rcParams itself via its
        ``style=`` parameter (sequential, not nested — the param exists so
        direct engine-less callers get styled artists too).

        Returns:
            Tuple of (saved file path or None on error, warnings).
        """
        with style_context(self._style):
            fig, ax = _new_axes(
                name, _UNIVERSAL_FIGSIZE if callable(figsize) else figsize
            )
        try:
            if callable(figsize):
                fig.set_size_inches(figsize(result))
            warnings = plot_fn(result, ax, style=self._style)
            path = self._output_dir / f"{name}.{_SVG_FORMAT}"
            _drop_card_heading(fig, _figure_title_from_path(path))
            fig.savefig(path, format=_SVG_FORMAT, bbox_inches="tight")
        except Exception as exc:
            msg = f"Universal plot '{name}' failed: {exc}"
            logger.warning(msg)
            return None, [msg]
        finally:
            plt.close(fig)

        return path, warnings

    def _render_comparison_one(
        self,
        name: str,
        plot_fn: Any,
        results: list[ExperimentResult],
        *,
        labels: list[str] | None = None,
        figsize: tuple[float, float] = _COMPARISON_FIGSIZE,
    ) -> tuple[Path | None, list[str]]:
        """Create figure, apply style, call comparison plot_fn, save, close.

        Per-plot error isolation: a failing comparison plot does not
        prevent other comparison plots from being generated.

        Axes creation and style plumbing follow ``_render_one`` (023-D3
        revision): figure born inside the style context, plot fn re-wraps
        with the same ``style=`` for direct callers.

        Returns:
            Tuple of (saved file path or None on error, warnings).
        """
        with style_context(self._style):
            fig, ax = _new_axes(name, figsize)
        try:
            warnings = plot_fn(results, ax, labels=labels, style=self._style)
            path = self._output_dir / f"{name}.{_SVG_FORMAT}"
            fig.savefig(path, format=_SVG_FORMAT, bbox_inches="tight")
        except Exception as exc:
            msg = f"Comparison plot '{name}' failed: {exc}"
            logger.warning(msg)
            return None, [msg]
        finally:
            plt.close(fig)

        return path, warnings
