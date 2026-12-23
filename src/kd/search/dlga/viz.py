
from __future__ import annotations

from kd.search.surrogate_log import (
    SURROGATE_BEST_EPOCH_KEY,
    SURROGATE_EPOCH_KEY,
    SURROGATE_TRAIN_LOSS_KEY,
    SURROGATE_VAL_LOSS_KEY,
)
from kd.viz.plugin_panels import (
    SURROGATE_CAPTION,
    PanelSet,
    SeriesPanel,
    SurrogateCurvePanel,
)










GEN_BEST_FITNESS_KEY = "gen_best_fitness"
GEN_MEAN_FITNESS_KEY = "gen_mean_fitness"
GEN_BEST_NMSE_KEY = "gen_best_nmse"
N_VALID_KEY = "n_valid"
N_UNIQUE_KEY = "n_unique"
GEN_MEAN_COMPLEXITY_KEY = "gen_mean_complexity"
LHS_UT_KEY = "lhs_ut"
LHS_UTT_KEY = "lhs_utt"
LOGGED_METRICS: tuple[str, ...] = (
    GEN_BEST_FITNESS_KEY,
    GEN_MEAN_FITNESS_KEY,
    GEN_BEST_NMSE_KEY,
    N_VALID_KEY,
    N_UNIQUE_KEY,
    GEN_MEAN_COMPLEXITY_KEY,
    LHS_UT_KEY,
    LHS_UTT_KEY,
)


_X_LABEL = "Generation"












_PANELS = PanelSet(
    (
        SeriesPanel(
            name="fitness_spread",
            title="Fitness Spread",
            description=(
                "Average fitness of the valid equations in each generation: the "
                "fitting error plus a penalty on the length of the equation, lower "
                "is better. The axis is logarithmic because a few poor equations "
                "can raise the average by orders of magnitude. The convergence "
                "figure shows the best fitness. A gap marks a generation whose "
                "average is not finite."
            ),
            metric=GEN_MEAN_FITNESS_KEY,
            x_label=_X_LABEL,
            ylabel="mean fitness",
            log_y=True,
        ),
        SeriesPanel(
            name="population_diversity",
            title="Population Diversity",
            description=(
                "Number of different equations in the population of each "
                "generation. A falling number means that the population is filling "
                "with copies of the same equations."
            ),
            metric=N_UNIQUE_KEY,
            x_label=_X_LABEL,
            ylabel="different equations",
            count_axis=True,
        ),
        SeriesPanel(
            name="complexity_evolution",
            title="Complexity Evolution",
            description=(
                "Average number of terms in the fitted equations of each "
                "generation. It counts whole terms, while the length penalty in "
                "the fitness also counts the factors inside a term. A gap marks a "
                "generation in which no equation could be fitted."
            ),
            metric=GEN_MEAN_COMPLEXITY_KEY,
            x_label=_X_LABEL,
            ylabel="mean number of terms",
        ),
        SurrogateCurvePanel(
            name="surrogate_training",
            title="Surrogate Training Curve",
            description=SURROGATE_CAPTION,
            epoch_key=SURROGATE_EPOCH_KEY,
            train_key=SURROGATE_TRAIN_LOSS_KEY,
            val_key=SURROGATE_VAL_LOSS_KEY,
            best_epoch_key=SURROGATE_BEST_EPOCH_KEY,
        ),
    )
)

list_plot_infos = _PANELS.list_plot_infos
render = _PANELS.render
get_data = _PANELS.get_data

__all__ = [
    "GEN_BEST_FITNESS_KEY",
    "GEN_BEST_NMSE_KEY",
    "GEN_MEAN_COMPLEXITY_KEY",
    "GEN_MEAN_FITNESS_KEY",
    "LHS_UTT_KEY",
    "LHS_UT_KEY",
    "LOGGED_METRICS",
    "N_UNIQUE_KEY",
    "N_VALID_KEY",
    "get_data",
    "list_plot_infos",
    "render",
]
