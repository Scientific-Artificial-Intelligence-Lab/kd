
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
















GEN_BEST_AIC_KEY = "gen_best_aic"
GEN_MEAN_AIC_KEY = "gen_mean_aic"
GEN_BEST_NMSE_KEY = "gen_best_nmse"
N_VALID_KEY = "n_valid"
N_UNIQUE_KEY = "n_unique"
GEN_MEAN_COMPLEXITY_KEY = "gen_mean_complexity"




POP_MEAN_AIC_KEY = "pop_mean_aic"






REPEAT_CROSS_KEY = "repeat_cross"
REPEAT_CHANGE_KEY = "repeat_change"
LOGGED_METRICS: tuple[str, ...] = (
    GEN_BEST_AIC_KEY,
    GEN_MEAN_AIC_KEY,
    GEN_BEST_NMSE_KEY,
    N_VALID_KEY,
    N_UNIQUE_KEY,
    GEN_MEAN_COMPLEXITY_KEY,
    POP_MEAN_AIC_KEY,
    REPEAT_CROSS_KEY,
    REPEAT_CHANGE_KEY,
)





BEST_AIC_KEY = "best_aic"


_X_LABEL = "Generation"








_PANELS = PanelSet(
    (
        SeriesPanel(
            name="population_diversity",
            title="Offspring Diversity",
            description=(
                "Number of different equations among the new candidates of each "
                "generation, those that could not be fitted included. A falling "
                "number means that the search proposes fewer new equations. It "
                "counts the new candidates rather than the population, so it can "
                "exceed the population size."
            ),
            metric=N_UNIQUE_KEY,
            x_label=_X_LABEL,
            ylabel="different candidates",
            count_axis=True,
        ),
        SeriesPanel(
            name="complexity_evolution",
            title="Complexity Evolution",
            description=(
                "Average number of terms in the fitted equations of each "
                "generation's new candidates, counted after the sparse regression "
                "removed terms. A gap marks a generation in which no candidate "
                "could be fitted."
            ),
            metric=GEN_MEAN_COMPLEXITY_KEY,
            x_label=_X_LABEL,
            ylabel="mean number of terms",
        ),
        SeriesPanel(
            name="fitness_spread",
            title="Fitness Spread",
            description=(
                "Average AIC of the population kept after each generation (lower "
                "is better). The convergence figure shows the best AIC; the "
                "distance between the two is how far the population is behind its "
                "best equation. A gap marks a generation in which no equation had "
                "a finite score."
            ),
            metric=POP_MEAN_AIC_KEY,
            x_label=_X_LABEL,
            ylabel="mean AIC of the population",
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
    "BEST_AIC_KEY",
    "GEN_BEST_AIC_KEY",
    "GEN_BEST_NMSE_KEY",
    "GEN_MEAN_AIC_KEY",
    "GEN_MEAN_COMPLEXITY_KEY",
    "LOGGED_METRICS",
    "N_UNIQUE_KEY",
    "N_VALID_KEY",
    "POP_MEAN_AIC_KEY",
    "REPEAT_CHANGE_KEY",
    "REPEAT_CROSS_KEY",
    "get_data",
    "list_plot_infos",
    "render",
]
