
from __future__ import annotations

from kd.viz.plugin_panels import PanelSet, SeriesPanel

_X_LABEL = "Iteration"





_PANELS = PanelSet(
    (
        SeriesPanel(
            name="reward_convergence",
            title="Reward (Mean of Top ε)",
            description=(
                "Average reward of the best share ε of each iteration's valid "
                "candidates, which are the ones the policy learns from. Higher is "
                "better. When that share is a single candidate, the curve is the "
                "best reward of the iteration."
            ),
            metric="reward",
            x_label=_X_LABEL,
            ylabel="mean reward of the top ε",
        ),
        SeriesPanel(
            name="reward_full_mean",
            title="Reward (Full-Batch Mean)",
            description=(
                "Average reward of all candidates sampled in each iteration; an "
                "expression that cannot be evaluated counts with the fixed reward "
                "for invalid expressions. Compared with the mean of the top ε, it "
                "shows whether the policy as a whole improves or only its best "
                "candidates."
            ),
            metric="reward_full",
            x_label=_X_LABEL,
            ylabel="mean reward of all candidates",
        ),
        SeriesPanel(
            name="entropy_loss_decay",
            title="Entropy Loss",
            description=(
                "Part of the training loss that rewards varied proposals: minus the "
                "entropy of the policy times its weight. The curve rises towards "
                "zero as the policy settles on a few expressions."
            ),
            metric="entropy_loss",
            x_label=_X_LABEL,
            ylabel="entropy loss",
        ),
        SeriesPanel(
            name="baseline_ewma",
            title="Reward Baseline",
            description=(
                "The reward that a candidate is compared with when the policy is "
                "updated. By default it is the reward at the boundary of the top ε; "
                "the baseline setting can also make it a moving average of past "
                "rewards, or the sum of the two."
            ),
            metric="baseline",
            x_label=_X_LABEL,
            ylabel="reward baseline",
        ),
    )
)

list_plot_infos = _PANELS.list_plot_infos
render = _PANELS.render
get_data = _PANELS.get_data

__all__ = [
    "get_data",
    "list_plot_infos",
    "render",
]
