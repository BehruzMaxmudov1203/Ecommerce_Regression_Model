"""Render an identifier-free diagnostic figure without a display server."""

from io import BytesIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy import stats


def diagnostics_png(actual, predicted, prediction_bands: list[dict]) -> bytes:
    actual = np.asarray(actual)
    residuals = actual - predicted
    fig = Figure(figsize=(10, 8), layout="constrained")
    FigureCanvasAgg(fig)
    actual_ax, residual_ax, hist_ax, qq_ax = fig.subplots(2, 2).flat
    fig.suptitle("Holdout regression diagnostics", fontsize=16, fontweight="bold")

    point_style = {"s": 22, "alpha": 0.65, "color": "#23688a", "linewidths": 0}
    line_style = {"color": "#a33c23", "lw": 1.4, "ls": "--"}
    bounds = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    actual_ax.plot(bounds, bounds, **line_style, label="Perfect prediction")
    actual_ax.scatter(actual, predicted, **point_style)
    actual_ax.set(
        title="Actual versus predicted",
        xlabel="Actual Yearly Amount Spent",
        ylabel="Predicted Yearly Amount Spent",
        aspect="equal",
    )
    actual_ax.legend(frameon=False, fontsize=8)

    residual_ax.axhline(0, **line_style)
    residual_ax.scatter(predicted, residuals, **point_style)
    residual_ax.plot(
        [band["prediction_mean"] for band in prediction_bands],
        [band["mean_residual"] for band in prediction_bands],
        color="#252c3b", marker="D", markersize=4, linewidth=1.2, label="Band mean",
    )
    residual_ax.set(
        title="Residuals versus predicted",
        xlabel="Predicted Yearly Amount Spent",
        ylabel="Actual minus predicted",
    )
    residual_ax.legend(frameon=False, fontsize=8)

    hist_ax.hist(residuals, bins="auto", color="#23688a", edgecolor="white")
    hist_ax.axvline(0, **line_style)
    hist_ax.set(
        title="Residual distribution", xlabel="Actual minus predicted", ylabel="Observations"
    )

    (theoretical, ordered), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
    qq_ax.plot(theoretical, slope * theoretical + intercept, **line_style)
    qq_ax.scatter(theoretical, ordered, **point_style)
    qq_ax.set(
        title="Normal Q–Q plot", xlabel="Theoretical normal quantiles", ylabel="Ordered residuals"
    )
    for ax in (actual_ax, residual_ax, hist_ax, qq_ax):
        ax.set_axisbelow(True)
        ax.grid(color="#e1e6eb", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)

    output = BytesIO()
    fig.savefig(output, format="png", dpi=160)
    return output.getvalue()
