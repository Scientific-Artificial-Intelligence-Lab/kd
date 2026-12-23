"""Gallery: Burgers equation in two space dimensions, recovered with PySINDy.

The bundled 2-D Burgers field follows
u_t = -u*u_x - u*u_y + 0.01*u_xx + 0.01*u_yy from a Gaussian pulse on
x, y in [-1, 1], t in [0, 1.98]. Every second point along x is kept, which
gives a 51 x 51 x 100 grid. PySINDy, with its default settings, selects the
terms from KD's candidate library for two space dimensions and fits their
coefficients in one sparse regression. The equation is then integrated from
the first time slice over the whole grid and drawn against the data.

Outputs in ``examples/gallery/out/burgers_2d/``:

    burgers_2d-cover.png the field at three times: observed, integrated, residual
    burgers_2d.mp4 the field over time, 50 frames at 10 fps
    report/ the run's HTML report
    burgers_2d-run.json the run record: settings, law, verdict, forward error

Run: python examples/gallery/burgers_2d.py (three minutes on a CPU; needs ffmpeg)
"""

import json
import logging
import sys
import time
from pathlib import Path

import kd
from kd.data import compute_dataset_fingerprint, stride_subsample
from kd.harness import environment_fingerprint
from kd.viz import build_integration_result
from kd.viz.plots import plot_field_animation, plot_field_comparison
from kd.viz.style import SAVE_DPI

OUT = Path(__file__).parent / "out" / "burgers_2d"
STRIDE = {"x": 2}
FPS, MAX_FRAMES = 10, 50
# judge_law thresholds: the diffusion coefficients are 0.01 of the transport
# ones, so the trimming threshold sits below that ratio; coefficients within 5 %.
SMALL_TERM_RTOL, COEFF_RTOL = 1e-4, 0.05

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("gallery.burgers_2d")
OUT.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
environment = environment_fingerprint()

# 1. Data: the bundled 2-D Burgers benchmark, noise-free, every second x point.
dataset = stride_subsample(kd.load_burgers_2d(), STRIDE)

# 2. Discovery: PySINDy with its default settings.
model = kd.Model(algorithm="pysindy", verbose=False).fit(dataset)
result = model.result_
terms = [term for term, _ in result.equation.terms]
coefficients = [float(scalar.value) for _, scalar in result.equation.terms]
log.info("Discovered: %s", result.equation)

# 3. Forward: integrate the discovered equation from the first time slice.
integration, integration_notes = build_integration_result(result, dataset)

# 4. Cover: the field at the first, middle and last time, observed and integrated.
cover, cover_notes = plot_field_comparison(dataset, integration)
cover.savefig(OUT / "burgers_2d-cover.png", dpi=SAVE_DPI)

# 5. Movie: the observed and the integrated field over time.
movie, movie_notes = plot_field_animation(
    dataset, integration, fps=FPS, max_frames=MAX_FRAMES
)
movie.save(OUT / "burgers_2d.mp4", writer="ffmpeg", fps=FPS)

# 6. Report: every figure of the run in one HTML page.
report = model.report(OUT / "report")

# 7. Measurements: forward error over the grid, and the term-by-term verdict.
forward = kd.forward_error(dataset, terms, coefficients)
truth = kd.law_from_equation(dataset.ground_truth, axes=dataset.axis_order)
verdict = kd.judge_law(
    terms,
    coefficients,
    truth.terms,
    truth.coefficients,
    axes=dataset.axis_order,
    small_term_rtol=SMALL_TERM_RTOL,
    coeff_rtol=COEFF_RTOL,
)
log.info(
    "Verdict: structure %s, coefficients %s",
    verdict.structure_ok,
    verdict.coefficients_ok,
)
log.info("Forward error: %s over t in %s", forward.value, forward.interval)

# 8. Run record.
assets = [OUT / "burgers_2d-cover.png", OUT / "burgers_2d.mp4", report.report]
record = {
    "piece": "burgers_2d",
    "environment": environment,
    "command": "python examples/gallery/burgers_2d.py",
    "data": {
        "loader": f"stride_subsample(kd.load_burgers_2d(), {STRIDE})",
        "shape": list(dataset.get_field(dataset.lhs_field).shape),
        "fingerprint": compute_dataset_fingerprint(dataset),
        "noise": None,
    },
    "seed": None,
    "config": result.config,
    "device": str(dataset.get_field(dataset.lhs_field).device),
    "budget": {"generations": result.iterations},
    "iterations": result.iterations,
    "early_stopped": result.early_stopped,
    "cost": result.run_record.to_dict()["cost"],
    "discovered": {
        "equation": str(result.equation),
        "terms": terms,
        "coefficients": coefficients,
        "score_kind": result.score_kind,
        "score": model.best_score_,
        "nmse": result.final_eval.nmse,
    },
    "reference": dataset.ground_truth,
    "verdict": verdict.to_dict(),
    "forward_error": {
        "value": forward.value,
        "reason": forward.reason,
        "interval": forward.interval,
        "boundary": forward.boundary,
        "definition": "||pred - u||_2 / ||u||_2 over the full grid",
    },
    "notes": {
        "integration": integration_notes,
        "cover": cover_notes,
        "movie": movie_notes,
        "report": report.warnings,
    },
    "movie": {"fps": FPS, "max_frames": MAX_FRAMES},
    "assets": {str(p.relative_to(OUT)): p.stat().st_size for p in assets},
    "wall_seconds": time.perf_counter() - started,
    "argv": sys.argv,
}
(OUT / "burgers_2d-run.json").write_text(json.dumps(record, indent=2) + "\n")
log.info("Wrote %s", OUT)
