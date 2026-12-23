"""Gallery: Klein-Gordon waves, an equation of second order in time, by SGA.

The bundled Klein-Gordon field (201 x 201, x in [-1, 1], t in [0, 3]) follows
u_tt = 0.5*u_xx - 5*u: a pulse splits into two, and each half returns from an
end of the interval. SGA searches the field for the second time derivative
(``target_lhs_order=2``) with its default settings, seed 42 and
finite-difference derivatives. The right side of the discovered equation is
evaluated on the data and drawn against the measured u_tt.

Outputs in ``examples/gallery/out/klein_gordon/``:

    klein_gordon.mp4 the observed profile over time, 60 frames at 12 fps
    klein_gordon-target.png u_tt: measured, by the discovered equation, residual
    report/ the run's HTML report
    klein_gordon-run.json the run record: settings, law, verdict

Run: python examples/gallery/klein_gordon.py (a few minutes on a CPU; needs ffmpeg)
"""

import json
import logging
import sys
import time
from pathlib import Path

import kd
from kd.data import compute_dataset_fingerprint
from kd.harness import environment_fingerprint
from kd.viz import build_integration_result
from kd.viz.plots import plot_pde_residual_field, plot_profile_animation
from kd.viz.style import SAVE_DPI

OUT = Path(__file__).parent / "out" / "klein_gordon"
SEED = 42
FPS, MAX_FRAMES = 12, 60
# judge_law thresholds: terms below 1e-4 of the largest coefficient are
# trimmed; coefficients within 5 %.
SMALL_TERM_RTOL, COEFF_RTOL = 1e-4, 0.05

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("gallery.klein_gordon")
OUT.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
environment = environment_fingerprint()

# 1. Data: the bundled Klein-Gordon benchmark, noise-free.
dataset = kd.load_klein_gordon()

# 2. Discovery: SGA with its default settings, for the second time derivative.
model = kd.Model(algorithm="sga", target_lhs_order=2, seed=SEED, verbose=False)
model.fit(dataset)
result = model.result_
terms = [term for term, _ in result.equation.terms]
coefficients = [float(scalar.value) for _, scalar in result.equation.terms]
log.info("Discovered: %s", result.equation)

# 3. Comparison: the measured u_tt and the right side of the discovered equation.
target, target_notes = plot_pde_residual_field(result, dataset=dataset)
target.savefig(OUT / "klein_gordon-target.png", dpi=SAVE_DPI)

# 4. Movie: the observed profile over time. KD integrates equations of first
# order in time, so there is no integrated curve and the notes say why.
integration, _ = build_integration_result(result, dataset)
movie, movie_notes = plot_profile_animation(
    dataset, integration, fps=FPS, max_frames=MAX_FRAMES
)
movie.save(OUT / "klein_gordon.mp4", writer="ffmpeg", fps=FPS)

# 5. Report: every figure of the run in one HTML page.
report = model.report(OUT / "report")

# 6. Measurements: the term-by-term verdict against the true equation.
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

# 7. Run record.
assets = [OUT / "klein_gordon-target.png", OUT / "klein_gordon.mp4", report.report]
record = {
    "piece": "klein_gordon",
    "environment": environment,
    "command": "python examples/gallery/klein_gordon.py",
    "data": {
        "loader": "kd.load_klein_gordon()",
        "shape": list(dataset.get_field(dataset.lhs_field).shape),
        "fingerprint": compute_dataset_fingerprint(dataset),
        "noise": None,
    },
    "seed": SEED,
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
    "notes": {
        "target": target_notes,
        "movie": movie_notes,
        "report": report.warnings,
    },
    "movie": {"fps": FPS, "max_frames": MAX_FRAMES},
    "assets": {str(p.relative_to(OUT)): p.stat().st_size for p in assets},
    "wall_seconds": time.perf_counter() - started,
    "argv": sys.argv,
}
(OUT / "klein_gordon-run.json").write_text(json.dumps(record, indent=2) + "\n")
log.info("Wrote %s", OUT)
