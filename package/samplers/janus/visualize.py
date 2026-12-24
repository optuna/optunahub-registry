"""Animate two paired searches on the 100-D shifted Sphere.

Run python package/samplers/janus/visualize.py from the registry checkout.
The optional --csv file also compares scalar scores and squared component losses.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import optunahub


DIM = 100
SHIFT = 0.5
POP = 17
BUDGET = POP * 40
TARGET = 1e-3
METHODS = ("CMA-ES", "JANUS")
COLORS = ("#285DC5", "#008570")


def objective(trial: optuna.Trial, feedback: str) -> float:
    x = np.array([trial.suggest_float(f"x{i}", -5.0, 5.0) for i in range(DIM)])
    errors = x - SHIFT
    losses = errors**2
    if feedback == "squared":
        trial.set_user_attr("component_losses", losses.tolist())
    elif feedback == "signed":
        trial.set_user_attr("signed_residuals", errors.tolist())
    return float(losses.sum())


def search(sampler_cls: Any, seed: int, feedback: str) -> np.ndarray:
    # Use the same host and starting points. Delay both kinds of replacements
    # past the trial budget to obtain an unmodified CMA-ES population.
    baseline = feedback == "baseline"
    options = {"gn_window": BUDGET + 1, "fuse_start": BUDGET + 1} if baseline else {}
    sampler = sampler_cls(seed=seed, n_startup_trials=POP, cma_opts={"popsize": POP}, **options)
    study = optuna.create_study(sampler=sampler, direction="minimize")
    study.optimize(lambda t: objective(t, feedback), n_trials=BUDGET)
    optimizer = sampler.optimizer_dict[0]
    if baseline and (optimizer._n_injected or optimizer._n_cmix):
        raise RuntimeError("Unexpected JANUS candidates in the baseline")
    if feedback == "scalar" and (not optimizer._n_injected or optimizer._n_cmix):
        raise RuntimeError("Expected single scalar proposals without exploration replacements")
    if feedback in ("signed", "squared") and (
        not optimizer._n_injected or optimizer._last_pseudo_mode != "gn_residual"
    ):
        raise RuntimeError("This sampler did not use the requested residuals. Check its version.")
    trials = study.get_trials(deepcopy=False)
    points = np.array([[t.params[f"x{i}"] for i in range(DIM)] for t in trials])
    scores = np.asarray([t.value for t in trials], dtype=float)
    np.testing.assert_allclose(((points - SHIFT) ** 2).sum(axis=1), scores)
    return points


def best_trace(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Track the earliest minimizer of the full loss at every evaluation."""
    losses = ((points - SHIFT) ** 2).sum(axis=1)
    best = np.minimum.accumulate(losses)
    improved = np.r_[True, best[1:] < best[:-1]]
    return best, np.maximum.accumulate(np.where(improved, np.arange(len(best)), 0))


def first_hit(best: np.ndarray) -> int | None:
    hits = np.flatnonzero(best <= TARGET)
    return int(hits[0]) + 1 if hits.size else None


def benchmark(sampler_cls: Any, runs: int, table: Path | None) -> np.ndarray:
    """Animate seed zero and optionally audit all feedback modes."""
    if runs < 1:
        raise ValueError("At least one paired run is required")
    rows = []
    for seed in range(runs):
        pair = [search(sampler_cls, seed, mode) for mode in ("baseline", "signed")]
        if seed == 0:
            demo = np.stack(pair)
        methods = list(METHODS)
        if table is not None:
            pair.append(search(sampler_cls, seed, "squared"))
            pair.append(search(sampler_cls, seed, "scalar"))
            methods.extend(["JANUS (squared losses)", "JANUS (scalar)"])
        for method, points in zip(methods, pair):
            np.testing.assert_array_equal(points[:POP], pair[0][:POP])
            best, _ = best_trace(points)
            hit = first_hit(best)
            rows.append((seed, method, BUDGET, float(best[-1]), hit))
            print(f"seed={seed} {method}  best={best[-1]:.4g}  first hit={hit}", flush=True)
    if table is not None:
        table.parent.mkdir(parents=True, exist_ok=True)
        with table.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("seed", "method", "evaluations", "best_loss", "first_at_1e-3"))
            writer.writerows(rows)
    return demo


def draw(fig: Any, pair: np.ndarray, count: int) -> None:
    """Use identical projections and scales, with full-dimensional scores below."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle
    from matplotlib.patches import Ellipse

    ink, muted, grid, accent = "#12253E", "#526681", "#DCE6EF", "#D65329"
    fig.clear()
    width, height = fig.get_size_inches() * fig.dpi

    def label(
        x: float,
        y: float,
        value: str,
        size: float,
        color: str = ink,
        *,
        bold: bool = False,
        right: bool = False,
    ) -> None:
        fig.text(
            x / width,
            1 - y / height,
            value,
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
            va="center",
            ha="right" if right else "left",
        )

    def line(x: float, y: float, end: float, color: str, lw: float = 1) -> None:
        fig.add_artist(
            Line2D(
                [x / width, end / width],
                [1 - y / height] * 2,
                color=color,
                lw=lw,
                solid_capstyle="round",
            )
        )

    def axes(x: float, y: float, w: float, h: float) -> Any:
        ax = fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])
        ax.tick_params(length=0, pad=6, colors=muted, labelsize=11)
        for spine in ax.spines.values():
            spine.set_color(grid)
        return ax

    label(40, 42, "100-D Shifted Sphere", 24, bold=True)
    label(
        40, 79, "Shared initial population  ·  17 candidates per generation  ·  Seed 0", 13, muted
    )
    label(1320, 42, f"{count} / {BUDGET} evaluations", 16, bold=True, right=True)
    line(1020, 76, 1320, grid, 4)
    line(1020, 76, 1020 + 300 * count / BUDGET, ink, 4)
    line(40, 110, 1320, grid)

    label(871, 148, "Best loss across 100 dimensions", 16, bold=True)
    history = axes(922, 188, 392, 304)
    history.set_yscale("log")
    history.set_ylim(1e-13, 3e3)
    history.set_xlim(0, BUDGET)
    history.set_xticks(np.arange(5) * (BUDGET // 4))
    history.set_yticks([10.0**p for p in range(-12, 4, 3)])
    history.set_xlabel("Evaluations", fontsize=12, color=muted, labelpad=7)
    history.grid(axis="y", color=grid, lw=0.8)
    history.axhline(TARGET, color=accent, ls=(0, (4, 4)), lw=1.35)
    history.text(
        BUDGET * 0.98, TARGET * 2.8, "Target  0.001", color=accent, fontsize=11.5, ha="right"
    )
    label(871, 589, "Evaluations to reach the target", 13, muted)

    for i, (method, color, points) in enumerate(zip(METHODS, COLORS, pair)):
        x = (73, 480)[i]
        best, indices = best_trace(points[:count])
        incumbent = points[indices[-1]]
        label(x, 148, method, 17, color, bold=True)
        loss = f"{best[-1]:.2f}" if best[-1] >= 0.01 else f"{best[-1]:.1e}"
        label(x + 338, 149, f"Best   {loss}", 13, ink, right=True)
        ax = axes(x, 174, 338, 338)
        ax.set(xlim=(-5, 5), ylim=(-5, 5), xticks=[-4, -2, 0, 2, 4], yticks=[-4, -2, 0, 2, 4])
        ax.set_facecolor("#FAFCFF")
        for radius in (6, 4.5, 3, 1.5):
            ax.add_patch(
                Circle((SHIFT, SHIFT), radius, fc="#E9F0F8", ec="#CDDBEA", lw=0.9, alpha=0.55)
            )
        ax.axhline(SHIFT, color="#BCCDE0", lw=0.85, ls=(0, (3, 3)))
        ax.axvline(SHIFT, color="#BCCDE0", lw=0.85, ls=(0, (3, 3)))
        projection = points[:count, [0, -1]]
        recent = projection[-POP:]
        for age in range(5, 0, -1):
            past = projection[-(age + 1) * POP : -age * POP]
            ax.scatter(*past.T, s=21, color=color, alpha=0.29 - 0.045 * age, lw=0)
        if len(recent) >= 3:
            vals, vecs = np.linalg.eigh(np.cov(recent.T))
            diameters = 2 * np.sqrt(np.maximum(vals, 0))
            angle = np.degrees(np.arctan2(*vecs[::-1, 0]))
            ax.add_patch(
                Ellipse(recent.mean(0), *diameters, angle=angle, fc=color, alpha=0.09, lw=0)
            )
            ax.add_patch(
                Ellipse(
                    recent.mean(0),
                    *diameters,
                    angle=angle,
                    fc="none",
                    ec=color,
                    lw=1.5,
                    ls=(0, (4, 3)),
                    alpha=0.78,
                )
            )
        ax.scatter(*recent.T, s=45, color=color, ec="white", lw=0.8, zorder=3)
        bx, by = incumbent[[0, -1]]
        ax.scatter(bx, by, s=260, facecolors="white", edgecolors=color, lw=2.5, zorder=4)
        ax.scatter(bx, by, s=47, color=color, lw=0, zorder=5)
        ax.scatter(SHIFT, SHIFT, marker="*", s=175, color=accent, ec="white", lw=0.8, zorder=6)
        ax.set_xlabel("Coordinate 1", color=muted, fontsize=11.5, labelpad=6)
        ax.set_ylabel("Coordinate 100", color=muted, fontsize=11.5, labelpad=2)

        errors = incumbent - SHIFT
        close = np.count_nonzero(np.abs(errors) <= 0.01)
        label(x, 589, "Coordinates within ±0.01", 12.5, muted)
        label(x + 338, 589, f"{close} / {DIM}", 14, color, right=True, bold=True)
        bars = axes(x, 611, 338, 66)
        bars.set(xlim=(-0.5, DIM - 0.5), ylim=(-5.5, 5.5))
        bars.set_axis_off()
        bars.axhline(0, color=grid, lw=1.5)
        bars.vlines(np.arange(DIM), 0, errors, colors=color, lw=1.8)
        bars.scatter(np.arange(DIM), errors, s=3.5, lw=0, color=color)

        evaluations = np.arange(1, count + 1)
        history.step(evaluations, best, where="post", color=color, lw=2.45, zorder=3)
        history.scatter(
            count, best[-1], s=78, color=color, ec="white", lw=1.3, zorder=5, clip_on=False
        )
        hit = first_hit(best)
        if hit is not None:
            history.scatter(hit, best[hit - 1], s=86, color=color, ec="white", lw=1.3, zorder=6)
            history.annotate(
                f"Trial {hit}",
                (hit, best[hit - 1]),
                xytext=(9, 9),
                textcoords="offset points",
                fontsize=11,
                color=color,
                weight="bold",
            )
        status = str(hit) if hit is not None else (f"> {BUDGET}" if count == BUDGET else "Pending")
        y = 627 + i * 37
        line(873, y, 900, color, 3)
        label(916, y, method, 14, color, bold=True)
        label(1318, y, status, 15, color, right=True, bold=True)

    line(40, 700, 1320, grid)
    label(41, 733, "★", 18, accent)
    label(68, 733, "Optimum", 12, muted)
    label(190, 733, "◎", 18, ink)
    label(217, 733, "Best point", 12, muted)
    label(354, 733, "●", 13, ink)
    label(379, 733, "Recent samples", 12, muted)
    label(
        1320,
        733,
        "JANUS fits signed residuals. CMA-ES ranks the total loss.",
        12,
        muted,
        right=True,
    )


def animate(pair: np.ndarray, output: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    fig = Figure(figsize=(13.6, 7.6), dpi=100, facecolor="white")
    canvas: Any = FigureCanvasAgg(fig)
    frames: list[Image.Image] = []
    durations = []
    # The first frame doubles as a static thumbnail on clients without animation.
    counts = [BUDGET, *range(POP, BUDGET, 8), BUDGET]
    for i, count in enumerate(counts):
        draw(fig, pair, count)
        canvas.draw()
        rgb = Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3])
        if not frames:
            palette = rgb.quantize(colors=192)
        frames.append(rgb.quantize(palette=palette, dither=Image.Dither.NONE))
        durations.append(1300 if i == 0 else 2100 if count == BUDGET else 120)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True
    )


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--output", type=Path, default=here / "images" / "sphere.gif")
    parser.add_argument("--runs", type=int, default=1, help="Paired seeds starting at zero")
    parser.add_argument("--csv", type=Path, help="Include squared-loss and scalar controls")
    args = parser.parse_args()
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler_cls = optunahub.load_local_module(
        package="samplers/janus", registry_root=str(here.parents[1])
    ).JanusSampler
    logging.getLogger("evotorch.core").setLevel(logging.WARNING)
    pair = benchmark(sampler_cls, args.runs, args.csv)
    animate(pair, args.output)


if __name__ == "__main__":
    main()
