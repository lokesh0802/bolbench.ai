"""Write plain files that are easy to read, share and host."""

import csv
import os
import shutil
from pathlib import Path

from bolbench.files import save_json

ROOT = Path(__file__).resolve().parent.parent


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percent(value):
    return "N/A" if value is None else f"{value:.1%}"


def make_heatmap(path, summary):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    regions, engines = list(summary["region_counts"]), summary["engines"]
    values = {(row["region"], row["engine"]): row["wer"] for row in summary["regions"]}
    matrix = np.array(
        [
            [
                100 * values[(region, engine)] if values[(region, engine)] is not None else np.nan
                for engine in engines
            ]
            for region in regions
        ]
    )
    fig, axis = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor("#f7f5ef")
    palette = plt.colormaps["YlOrRd"].with_extremes(bad="#e1e4e4")
    plot = axis.imshow(matrix, cmap=palette, vmin=0, vmax=max(50, float(np.nanmax(matrix))))
    models = {row['engine']: row['model'] for row in summary['leaderboard']}
    axis.set_xticks(range(len(engines)),
                   ['Whisper small (local)' if models[e] == 'small' else models[e] for e in engines],
                   rotation=15, ha='right', fontsize=9)
    axis.set_yticks(
        range(len(regions)),
        [
            f"{region.replace('_', ' ')} (n={summary['region_counts'][region]})"
            for region in regions
        ],
    )
    for y in range(len(regions)):
        for x in range(len(engines)):
            value = matrix[y, x]
            label = "N/A" if np.isnan(value) else f"{value:.1f}%"
            axis.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                fontsize=12,
                color="white" if value > plot.norm.vmax * 0.6 else "#152a28",
            )
    prefix = "DEMO / MADE-UP TEXT — " if summary["demo"] else ""
    if summary["partial"]:
        prefix += "PARTIAL PILOT — "
    axis.set_title(prefix + "BolBench · word error rate", pad=20, fontsize=14)
    fig.colorbar(plot, ax=axis, label="WER % · lower is better")
    fig.text(
        0.02,
        0.02,
        "District groups are a proxy for accent. Descriptive pilot; no causal claims.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_results_markdown(summary):
    lines = ["# BolBench results", ""]
    if summary["demo"]:
        lines += [
            "**DEMO ONLY: hand-written text pairs, no audio or model calls. Do not publish as findings.**",
            "",
        ]
    if summary["partial"]:
        lines += ["**PARTIAL PILOT: region quotas or transcription coverage are incomplete.**", ""]
    lines += [
        f"Generated: {summary['generated_at']}",
        "",
        f"Compared **{summary['compared_clips']} clips per engine** from a manifest of "
        f"{summary['manifest_clips']}. Excluded from comparison: {summary['excluded_clips']}.",
        "",
        f"Dataset: `{summary['dataset_id']}` / `{summary['dataset_config']}`. "
        f"Revision: `{summary['dataset_revision']}`.",
        "",
        "## Overall scores",
        "",
        "| Engine | Model | Clips | WER ↓ | Digit entity F1 ↑ | Reference number clips |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["leaderboard"]:
        digit_score = "Not evaluated" if row["reference_numbers"] == 0 else percent(row["entity_f1"])
        lines.append(
            f"| {row['engine']} | {row['model']} | {row['clips']} | {percent(row['wer'])} | "
            f"{digit_score} | {row['reference_number_clips']} |"
        )
    lines += [
        "",
        "Digit F1 is not evaluated when references contain no digit tokens. "
        "Number words are not converted to digits; this metric does not measure semantic number understanding.",
        "",
        "## Coverage",
        "",
        "| Region | Compared clips | Speakers |",
        "| --- | ---: | ---: |",
    ]
    for region, count in summary["region_counts"].items():
        lines.append(f"| {region} | {count} | {summary['speaker_counts'][region]} |")
    lines += ["", "## WER by region", "", "| Region | Engine | WER |", "| --- | --- | ---: |"]
    for row in summary["regions"]:
        lines.append(f"| {row['region']} | {row['engine']} | {percent(row['wer'])} |")
    lines += ["", "## Observed region gaps", ""]
    for gap in summary["gaps"]:
        lines.append(
            f"- {gap['engine']}: {percent(gap['best_wer'])} in {gap['best_region']} versus "
            f"{percent(gap['worst_wer'])} in {gap['worst_region']}; "
            f"**{gap['gap_points']:.1f} percentage points**."
        )
    if not summary["gaps"]:
        lines.append("At least two populated regions are needed to calculate a gap.")
    lines += [
        "",
        "## What these numbers mean",
        "",
        summary["methodology"],
        "",
        "The gap is descriptive, not proof that accent caused the difference. District, speaker, "
        "topic, transcript style and recording quality can all matter. This is not a telephony, "
        "Hinglish-specific or end-to-end voice-agent evaluation. No confidence intervals are estimated.",
        "",
        "All selected engines are scored on the same clips. Missing API responses are excluded "
        "only with --allow-partial; empty successful transcripts count as deletions. "
        "See summary.json for completion counts, model settings and timestamps.",
        "",
        "Data credit: [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
        "[Paper](https://arxiv.org/abs/2403.01926). "
        "Selected clips were converted to mono PCM WAV; text was normalized for scoring.",
        "",
    ]
    return "\n".join(lines)


def write_report(run_dir, site_dir, rows, summary):
    run_dir.mkdir(parents=True, exist_ok=True)
    site_dir.mkdir(parents=True, exist_ok=True)
    write_csv(run_dir / "scorecard.csv", rows)
    write_csv(run_dir / "leaderboard.csv", summary["leaderboard"])
    write_csv(run_dir / "regions.csv", summary["regions"])
    save_json(run_dir / "summary.json", summary)
    (run_dir / "RESULTS.md").write_text(make_results_markdown(summary), encoding="utf-8")
    make_heatmap(run_dir / "heatmap.png", summary)
    for name in ["index.html", "style.css", "app.js"]:
        source = ROOT / "site" / name
        destination = site_dir / name
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)
    save_json(site_dir / "results.json", summary)
    for name in ["scorecard.csv", "leaderboard.csv", "regions.csv", "RESULTS.md", "heatmap.png"]:
        if (run_dir / name).resolve() != (site_dir / name).resolve():
            shutil.copyfile(run_dir / name, site_dir / name)
