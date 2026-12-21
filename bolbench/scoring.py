"""WER and a small digit-based entity check. Lower WER is better."""

import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path

import jiwer

from bolbench.files import fingerprint, load_manifest, now, read_json


def ascii_digits(text):
    return "".join(str(unicodedata.decimal(char)) if char.isdecimal() else char for char in text)


def normalize(text):
    text = ascii_digits(unicodedata.normalize("NFC", text)).casefold()
    # Keep Unicode marks: removing them breaks Hindi vowel signs and conjuncts.
    text = "".join(char if unicodedata.category(char)[0] in "LMN" else " " for char in text)
    return " ".join(text.split())


def number_tokens(text):
    text = ascii_digits(unicodedata.normalize("NFC", text))
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    # Exact digit strings, decimals and date-like strings, including repeated values.
    return Counter(re.findall(r"\d+(?:[./:-]\d+)*", text))


def number_counts(reference, hypothesis):
    reference, hypothesis = number_tokens(reference), number_tokens(hypothesis)
    matched = sum((reference & hypothesis).values())
    return matched, sum(reference.values()), sum(hypothesis.values())


def entity_f1(reference, hypothesis):
    matched, expected, predicted = number_counts(reference, hypothesis)
    return 2 * matched / (expected + predicted) if expected + predicted else None


def score_clip(clip, hypothesis, engine, model):
    reference = normalize(clip["transcript"])
    if not reference:
        raise ValueError(f"Reference for {clip['id']} is empty after normalization.")
    alignment = jiwer.process_words(reference, normalize(hypothesis))
    matched, expected, predicted = number_counts(clip["transcript"], hypothesis)
    return {
        "id": clip["id"],
        "engine": engine,
        "model": model,
        "region": clip["region"],
        "duration": clip["duration"],
        "reference": clip["transcript"],
        "hypothesis": hypothesis,
        "wer": alignment.wer,
        "reference_words": len(reference.split()),
        "substitutions": alignment.substitutions,
        "deletions": alignment.deletions,
        "insertions": alignment.insertions,
        "number_matches": matched,
        "reference_numbers": expected,
        "predicted_numbers": predicted,
        "entity_f1": entity_f1(clip["transcript"], hypothesis),
    }


def aggregate(rows):
    words = sum(row["reference_words"] for row in rows)
    errors = sum(row["substitutions"] + row["deletions"] + row["insertions"] for row in rows)
    matched = sum(row["number_matches"] for row in rows)
    expected = sum(row["reference_numbers"] for row in rows)
    predicted = sum(row["predicted_numbers"] for row in rows)
    return {
        "clips": len(rows),
        "reference_words": words,
        "word_errors": errors,
        "wer": errors / words if words else None,
        # Without reference digits this corpus cannot evaluate digit matching.
        "entity_f1": 2 * matched / (expected + predicted) if expected else None,
        "reference_number_clips": sum(row["reference_numbers"] > 0 for row in rows),
        "reference_numbers": expected,
        "predicted_numbers": predicted,
    }


def score_run(run_dir, site_dir, engines, allow_partial=False, repo_url=""):
    from bolbench.reporting import write_report

    run_dir, site_dir = Path(run_dir), Path(site_dir)
    engines = list(dict.fromkeys(engines))
    if not engines:
        raise ValueError("Choose at least one engine.")
    manifest = load_manifest(run_dir)
    logging.info(
        "scoring engines=%s manifest_clips=%d allow_partial=%s",
        engines,
        len(manifest),
        allow_partial,
    )
    dataset = read_json(run_dir / "dataset.json")
    manifest_ids = {clip["id"] for clip in manifest}
    outputs, successful, coverage = {}, {}, {}
    for engine in engines:
        output = read_json(run_dir / f"hyp_{engine}.json")
        if output.get("manifest_hash") != fingerprint(manifest) or output.get("engine") != engine:
            raise ValueError(f"{engine} output does not match this manifest/engine.")
        if set(output["items"]) - manifest_ids:
            raise ValueError(f"{engine} output contains unknown clip IDs.")
        successful[engine] = {
            key
            for key, value in output["items"].items()
            if value.get("status") == "ok" and isinstance(value.get("text"), str)
        }
        coverage[engine] = {
            "completed": len(successful[engine]),
            "missing_or_failed": len(manifest) - len(successful[engine]),
        }
        outputs[engine] = output
    shared = set.intersection(*(successful[engine] for engine in engines))
    if not allow_partial and shared != manifest_ids:
        raise ValueError(
            "Transcriptions are incomplete. Resume engines, or pass --allow-partial "
            "to score only clips completed by every selected engine."
        )
    if not shared:
        raise ValueError("No clips were completed by every selected engine.")
    clips = [clip for clip in manifest if clip["id"] in shared]
    rows, leaderboard, region_rows, gaps = [], [], [], []
    region_names = list(dataset["settings"]["regions"])
    if any(clip["region"] not in region_names for clip in clips):
        raise ValueError("Manifest contains a region missing from dataset.json.")
    for engine in engines:
        output = outputs[engine]
        engine_rows = [
            score_clip(clip, output["items"][clip["id"]]["text"], engine, output["model"])
            for clip in clips
        ]
        rows.extend(engine_rows)
        leaderboard.append({"engine": engine, "model": output["model"], **aggregate(engine_rows)})
        per_region = []
        for region in region_names:
            group = [row for row in engine_rows if row["region"] == region]
            per_region.append({"engine": engine, "region": region, **aggregate(group)})
        region_rows.extend(per_region)
        available = [row for row in per_region if row["wer"] is not None]
        if len(available) >= 2:
            best = min(available, key=lambda row: row["wer"])
            worst = max(available, key=lambda row: row["wer"])
            gaps.append(
                {
                    "engine": engine,
                    "best_region": best["region"],
                    "worst_region": worst["region"],
                    "best_wer": best["wer"],
                    "worst_wer": worst["wer"],
                    "gap_points": 100 * (worst["wer"] - best["wer"]),
                }
            )
    region_counts = Counter(clip["region"] for clip in clips)
    target = dataset["settings"]["per_region"]
    target_complete = all(region_counts[r] >= target for r in region_names)
    summary = {
        "generated_at": now(),
        "demo": dataset.get("demo", False),
        "repo_url": repo_url,
        "dataset_id": dataset["settings"]["dataset_id"],
        "dataset_config": dataset["settings"]["config"],
        "dataset_revision": dataset["resolved_revision"],
        "manifest_hash": fingerprint(manifest),
        "manifest_clips": len(manifest),
        "compared_clips": len(clips),
        "excluded_clips": len(manifest) - len(clips),
        "target_clips_per_region": target,
        "target_complete": target_complete,
        "partial": shared != manifest_ids or not target_complete,
        "region_counts": {region: region_counts[region] for region in region_names},
        "speaker_counts": {
            region: len(
                {
                    clip.get("speaker_id")
                    for clip in clips
                    if clip["region"] == region and clip.get("speaker_id")
                }
            )
            for region in region_names
        },
        "coverage": coverage,
        "engines": engines,
        "models": {
            engine: {key: value for key, value in outputs[engine].items() if key != "items"}
            for engine in engines
        },
        "leaderboard": sorted(leaderboard, key=lambda row: row["wer"]),
        "regions": region_rows,
        "gaps": gaps,
        "methodology": "Corpus WER = total edits / total reference words. Entity F1 is a "
        "micro-averaged exact digit-token proxy, not semantic entity accuracy.",
    }
    write_report(run_dir, site_dir, rows, summary)
    logging.info("compared=%d manifest=%d", len(clips), len(manifest))
    print(
        "DEMO — made-up text, not model results."
        if summary["demo"]
        else "Real-run report generated."
    )
    if summary["partial"]:
        print("PARTIAL PILOT: region quotas or transcription coverage are incomplete.")
    for row in summary["leaderboard"]:
        print(f"{row['engine']}: WER {row['wer']:.1%} on {row['clips']} clips")
    print(f"Report: {run_dir / 'RESULTS.md'}\nWebsite: {site_dir / 'index.html'}")
    return summary
