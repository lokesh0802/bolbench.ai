"""Build one multilingual regional manifest from several IndicVoices configs."""

import logging
from collections import Counter
from itertools import islice

import soundfile as sf

from bolbench.data import decode_audio, open_dataset
from bolbench.files import audio_hash, now, save_json
from bolbench.scoring import normalize

CONFIG_GROUPS = {
    "hindi": "north",
    "tamil": "south",
    "telugu": "south",
    "kannada": "south",
    "malayalam": "south",
    "bengali": "east",
    "odia": "east",
}


def download_multi(settings):
    run_dir = settings["run_dir"]
    existing = [path for path in run_dir.iterdir()] if run_dir.exists() else []
    if any(path.name != "run.log" for path in existing):
        raise ValueError("RUN_DIR is not empty. Move it aside or choose a new RUN_DIR first.")
    run_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = run_dir / "clips"
    clips_dir.mkdir()
    configs = ["hindi", "tamil", "telugu", "kannada", "malayalam", "bengali", "odia"]
    targets = {"east_up_bihar": 60, "delhi_north": 60, "west_central": 60,
               "south": 60, "bengal_odisha": 60}
    counts = Counter()
    speakers = Counter()
    manifest = []
    source_index = 0
    for config in configs:
        group = CONFIG_GROUPS[config]
        logging.info("opening language subset=%s for group=%s", config, group)
        local = dict(settings)
        local["config"] = config
        revision = settings["revision"]
        dataset = open_dataset(local, revision).shuffle(seed=settings["seed"],
                                                        buffer_size=settings["shuffle_buffer"])
        for row_index, row in enumerate(islice(dataset, settings["max_scan"])):
            if group == "north":
                district = str(row.get(settings["district_column"]) or "")
                region = None
                from bolbench.data import find_region, load_regions
                region = find_region(district, load_regions(settings["regions_file"]))
                if region not in {"east_up_bihar", "delhi_north", "west_central"}:
                    continue
            elif group == "south":
                region = "south"
            else:
                region = "bengal_odisha"
            if counts[region] >= targets[region]:
                continue
            text = row.get(settings["text_column"])
            speaker = f"{config}:{row.get(settings['speaker_column']) or ''}".strip()
            if not isinstance(text, str) or not normalize(text) or not speaker:
                continue
            if speakers[speaker] >= settings["max_per_speaker"]:
                continue
            try:
                samples, rate = decode_audio(row[settings["audio_column"]])
            except (ValueError, RuntimeError, OSError):
                continue
            duration = len(samples) / rate
            if not settings["min_seconds"] <= duration <= settings["max_seconds"]:
                continue
            clip_id = f"clip_{len(manifest):06d}"
            path = clips_dir / f"{clip_id}.wav"
            sf.write(path, samples, rate, subtype="PCM_16")
            digest = audio_hash(path)
            manifest.append({"id": clip_id, "region": region,
                             "district": str(row.get(settings["district_column"]) or ""),
                             "speaker_id": speaker, "language": config,
                             "transcript": text.strip(), "duration": round(duration, 4),
                             "file": f"clips/{clip_id}.wav", "audio_sha256": digest,
                             "sample_rate": rate, "source_config": config,
                             "source_index": source_index})
            counts[region] += 1
            speakers[speaker] += 1
            source_index += 1
            logging.info("saved clip=%s language=%s coverage=%s", clip_id, config, dict(counts))
            save_json(run_dir / "manifest.json", manifest)
            if all(counts[r] >= targets[r] for r in targets):
                break
        if all(counts[r] >= targets[r] for r in targets):
            break
    metadata = {"demo": False, "created_at": now(), "updated_at": now(),
                "resolved_revision": settings["revision"],
                "settings": {"dataset_id": settings["dataset_id"], "config": "multi-language",
                             "configs": configs, "split": settings["split"], "per_region": 60,
                             "regions": {r: [] for r in targets}},
                "counts": dict(counts), "complete": all(counts[r] >= targets[r] for r in targets),
                "multilingual": True}
    save_json(run_dir / "dataset.json", metadata)
    save_json(run_dir / "manifest.json", manifest)
    print("Saved coverage:", dict(counts))
    if not metadata["complete"]:
        raise ValueError("Some language-region quotas were not reached. Saved clips are usable as a partial pilot.")
