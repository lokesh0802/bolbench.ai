"""Small made-up text examples, kept separate from real benchmark files."""

from bolbench.files import fingerprint, now, save_json
from bolbench.scoring import score_run


def run_demo(folder):
    regions = ["east_up_bihar", "delhi_north", "west_central", "south", "bengal_odisha"]
    references = ["मुझे 500 रुपये भेज दो", "मेरी appointment 12 बजे है"]
    manifest = []
    for region_index, region in enumerate(regions):
        for text_index, text in enumerate(references):
            manifest.append(
                {
                    "id": f"demo_{region_index}_{text_index}",
                    "region": region,
                    "speaker_id": f"made_up_{region_index}_{text_index}",
                    "transcript": text,
                    "duration": 0,
                    "file": "NO_AUDIO_DEMO_ONLY",
                    "audio_sha256": "NO_AUDIO_DEMO_ONLY",
                }
            )
    save_json(folder / "manifest.json", manifest)
    save_json(
        folder / "dataset.json",
        {
            "demo": True,
            "resolved_revision": "not-a-real-dataset",
            "complete": True,
            "settings": {
                "dataset_id": "HAND_WRITTEN_DEMO",
                "config": "demo",
                "per_region": 2,
                "regions": {region: [] for region in regions},
            },
        },
    )
    for engine_index, engine in enumerate(["groq", "gemini", "local"]):
        items = {}
        for index, clip in enumerate(manifest):
            text = clip["transcript"]
            if (index + engine_index) % 3 == 0:
                text = text.replace("500", "50").replace("12", "2")
            if (index + engine_index) % 4 == 0:
                text = " ".join(text.split()[:-1])
            items[clip["id"]] = {"status": "ok", "text": text}
        save_json(
            folder / f"hyp_{engine}.json",
            {
                "engine": engine,
                "model": "DEMO-NOT-A-MODEL",
                "created_at": now(),
                "manifest_hash": fingerprint(manifest),
                "parameters": {},
                "items": items,
            },
        )
    summary = score_run(folder, folder / "site", ["groq", "gemini", "local"])
    site = folder / "site"
    for name in [
        "results.json",
        "heatmap.png",
        "scorecard.csv",
        "leaderboard.csv",
        "regions.csv",
        "RESULTS.md",
    ]:
        (site / name).unlink(missing_ok=True)
    (site / "DEMO_NOTICE.txt").write_text(
        "Demo mode created no real results. Add keys and run inspect, download, transcribe and score.\n",
        encoding="utf-8",
    )
    return summary
