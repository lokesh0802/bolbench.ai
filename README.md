# BolBench

A small Python project for comparing speech-to-text engines on Indian speech.

BolBench downloads a sample from **AI4Bharat IndicVoices**, runs the same clips through **Groq Whisper, Gemini, Sarvam Saaras, and local Whisper**, and creates a leaderboard by district group.

**Status:** the code and offline demo are ready. No real benchmark results are included yet. Add your keys to `.env`, inspect the dataset, then run the commands below. The target is 60 clips in each of five groups; the available data may not meet that target.

## Start here

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It manages Python, libraries, and the `.venv` environment for you.

```bash
uv sync --extra local
```

A private `.env` file has been created in this workspace. For a fresh clone, copy the example once:

```bash
cp .env.example .env
```

Fill these values in `.env`:

```dotenv
HF_TOKEN=your_hugging_face_token
GROQ_API_KEY=your_groq_key
GEMINI_API_KEY=your_google_ai_studio_key
SARVAM_API_KEY=your_sarvam_key
GEMINI_MODEL=an_audio_capable_model_available_in_your_account
SARVAM_MODEL=saaras:v4
REPO_URL=https://github.com/your-username/your-repo
```

Get keys from [Hugging Face](https://huggingface.co/settings/tokens), [Groq](https://console.groq.com/keys), [Google AI Studio](https://aistudio.google.com/apikey), and [Sarvam](https://dashboard.sarvam.ai/). Accept the dataset's access conditions on its Hugging Face page if required. Keep `.env` private; Git ignores it.

`GEMINI_MODEL` is deliberately blank because model availability changes. Choose an audio-input model from your account. API quotas and charges depend on your account; this project cannot guarantee a ₹0 run. Start with a small sample.

## Try it without keys

```bash
uv run main.py demo
uv run python -m http.server 8000 --bind 127.0.0.1 --directory demo-output/site
```

Open [localhost:8000](http://localhost:8000). The demo uses **made-up text pairs**, makes no API calls, and saves everything in `demo-output/`. Its scores are only for checking the pipeline. They are not real model results and must not be used in a post, report, or portfolio claim.

## Run the real benchmark

Run these commands from the project folder.

### 1. Inspect the dataset

```bash
uv run main.py inspect --limit 200
```

This prints column names, a sample transcript, and district counts. The defaults use the Hindi `valid` split and the `audio_filepath`, `text`, `district`, and `speaker_id` columns. Inspect more rows if needed. Edit the explicit district lists in `regions.json` based on what you find.

**Do not fill missing Hindi regions with other languages and call the result an accent comparison.** A change in language would introduce a different variable. A smaller, clearly labelled pilot is valid.

### 2. Download clips

For a first smoke test, set `PER_REGION=2` in `.env` before downloading. For the proposed full sample, use `60`. Start a new `RUN_DIR` when changing sampling settings.

```bash
uv run main.py download
```

The default filters keep 2–15 second clips and at most 3 clips per speaker. If a region is missing, saved clips are kept and the command explains the shortfall. Read `data/run/dataset.json` before continuing. Streaming limits the local sample, but scanning audio shards can still use substantial bandwidth.

### 3. Transcribe

Try one clip with each engine first:

```bash
uv run main.py transcribe groq --limit 1
uv run main.py transcribe gemini --limit 1
uv run main.py transcribe sarvam --limit 1
uv run --extra local main.py transcribe local --limit 1
```

Then finish the run:

```bash
uv run main.py transcribe groq
uv run main.py transcribe gemini
uv run main.py transcribe sarvam
uv run --extra local main.py transcribe local
```

Each command saves after every clip. Rerun it to resume. Groq and Gemini upload selected audio to those providers. Local Whisper downloads its model on first use, then transcribes on your machine. Run one process at a time per engine and output folder.

### 4. Score and view

```bash
uv run main.py score
uv run python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open [localhost:8000](http://localhost:8000). Read `data/run/RESULTS.md` for the actual scores and coverage.

For a deliberate smaller comparison:

```bash
uv run main.py score --engines groq local --allow-partial
```

This scores only clips successfully completed by **both** selected engines. It reports exclusions. A missing response is never treated as a perfect transcript.

## What you get

| File | What it contains |
| --- | --- |
| `data/run/manifest.json` | Selected clips, reference text, districts, speakers and audio hashes |
| `data/run/dataset.json` | Dataset revision, sampling settings and coverage |
| `data/run/hyp_*.json` | Saved engine predictions, errors and model settings |
| `data/run/scorecard.csv` | Per-clip predictions and scores |
| `data/run/leaderboard.csv` | Overall scores |
| `data/run/regions.csv` | Scores by region |
| `data/run/summary.json` | Machine-readable report and run details |
| `data/run/heatmap.png` | Region × engine chart |
| `data/run/RESULTS.md` | Generated results in plain English |
| `site/` | Static results website; no frontend build needed |

Raw data, generated results, and `.env` are ignored by Git. Commit only the results you intend to share. See [publishing instructions](docs/PUBLISHING.md).

## What the scores mean

- **WER:** word substitutions + deletions + insertions, divided by reference words. Lower is better. Overall WER pools word counts; it is not an average of clip percentages.
- **Digit entity F1:** exact numeric-token overlap, including repeated values. Higher is better. It does not understand all number words, currency meanings, dates, or phone formatting.
- **Observed region gap:** highest regional WER minus lowest regional WER, in percentage points. At least two populated regions are required.

Hindi vowel marks are preserved during text cleanup. Results compare district groups, which are only a rough proxy for accent. This pilot does not establish causation, statistical significance, telephony performance, or general Hinglish accuracy.

## Read more

- [How it works and what was built](docs/HOW_IT_WORKS.md)
- [My project story and results template](docs/PROJECT_STORY.md)
- [LinkedIn posts, tags and a DM draft](docs/LINKEDIN_POST.md)
- [How to publish the results page](docs/PUBLISHING.md)
- [Sources checked and changes to the original brief](docs/SOURCES.md)

## Development

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

`uv.lock` records the library versions. `uv sync --locked --extra local` recreates the environment. The tests use fixtures and mocked API calls; they do not spend API credits.

## Credit

Dataset: [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please credit **Tahir Javed et al., “IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages,” ACL Findings, 2024** ([paper](https://arxiv.org/abs/2403.01926)). BolBench selects clips, converts them to mono PCM WAV, and normalizes text for scoring.

Inspired by [Cekura's public benchmarks](https://benchmarks.cekura.ai/). This is an independent project, not an official Cekura benchmark.
