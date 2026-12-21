"""Run `uv run main.py --help` to see the commands."""

import argparse
import logging
import sys
from pathlib import Path

from bolbench.config import load_settings


def main():
    parser = argparse.ArgumentParser(description="BolBench: a small Indian speech benchmark.")
    commands = parser.add_subparsers(dest="command", required=True)
    hybrid = commands.add_parser("hybrid", help="Number subset: prepare, judge, review, summarize.")
    hybrid.add_argument("stage", choices=["prepare", "rules", "export", "judge", "review", "summarize"])
    hybrid.add_argument("--limit", type=int, default=1)
    inspect = commands.add_parser("inspect", help="Check dataset columns and district coverage.")
    inspect.add_argument("--limit", type=int, default=200)
    commands.add_parser("download", help="Save clips and a manifest using your .env settings.")
    commands.add_parser("download-multi", help="Build five groups from Hindi and regional language subsets.")
    run = commands.add_parser("transcribe", help="Run one engine; resume completed clips.")
    run.add_argument("engine", choices=["groq", "gemini", "sarvam", "local"])
    run.add_argument("--limit", type=int, help="Only try this many unfinished clips.")
    score = commands.add_parser("score", help="Create CSVs, a heatmap and a results page.")
    score.add_argument(
        "--engines",
        nargs="+",
        choices=["groq", "gemini", "sarvam", "local"],
        default=["groq", "gemini", "sarvam", "local"],
    )
    score.add_argument(
        "--allow-partial",
        action="store_true",
        help="Compare only clips completed by every selected engine.",
    )
    commands.add_parser("demo", help="Try scoring with made-up text; no keys or audio needed.")
    args = parser.parse_args()
    settings = load_settings()
    log_path = settings["run_dir"] / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
        force=True,
    )
    logging.info("command=%s run_dir=%s", args.command, settings["run_dir"])

    if args.command == "hybrid":
        from bolbench import hybrid

        if args.stage == "judge":
            if args.limit < 1:
                raise ValueError("--limit must be positive.")
            hybrid.judge(settings, args.limit)
        else:
            getattr(hybrid, args.stage)(settings)
    elif args.command == "inspect":
        from bolbench.data import inspect_dataset

        inspect_dataset(settings, args.limit)
    elif args.command == "download":
        from bolbench.data import download

        download(settings)
    elif args.command == "download-multi":
        from bolbench.multi import download_multi
        download_multi(settings)
    elif args.command == "transcribe":
        from bolbench.engines import transcribe

        transcribe(settings, args.engine, args.limit)
    elif args.command == "score":
        from bolbench.scoring import score_run

        score_run(
            settings["run_dir"],
            settings["site_dir"],
            args.engines,
            args.allow_partial,
            settings["repo_url"],
        )
    else:
        from bolbench.demo import run_demo

        run_demo(Path("demo-output"))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Saved clips and transcriptions are safe to resume.", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        # Do not dump SDK errors: they can contain request data or tokens.
        if isinstance(error, (ValueError, FileNotFoundError, FileExistsError)):
            print(f"Error: {error}", file=sys.stderr)
        else:
            print(
                f"Error ({type(error).__name__}). Check your settings, access and network. "
                "See docs/HOW_IT_WORKS.md for help.",
                file=sys.stderr,
            )
        sys.exit(1)
