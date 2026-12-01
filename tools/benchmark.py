"""Run Python and DeepStream sequentially on one clip and export an Excel workbook."""

import argparse
import datetime
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from src.config import ROOT, PipelineError, common_args, options_from
from src.metrics import read_rows, run_config
from src.report import comparable, write_workbook
from src.video import inspect_clip


def execute(opts, work, module, label, extra):
    directory = work / module
    directory.mkdir()
    command = [sys.executable, "-m", module if module == "main" else "tools.deepstream",
               "--source", "file", "--clip", str(opts.clip), "--model", str(opts.model),
               "--confidence", str(opts.confidence), "--gpu", str(opts.gpu),
               "--warmup-frames", str(opts.warmup), "--frames", str(opts.frames),
               "--pace", opts.pace, "--headless", "--run-dir", str(directory), *extra]
    print(f"Running {label}", flush=True)
    status = subprocess.run(command, cwd=ROOT, check=False).returncode
    config_path = directory / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        config = run_config(opts, label, inspect_clip(opts.clip))
        config.update(status="failed", error="Pipeline stopped before writing run configuration")
    config["run_id"] = f"{work.name}-{module}"
    if status:
        config.update(status="failed", exit_code=status)
    return config, read_rows(directory / "frames.jsonl"), read_rows(directory / "resources.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--python-provider", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/benchmark.xlsx")
    parser.set_defaults(source="file", headless=True, warmup_frames=30, frames=100)
    args = parser.parse_args()
    try:
        if args.source != "file" or args.duration is not None:
            raise PipelineError("Benchmark requires --clip and uses a fixed frame count")
        opts = options_from(args)
        target = args.output.resolve()
        if target.suffix.lower() != ".xlsx":
            raise PipelineError("Benchmark output must end in .xlsx")
        if target.exists():
            raise PipelineError("Workbook output already exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%SZ")
        root = opts.output if args.run_dir != parser.get_default("run_dir") else target.parent
        root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f"benchmark-{timestamp}-", dir=root))
        python = execute(opts, work, "main", "Python", ["--provider", args.python_provider])
        deepstream = execute(opts, work, "deepstream", "DeepStream", [])
        write_workbook(target, python, deepstream)
        print(f"Workbook reopened and verified: {target}")
        print(f"Raw measurements: {work}")
        status = comparable(python, deepstream)
        if status:
            print(f"Comparison incomplete: {status}", file=sys.stderr)
            return 2
    except (PipelineError, OSError, ValueError) as exc:
        print(str(exc) if isinstance(exc, PipelineError) else type(exc).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
