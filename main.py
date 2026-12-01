"""Traffic detection using Python and ONNX Runtime."""

import argparse
import sys

from src.config import PipelineError, common_args, standalone_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--provider", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    try:
        from src.python_pipeline import run

        opts = standalone_options(args, "python")
        config = run(opts, args.provider)
    except (PipelineError, OSError) as exc:
        print(str(exc) if isinstance(exc, PipelineError) else type(exc).__name__, file=sys.stderr)
        return 1
    print(f"{config['measured_frames']} measured frames in {opts.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
