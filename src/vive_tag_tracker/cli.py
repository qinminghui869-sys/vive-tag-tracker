import argparse
import json
import sys
from pathlib import Path

from .config import load, save_json, template


def read(path):
    return json.loads(Path(path).read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Top-tag calibration and offline VIVE trajectory correction"
    )
    from . import __version__

    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init-config", help="Create an unmeasured installation configuration")
    p.add_argument("--out", required=True)
    p = sub.add_parser("labels", help="Generate two metric top-tag print pages")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("inspect", help="Check dataset streams, intrinsics and timestamps")
    p.add_argument("root")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("detect", help="Detect top tags in a rectified camera video")
    p.add_argument("episode")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--diagnostic", action="store_true", help="Validate without claiming tag correction"
    )
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-frames", type=int)
    p = sub.add_parser(
        "calibrate", help="Fit device-to-source transforms on a calibration recording"
    )
    p.add_argument("episode")
    p.add_argument("--config", required=True)
    p.add_argument("--observations", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("correct", help="Build anchors and corrected per-timestamp trajectories")
    p.add_argument("episode")
    p.add_argument("--config", required=True)
    p.add_argument("--observations", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--diagnostic", action="store_true", help="Validate without claiming tag correction"
    )
    p = sub.add_parser("rebuild", help="Publish a verified, independent dataset copy")
    p.add_argument("--correction", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("preview", help="Export axis overlays and trajectory comparisons")
    p.add_argument("--correction", required=True)
    p.add_argument("--observations")
    p.add_argument("--out", required=True)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--no-rrd", action="store_true")
    args = parser.parse_args(argv)
    try:
        command = args.command
        if command == "init-config":
            if Path(args.out).exists():
                raise ValueError("Config exists; refusing to overwrite measurements")
            save_json(args.out, template())
            result = {"output": args.out}
        elif command == "labels":
            from .labels import generate

            result = generate(load(args.config), args.out)
        elif command == "inspect":
            from .dataset import inspect

            result = inspect(args.root, load(args.config))
            save_json(args.out, result)
            result = {k: v for k, v in result.items() if k != "episodes"}
        elif command == "detect":
            from .detection import detect

            result = detect(
                args.episode,
                load(args.config),
                args.out,
                args.diagnostic,
                args.stride,
                args.max_frames,
            )
        elif command == "calibrate":
            from .calibration import calibrate

            result = calibrate(args.episode, load(args.config), read(args.observations), args.out)
        elif command == "correct":
            from .correction import correct

            result = correct(
                args.episode, load(args.config), read(args.observations), args.out, args.diagnostic
            )
        elif command == "rebuild":
            from .rebuild import rebuild

            result = rebuild(read(args.correction), args.out)
        elif command == "preview":
            from .preview import preview

            result = preview(
                read(args.correction),
                args.out,
                read(args.observations) if args.observations else None,
                args.max_frames,
                not args.no_rrd,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
