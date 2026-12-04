import argparse
import json
import sys
from pathlib import Path

from .config import load, save_json, template


def read(path):
    return json.loads(Path(path).read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Top-tag calibration, VIVE trajectory correction, and 3D hand RGB overlay"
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

    p = sub.add_parser(
        "fit-hands", help="Fit full-video 3D MANUS hands onto fisheye RGB via AprilTag + VIVE"
    )
    p.add_argument("dataset", help="Path to an L3 episode dataset root")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--detections", help="Optional precomputed detections.json")
    p.add_argument("--dy-mm", type=float, default=90.0, help="Vertical -Y shift from Tag O to bone")
    p.add_argument(
        "--d-mcp-mm", type=float, default=35.0, help="Distance behind Middle_MCP to VIVE anchor"
    )
    p.add_argument(
        "--norm-mid-mm", type=float, default=80.0, help="Canonical gloved middle-finger length (mm)"
    )
    p.add_argument("--ffmpeg-threads", type=int, default=4)

    p = sub.add_parser(
        "fit-hands-batch", help="Batch-fit multiple L3 episodes in parallel with universal extrinsic"
    )
    p.add_argument("datasets", nargs="+", help="Paths to L3 episode dataset roots")
    p.add_argument("--out", required=True, help="Output root directory")
    p.add_argument("--detections-root", help="Optional root holding apriltag_test_<ep>/detections.json")
    p.add_argument("--dy-mm", type=float, default=90.0)
    p.add_argument("--d-mcp-mm", type=float, default=35.0)
    p.add_argument("--norm-mid-mm", type=float, default=80.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ffmpeg-threads", type=int, default=4)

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
        elif command == "fit-hands":
            from .hand_overlay import HandExtrinsic, fit_and_overlay

            result = fit_and_overlay(
                args.dataset,
                args.out,
                args.detections,
                HandExtrinsic(args.dy_mm, args.d_mcp_mm, args.norm_mid_mm),
                args.ffmpeg_threads,
            )
        elif command == "fit-hands-batch":
            from .hand_overlay import HandExtrinsic, fit_batch

            result = fit_batch(
                args.datasets,
                args.out,
                args.detections_root,
                HandExtrinsic(args.dy_mm, args.d_mcp_mm, args.norm_mid_mm),
                args.workers,
                args.ffmpeg_threads,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
