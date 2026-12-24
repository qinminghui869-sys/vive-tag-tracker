"""Command-line interface for VIVE Tag Tracker."""

import argparse
import json
import sys
from pathlib import Path

from ..core.config import DEFAULT_HAND_CAMERA, load, template


def _add_mount(p) -> None:
    p.add_argument(
        "--flip-y", action="store_true", help="Both tags mounted at 180 degrees about local Y"
    )


def _add_repair_commands(sub) -> None:
    help_text = {
        "repair": "Repair one L3 session and export native-rate tables",
        "repair-batch": "Repair all L3 sessions",
    }
    for name, description in help_text.items():
        p = sub.add_parser(name, help=description)
        p.add_argument("root", type=Path)
        p.add_argument("--overwrite", action="store_true")
        p.add_argument("--out", required=True, type=Path)
        p.add_argument(
            "--with-review",
            action="store_true",
            help="Also generate diagnostics, review videos, and reports (default exports only the 6 Parquet tables and updated meta files)",
        )
        _add_mount(p)
        if name == "repair-batch":
            p.add_argument("--workers", type=int, default=3)


def _add_hand_fitting_commands(sub) -> None:
    for name in ("fit-hands", "fit-hands-batch"):
        p = sub.add_parser(name, help="Overlay MANUS hands on the left RGB video")
        if name == "fit-hands":
            p.add_argument("dataset", help="L3 episode directory")
            p.add_argument("--detections", help="Precomputed detections.json")
        else:
            p.add_argument("datasets", nargs="+", help="L3 episode directories")
            p.add_argument("--detections-root", help="Directory of per-episode detection caches")
            p.add_argument("--workers", type=int, default=4)
        p.add_argument("--out", required=True, help="Output directory")
        p.add_argument(
            "--dy-mm", type=float, default=90.0, help="Vertical -Y shift from tag to bone"
        )
        p.add_argument("--d-mcp-mm", type=float, default=35.0, help="Distance behind middle MCP")
        p.add_argument("--ffmpeg-threads", type=int, default=4)
        p.add_argument(
            "--camera-stream",
            choices=["fisheye", "rectified"],
            default=DEFAULT_HAND_CAMERA,
            help="Left RGB camera stream (default: %(default)s)",
        )
        _add_mount(p)


def _add_label_commands(sub) -> None:
    p = sub.add_parser("labels", help="Generate two metric top-tag print pages")
    p.add_argument("--config", help="Optional tag configuration JSON (defaults to built-in 28 mm)")
    p.add_argument("--out", required=True)


def build_parser() -> argparse.ArgumentParser:
    from .. import __version__

    parser = argparse.ArgumentParser(
        description="Top-tag VIVE trajectory repair, L3 export, and 3D MANUS hand RGB overlay"
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    _add_repair_commands(sub)
    _add_hand_fitting_commands(sub)
    _add_label_commands(sub)
    return parser


def _dispatch(args: argparse.Namespace) -> dict:
    command = args.command
    if command in ("repair", "repair-batch"):
        from ..pipeline.repair import batch, process

        root, out = args.root.resolve(), args.out.resolve()
        export_only = not args.with_review
        if command == "repair":
            return process(root, out, args.overwrite, export_only, force_flip_y=args.flip_y)
        return batch(root, out, args.workers, args.overwrite, export_only, force_flip_y=args.flip_y)
    if command in ("fit-hands", "fit-hands-batch"):
        from ..pipeline.hand_overlay import HandExtrinsic, fit_and_overlay, fit_batch

        options = dict(
            extrinsic=HandExtrinsic(args.dy_mm, args.d_mcp_mm),
            ffmpeg_threads=args.ffmpeg_threads,
            camera_stream=args.camera_stream,
            force_flip_y=args.flip_y,
        )
        if command == "fit-hands":
            return fit_and_overlay(args.dataset, args.out, args.detections, **options)
        return fit_batch(
            args.datasets, args.out, args.detections_root, workers=args.workers, **options
        )
    if command == "labels":
        from ..visualization.labels import generate

        config = load(args.config) if args.config else template()
        return generate(config, args.out)
    raise ValueError(f"Unknown command: {command}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        result = _dispatch(args)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
