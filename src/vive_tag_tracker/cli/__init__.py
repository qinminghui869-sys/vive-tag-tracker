"""Command-line interface for VIVE Tag Tracker."""

import argparse
import json
import sys
from pathlib import Path

from ..core.config import DEFAULT_HAND_CAMERA, load, template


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
        if name == "repair-batch":
            p.add_argument("--workers", type=int, default=3)


def _add_camera_stream(p) -> None:
    p.add_argument(
        "--camera-stream",
        choices=["fisheye", "rectified"],
        default=DEFAULT_HAND_CAMERA,
        help="Left RGB camera stream (default: %(default)s)",
    )


def _add_hand_fitting_commands(sub) -> None:
    p = sub.add_parser(
        "fit-hands", help="Fit full-video 3D MANUS hands onto RGB via AprilTag + VIVE"
    )
    p.add_argument("dataset", help="Path to an L3 episode dataset root")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--detections", help="Optional precomputed detections.json")
    p.add_argument("--dy-mm", type=float, default=90.0, help="Vertical -Y shift from Tag O to bone")
    p.add_argument(
        "--d-mcp-mm", type=float, default=35.0, help="Distance behind Middle_MCP to VIVE anchor"
    )
    _add_camera_stream(p)
    p.add_argument("--ffmpeg-threads", type=int, default=4)

    p = sub.add_parser(
        "fit-hands-batch",
        help="Batch-fit multiple L3 episodes in parallel with universal extrinsic",
    )
    p.add_argument("datasets", nargs="+", help="Paths to L3 episode dataset roots")
    p.add_argument("--out", required=True, help="Output root directory")
    p.add_argument(
        "--detections-root", help="Optional root holding apriltag_test_<ep>/detections.json"
    )
    p.add_argument("--dy-mm", type=float, default=90.0)
    p.add_argument("--d-mcp-mm", type=float, default=35.0)
    p.add_argument("--workers", type=int, default=4)
    _add_camera_stream(p)
    p.add_argument("--ffmpeg-threads", type=int, default=4)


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
            return process(root, out, args.overwrite, export_only)
        return batch(root, out, args.workers, args.overwrite, export_only)
    if command == "fit-hands":
        from ..pipeline.hand_overlay import HandExtrinsic, fit_and_overlay

        return fit_and_overlay(
            args.dataset,
            args.out,
            args.detections,
            HandExtrinsic(args.dy_mm, args.d_mcp_mm),
            args.ffmpeg_threads,
            args.camera_stream,
        )
    if command == "fit-hands-batch":
        from ..pipeline.hand_overlay import HandExtrinsic, fit_batch

        return fit_batch(
            args.datasets,
            args.out,
            args.detections_root,
            HandExtrinsic(args.dy_mm, args.d_mcp_mm),
            args.workers,
            args.ffmpeg_threads,
            args.camera_stream,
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
