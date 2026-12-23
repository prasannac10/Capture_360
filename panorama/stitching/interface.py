"""Command-line interface for testing Capture360 panorama stitching.

Run from the repository root:
    python -m panorama.stitching.interface classical --images samples/*.jpg --output outputs/classical
    python -m panorama.stitching.interface ai --session data/test/scene_000001 --output outputs/
"""

from __future__ import annotations

import argparse
from pathlib import Path
from glob import glob
from .dispatcher import stitch


def _classical(args: argparse.Namespace) -> None:
    image_paths: list[str] = []
    for pattern in args.images:
        matches = glob(pattern)
        image_paths.extend(matches or [pattern])

    if not image_paths:
        raise ValueError("Provide one or more paths with --images")
    if not args.poses:
        parents = {Path(path).resolve().parent for path in image_paths}
        if len(parents) == 1:
            parent = next(iter(parents))
            candidate = next((p for p in (parent / 'capture.json', parent.parent / 'capture.json', parent / 'ar_poses.jsonl')
                              if p.is_file()), None)
            if candidate is not None:
                args.poses = str(candidate)
                print(f"Using capture poses: {candidate}")
    if args.poses:
        from panorama.pano_classical.pose_stitcher import load_pose_records
        records = load_pose_records(args.poses)
        excluded = [path for path in image_paths if Path(path).stem not in records]
        image_paths = list(dict.fromkeys(path for path in image_paths if Path(path).stem in records))
        if excluded:
            print(f"Excluded {len(excluded)} image(s) without capture poses: {excluded}")
        if not image_paths:
            raise ValueError("No input images match the supplied poses")
    result = stitch(
        image_paths,
        args.output,
        config_path=args.config,
        profile=args.profile,
        engine="classical",
        poses_path=args.poses,
    )
    print(f"Classical panorama output directory: {Path(args.output).resolve()}")
    print(f"Output shape: {result.shape[1]}x{result.shape[0]}")


def _ai(args: argparse.Namespace) -> None:
    if args.images:
        from .capture import expand_photo_paths
        inputs = expand_photo_paths(args.images)
    else:
        inputs = Path(args.session)
    options = {}
    if args.session and args.harmonize_overlaps is not None:
        options['harmonize_overlaps'] = args.harmonize_overlaps
    elif args.harmonize_overlaps is not None:
        raise ValueError('The joint camera and fusion model learns overlap color internally')
    output = stitch(
        inputs,
        args.output,
        config_path=args.config,
        profile=args.profile,
        engine="ai",
        checkpoint=args.checkpoint,
        **options,
    )
    print(f"AI panorama output directory: {Path(output).resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test Capture360 panorama stitching")
    parser.add_argument(
        "--config",
        default="panorama/stitching/config.yaml",
        help="Shared panorama YAML configuration.",
    )
    subparsers = parser.add_subparsers(dest="engine", required=True)

    classical = subparsers.add_parser(
        "classical", help="Stitch image files with OpenCV."
    )
    classical.add_argument(
        "--images",
        nargs="+",
        required=True,
        help="Input image paths; shell globs are supported.",
    )
    classical.add_argument(
        "--output",
        required=True,
        help="Output directory, for example outputs/classical.",
    )
    classical.add_argument(
        "--profile",
        default="auto",
        choices=["auto", "dslr_fisheye", "drone_still", "mobile", "mobile_square", "mobile_landscape"],
    )
    classical.set_defaults(func=_classical)
    classical.add_argument("--poses", help="ARCore poses for spherical stitching; auto-detected as ar_poses.jsonl when inputs share a folder.")

    ai = subparsers.add_parser(
        "ai", help="Generate a 12000 x 6000 panorama from photos or a session."
    )
    source = ai.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--session",
        help="Capture folder with images/ or a session manifest listing the source photos.",
    )
    source.add_argument("--images", nargs="+", help="Original pinhole photos, a folder of photos, or globs.")
    ai.add_argument(
        "--output",
        required=True,
        help="Parent output directory; a scene-named folder is created inside it.",
    )
    ai.add_argument(
        "--checkpoint",
        help="Joint panorama checkpoint. Defaults to ai_pipeline.photo_checkpoint.",
    )
    ai.add_argument(
        "--harmonize-overlaps", action=argparse.BooleanOptionalAction, default=None,
        help="Legacy calibrated-session option. The joint model learns its color adjustments.",
    )
    ai.add_argument(
        "--profile",
        default="auto",
        choices=["auto", "dslr_fisheye", "drone_still", "mobile", "mobile_landscape"],
    )
    ai.set_defaults(func=_ai)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
