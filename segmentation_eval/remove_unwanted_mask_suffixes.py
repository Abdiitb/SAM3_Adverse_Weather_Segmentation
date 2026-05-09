from __future__ import annotations

import argparse
from pathlib import Path


UNWANTED_SUFFIXES = (
    "_gtFine_color",
    "_gtFine_instanceIds",
    "_gtFine_polygons",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Delete mask files whose stem contains unwanted Cityscapes suffixes "
            "(e.g., _gtFine_color, _gtFine_instanceIds, _gtFine_polygons)."
        )
    )
    parser.add_argument(
        "--masks-dir",
        type=str,
        default="dataset/cityscapes/masks",
        help="Root directory containing mask files (searched recursively).",
    )
    parser.add_argument(
        "--exts",
        nargs="+",
        default=[".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".json"],
        help="File extensions to consider.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview files that would be deleted without deleting.",
    )
    return parser.parse_args()


def normalize_exts(exts: list[str]) -> set[str]:
    normalized = set()
    for ext in exts:
        cleaned = ext.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        normalized.add(cleaned)
    return normalized


def is_unwanted_mask(path: Path, valid_exts: set[str]) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() not in valid_exts:
        return False
    stem = path.stem
    return any(suffix in stem for suffix in UNWANTED_SUFFIXES)


def find_candidates(masks_dir: Path, valid_exts: set[str]) -> list[Path]:
    return sorted(
        [path for path in masks_dir.rglob("*") if is_unwanted_mask(path, valid_exts)]
    )


def main() -> None:
    args = parse_args()
    masks_dir = Path(args.masks_dir).expanduser().resolve()

    if not masks_dir.exists() or not masks_dir.is_dir():
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")

    valid_exts = normalize_exts(args.exts)
    if len(valid_exts) == 0:
        raise ValueError("No valid extensions provided.")

    candidates = find_candidates(masks_dir, valid_exts)
    if len(candidates) == 0:
        print("No unwanted mask files found.")
        return

    action = "[DRY-RUN] Would delete" if args.dry_run else "[DELETE]"
    for path in candidates:
        print(f"{action} {path}")

    if args.dry_run:
        print(f"\nDry run complete. {len(candidates)} file(s) matched.")
        return

    deleted = 0
    for path in candidates:
        path.unlink()
        deleted += 1

    print(f"\nDeleted {deleted} unwanted mask file(s).")


if __name__ == "__main__":
    main()