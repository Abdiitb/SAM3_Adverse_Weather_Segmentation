from __future__ import annotations

from pathlib import Path


IMAGES_DIR = Path("dataset/cityscapes/images/aachen")
MASKS_DIR = Path("dataset/cityscapes/masks/aachen")


def _rename_with_suffix_removal(directory: Path, suffix_to_remove: str) -> tuple[int, int]:
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")

    renamed = 0
    skipped = 0

    for src in sorted(directory.iterdir()):
        if not src.is_file():
            continue

        if not src.stem.endswith(suffix_to_remove):
            continue

        new_stem = src.stem[: -len(suffix_to_remove)]
        dst = src.with_name(f"{new_stem}{src.suffix}")

        if dst.exists():
            skipped += 1
            print(f"[SKIP] Target exists: {dst}")
            continue

        src.rename(dst)
        renamed += 1
        print(f"[RENAMED] {src.name} -> {dst.name}")

    return renamed, skipped


def main() -> None:
    images_renamed, images_skipped = _rename_with_suffix_removal(
        IMAGES_DIR, "_leftImg8bit"
    )
    masks_renamed, masks_skipped = _rename_with_suffix_removal(
        MASKS_DIR, "_gtFine_labelIds"
    )

    print("\nSummary")
    print(
        f"Images: renamed={images_renamed}, skipped={images_skipped}, dir={IMAGES_DIR}"
    )
    print(
        f"Masks: renamed={masks_renamed}, skipped={masks_skipped}, dir={MASKS_DIR}"
    )


if __name__ == "__main__":
    main()
