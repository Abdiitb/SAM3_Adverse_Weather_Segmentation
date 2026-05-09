from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import numpy as np
from pathlib import Path
from PIL import Image
if __package__:
    from .eval import SAM3SemanticSegEvaluator
else:
    from eval import SAM3SemanticSegEvaluator

# ---------------------------
# User configuration
# ---------------------------
PRED_MASKS_ROOT = "results/semantic_segmentation_masks_foggy_beta_0.02_lora_1"
GT_MASKS_ROOT = "/home/ie643_mindspring/External/datasets/gtFine_separated/labelIds/train/aachen"
CLASSES = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]
CLASS_TO_ID = {
    "road": 7,
    "sidewalk": 8,
    "building": 11,
    "wall": 12,
    "fence": 13,
    "pole": 17,
    "traffic light": 19,
    "traffic sign": 20,
    "vegetation": 21,
    "terrain": 22,
    "sky": 23,
    "person": 24,
    "rider": 25,
    "car": 26,
    "truck": 27,
    "bus": 28,
    "train": 31,
    "motorcycle": 32,
    "bicycle": 33,
}
ID_TO_CLASS = {class_id: class_name for class_name, class_id in CLASS_TO_ID.items()}
SCORES_JSON = "results/semantic_segmentation_scores_finetuned_lora_1_foggy_beta_0.02.json"

# Auto-detect whether GT uses Cityscapes label IDs (7,8,11,...) or train IDs (0..18)
AUTO_DETECT_CITYSCAPES_ID_SCHEME = True


def _infer_cityscapes_id_scheme(
    gt_root: Path,
    class_to_label_id: dict[str, int],
    sample_count: int = 10,
) -> str:
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    gt_files = sorted(
        [p for p in gt_root.iterdir() if p.is_file() and p.suffix.lower() in valid_exts]
    )[:sample_count]

    if not gt_files:
        return "unknown"

    observed_ids: set[int] = set()
    for gt_file in gt_files:
        arr = np.asarray(Image.open(gt_file))
        if arr.ndim == 3:
            arr = arr[..., 0]
        observed_ids.update(int(v) for v in np.unique(arr))

    label_ids = set(class_to_label_id.values())
    train_ids = set(range(19))
    label_overlap = len(observed_ids & label_ids)
    train_overlap = len(observed_ids & train_ids)

    if train_overlap > label_overlap:
        return "train_id"
    if label_overlap > 0:
        return "label_id"
    return "unknown"


def _cityscapes_train_id_mapping() -> dict[str, int]:
    return {
        "road": 0,
        "sidewalk": 1,
        "building": 2,
        "wall": 3,
        "fence": 4,
        "pole": 5,
        "traffic light": 6,
        "traffic sign": 7,
        "vegetation": 8,
        "terrain": 9,
        "sky": 10,
        "person": 11,
        "rider": 12,
        "car": 13,
        "truck": 14,
        "bus": 15,
        "train": 16,
        "motorcycle": 17,
        "bicycle": 18,
    }


def main() -> None:
    if not PRED_MASKS_ROOT:
        raise ValueError("Set PRED_MASKS_ROOT in evaluate_masks.py before running.")
    if not GT_MASKS_ROOT:
        raise ValueError("Set GT_MASKS_ROOT in evaluate_masks.py before running.")
    if not isinstance(CLASSES, list) or len(CLASSES) == 0:
        raise ValueError("Set CLASSES as a non-empty list in evaluate_masks.py.")

    pred_root = Path(PRED_MASKS_ROOT)
    gt_root = Path(GT_MASKS_ROOT)

    if not pred_root.exists() or not pred_root.is_dir():
        raise FileNotFoundError(f"Predicted masks root not found: {pred_root}")
    if not gt_root.exists() or not gt_root.is_dir():
        raise FileNotFoundError(f"GT masks root not found: {gt_root}")

    class_to_id = dict(CLASS_TO_ID)
    id_to_class = dict(ID_TO_CLASS)

    if AUTO_DETECT_CITYSCAPES_ID_SCHEME:
        inferred = _infer_cityscapes_id_scheme(gt_root, class_to_id)
        if inferred == "train_id":
            class_to_id = _cityscapes_train_id_mapping()
            id_to_class = {class_id: class_name for class_name, class_id in class_to_id.items()}
            print(
                "Detected GT masks likely use Cityscapes train IDs (0..18). "
                "Switching CLASS_TO_ID mapping from label IDs to train IDs."
            )
        elif inferred == "label_id":
            print("Detected GT masks likely use Cityscapes label IDs (7,8,11,...).")
        else:
            print(
                "Could not infer GT ID scheme confidently. "
                "Using configured CLASS_TO_ID mapping as-is."
            )

    evaluator = SAM3SemanticSegEvaluator(
        classes=CLASSES,
        class_to_id=class_to_id,
        id_to_class=id_to_class,
    )
    scores = evaluator.evaluate_masks(pred_root, gt_root)

    scores_json_path = Path(SCORES_JSON)
    scores_json_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "pred_masks_root": str(pred_root),
        "gt_masks_root": str(gt_root),
        "classes": CLASSES,
        "class_to_id": class_to_id,
        "scores": scores,
        "classwise_boundary_iou": scores.get("overall", {}).get("classwise_boundary_iou", {}),
    }

    with scores_json_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)

    print(f"Saved evaluation scores JSON: {scores_json_path}")


if __name__ == "__main__":
    main()
