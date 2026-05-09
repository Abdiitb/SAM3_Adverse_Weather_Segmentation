from __future__ import annotations

import argparse
from collections import defaultdict
import json
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from tqdm.auto import tqdm
import torch.nn.functional as F

from sam3_app.inference import SAM3Inference
from sam3.model.utils.sam1_utils import SAM2Transforms


def suppress_optional_sam3_postprocess_noise() -> None:
    def _postprocess_masks_no_cc(self, masks, orig_hw):
        masks = masks.float()
        return F.interpolate(masks, orig_hw, mode="bilinear", align_corners=False)

    SAM2Transforms.postprocess_masks = _postprocess_masks_no_cc
    warnings.filterwarnings(
        "ignore",
        message=r".*Skipping the post-processing step due to the error above.*",
        category=UserWarning,
    )


def crop_mask_to_bbox(mask: np.ndarray, bbox: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in bbox]
    return mask[y0 : y1 + 1, x0 : x1 + 1]


def calc_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 0.0
    inter = np.logical_and(pred, gt).sum()
    return float(inter / union)


def calc_precision(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, np.logical_not(gt)).sum()
    den = tp + fp
    return float(tp / den) if den > 0 else 0.0


def calc_recall(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fn = np.logical_and(np.logical_not(pred), gt).sum()
    den = tp + fn
    return float(tp / den) if den > 0 else 0.0


def boundary_mask(mask: np.ndarray, thickness: int) -> np.ndarray:
    m = mask.astype(bool)
    structure = np.ones((3, 3), dtype=bool)
    eroded = ndi.binary_erosion(m, structure=structure, border_value=0)
    b = m & (~eroded)
    if thickness <= 1:
        return b
    return ndi.binary_dilation(
        b,
        structure=structure,
        iterations=thickness - 1,
        border_value=0,
    )


def calc_boundary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, thickness: int = 3) -> float:
    pred_b = boundary_mask(pred_mask, thickness=thickness)
    gt_b = boundary_mask(gt_mask, thickness=thickness)
    union = np.logical_or(pred_b, gt_b).sum()
    if union == 0:
        return 0.0
    inter = np.logical_and(pred_b, gt_b).sum()
    return float(inter / union)


def base_name_from_image_key(image_key: str) -> str:
    name = Path(image_key).name
    if name.endswith("_leftImg8bit.png"):
        return name[: -len("_leftImg8bit.png")]
    return Path(name).stem


def resolve_paths(
    image_key: str,
    images_root: Path,
    gt_instance_root: Path,
    gt_label_root: Path,
) -> tuple[Path, Path, Path]:
    image_rel = Path(image_key)
    base_name = base_name_from_image_key(image_key)

    image_candidates: list[Path] = []
    if image_rel.is_absolute():
        image_candidates.append(image_rel)
    image_candidates.extend(
        [
            images_root / f"{base_name}_leftImg8bit_foggy_beta_0.02.png",
            images_root / f"{base_name}_leftImg8bit_foggy_beta_0.01.png",
            images_root / f"{base_name}_leftImg8bit_foggy_beta_0.005.png",
            images_root / image_rel,
            images_root / image_rel.name,
            images_root / f"{base_name}_leftImg8bit.png",
            images_root / f"{base_name}.png",
        ]
    )

    image_path = image_candidates[0]
    for cand in image_candidates:
        if cand.exists():
            image_path = cand
            break

    def _resolve_gt_file(root: Path, rel_parent: Path, filename: str) -> Path:
        direct_candidates = [root / rel_parent / filename, root / filename]
        for cand in direct_candidates:
            if cand.exists():
                return cand
        matches = root.rglob(filename)
        first = next(matches, None)
        if first is not None:
            return first
        return direct_candidates[0]

    gt_instance_path = _resolve_gt_file(
        gt_instance_root,
        image_rel.parent,
        f"{base_name}_gtFine_instanceIds.png",
    )
    gt_label_path = _resolve_gt_file(
        gt_label_root,
        image_rel.parent,
        f"{base_name}_gtFine_labelIds.png",
    )

    return image_path, gt_instance_path, gt_label_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SAM3 with oracle bboxes from dataset_bboxes.json"
    )
    parser.add_argument(
        "--dataset-bboxes-json",
        type=Path,
        required=True,
        help="Path to dataset_bboxes.json generated in preprocessing phase.",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        required=True,
        help="Root directory for images (keys in JSON are resolved relative to this root).",
    )
    parser.add_argument(
        "--gt-root",
        type=Path,
        default=None,
        help=(
            "Single GT root containing both *_gtFine_instanceIds.png and "
            "*_gtFine_labelIds.png (backward-compatible option)."
        ),
    )
    parser.add_argument(
        "--gt-instance-root",
        type=Path,
        default=None,
        help="GT root for *_gtFine_instanceIds.png files.",
    )
    parser.add_argument(
        "--gt-label-root",
        type=Path,
        default=None,
        help="GT root for *_gtFine_labelIds.png files.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/evaluation_scores_clear.json"),
        help="Path to save evaluation results JSON.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Model device (default: cuda).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Optional local checkpoint path. If omitted, loads from HF defaults.",
    )
    parser.add_argument(
        "--lora-checkpoint-path",
        type=str,
        default=None,
        help="Path to LoRA checkpoint directory containing adapter_model.safetensors/bin.",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=32,
        help="LoRA rank used during finetuning (default: 32).",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=64,
        help="LoRA alpha used during finetuning (default: 64).",
    )
    parser.add_argument(
        "--boundary-thickness",
        type=int,
        default=3,
        help="Boundary thickness for Boundary IoU (default: 3).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    suppress_optional_sam3_postprocess_noise()

    if args.boundary_thickness <= 0:
        raise ValueError("--boundary-thickness must be > 0")
    if not args.dataset_bboxes_json.exists() or not args.dataset_bboxes_json.is_file():
        raise FileNotFoundError(f"dataset_bboxes JSON not found: {args.dataset_bboxes_json}")
    if not args.images_root.exists() or not args.images_root.is_dir():
        raise FileNotFoundError(f"Images root not found: {args.images_root}")

    if args.gt_root is not None:
        maybe_instance = args.gt_root / "instanceIds"
        maybe_label = args.gt_root / "labelIds"
        if maybe_instance.exists() and maybe_label.exists():
            gt_instance_root = maybe_instance
            gt_label_root = maybe_label
        else:
            gt_instance_root = args.gt_root
            gt_label_root = args.gt_root
    else:
        if args.gt_instance_root is None or args.gt_label_root is None:
            raise ValueError(
                "Provide either --gt-root OR both --gt-instance-root and --gt-label-root"
            )
        gt_instance_root = args.gt_instance_root
        gt_label_root = args.gt_label_root

    if not gt_instance_root.exists() or not gt_instance_root.is_dir():
        raise FileNotFoundError(f"GT instance root not found: {gt_instance_root}")
    if not gt_label_root.exists() or not gt_label_root.is_dir():
        raise FileNotFoundError(f"GT label root not found: {gt_label_root}")

    dataset_bboxes: dict[str, dict] = json.loads(args.dataset_bboxes_json.read_text(encoding="utf-8"))

    model = SAM3Inference(
        device=args.device,
        checkpoint_path=args.checkpoint_path,
        lora_checkpoint_path=args.lora_checkpoint_path,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )

    evaluation_results: dict[str, dict] = {}
    all_iou: list[float] = []
    all_biou: list[float] = []
    all_precision: list[float] = []
    all_recall: list[float] = []
    classwise_accumulator: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {
            "iou": [],
            "boundary_iou": [],
            "precision": [],
            "recall": [],
            "sam3_score": [],
        }
    )
    skipped_images: list[str] = []
    skipped_reasons = {
        "missing_image": 0,
        "missing_instance_gt": 0,
        "missing_label_gt": 0,
    }
    skipped_examples: list[dict[str, str]] = []

    for image_name in tqdm(dataset_bboxes.keys(), desc="Evaluating images"):
        image_path, gt_instance_path, gt_label_path = resolve_paths(
            image_key=image_name,
            images_root=args.images_root,
            gt_instance_root=gt_instance_root,
            gt_label_root=gt_label_root,
        )

        missing_any = False
        if not image_path.exists():
            skipped_reasons["missing_image"] += 1
            missing_any = True
        if not gt_instance_path.exists():
            skipped_reasons["missing_instance_gt"] += 1
            missing_any = True
        if not gt_label_path.exists():
            skipped_reasons["missing_label_gt"] += 1
            missing_any = True

        if missing_any:
            skipped_images.append(image_name)
            if len(skipped_examples) < 10:
                skipped_examples.append(
                    {
                        "image_key": image_name,
                        "resolved_image_path": str(image_path),
                        "resolved_instance_gt_path": str(gt_instance_path),
                        "resolved_label_gt_path": str(gt_label_path),
                    }
                )
            continue

        image_np = np.asarray(Image.open(image_path).convert("RGB"))
        gt_instance_mask = np.asarray(Image.open(gt_instance_path))
        gt_label_mask = np.asarray(Image.open(gt_label_path))

        model.set_image(image_np)

        image_results: dict[str, dict] = {}
        for unique_id_str, box_data in dataset_bboxes[image_name].items():
            bbox = [int(v) for v in box_data["bbox_coordinates"]]
            is_thing = bool(box_data["is_thing"])
            base_id = int(box_data["base_pixel_value"])
            unique_id = int(unique_id_str)

            pred_mask, pred_score = model.predict(box=bbox)

            if is_thing:
                gt_mask = gt_instance_mask == unique_id
                pred_eval = pred_mask
            else:
                class_mask = gt_label_mask == base_id
                gt_mask = crop_mask_to_bbox(class_mask, bbox)
                pred_eval = crop_mask_to_bbox(pred_mask, bbox)

            iou_score = calc_iou(pred_eval, gt_mask)
            biou_score = calc_boundary_iou(
                pred_eval,
                gt_mask,
                thickness=args.boundary_thickness,
            )
            precision_score = calc_precision(pred_eval, gt_mask)
            recall_score = calc_recall(pred_eval, gt_mask)

            image_results[unique_id_str] = {
                "class": box_data["class_id"],
                "iou": iou_score,
                "boundary_iou": biou_score,
                "precision": precision_score,
                "recall": recall_score,
                "sam3_score": float(pred_score),
            }

            all_iou.append(iou_score)
            all_biou.append(biou_score)
            all_precision.append(precision_score)
            all_recall.append(recall_score)

            class_name = str(box_data["class_id"])
            classwise_accumulator[class_name]["iou"].append(iou_score)
            classwise_accumulator[class_name]["boundary_iou"].append(biou_score)
            classwise_accumulator[class_name]["precision"].append(precision_score)
            classwise_accumulator[class_name]["recall"].append(recall_score)
            classwise_accumulator[class_name]["sam3_score"].append(float(pred_score))

        evaluation_results[image_name] = image_results

    classwise = {
        class_name: {
            "mean_iou": float(np.mean(stats["iou"])) if stats["iou"] else 0.0,
            "mean_boundary_iou": float(np.mean(stats["boundary_iou"])) if stats["boundary_iou"] else 0.0,
            "mean_precision": float(np.mean(stats["precision"])) if stats["precision"] else 0.0,
            "mean_recall": float(np.mean(stats["recall"])) if stats["recall"] else 0.0,
            "mean_sam3_score": float(np.mean(stats["sam3_score"])) if stats["sam3_score"] else 0.0,
            "num_objects": len(stats["iou"]),
        }
        for class_name, stats in sorted(classwise_accumulator.items(), key=lambda kv: kv[0])
    }

    overall = {
        "mean_iou": float(np.mean(all_iou)) if all_iou else 0.0,
        "mean_boundary_iou": float(np.mean(all_biou)) if all_biou else 0.0,
        "mean_precision": float(np.mean(all_precision)) if all_precision else 0.0,
        "mean_recall": float(np.mean(all_recall)) if all_recall else 0.0,
        "num_objects": len(all_iou),
        "num_images": len(evaluation_results),
        "num_skipped_images": len(skipped_images),
    }

    payload = {
        "dataset_bboxes_json": str(args.dataset_bboxes_json),
        "images_root": str(args.images_root),
        "gt_instance_root": str(gt_instance_root),
        "gt_label_root": str(gt_label_root),
        "boundary_thickness": int(args.boundary_thickness),
        "overall": overall,
        "classwise": classwise,
        "skipped_images": skipped_images,
        "skip_reasons": skipped_reasons,
        "skip_examples": skipped_examples,
        "results": evaluation_results,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)

    print(f"Saved evaluation JSON: {args.output_json}")
    print(f"Objects evaluated: {overall['num_objects']}")
    print(f"Images evaluated: {overall['num_images']}")
    print(f"Skipped images: {overall['num_skipped_images']}")
    print(f"Skip reasons: {skipped_reasons}")
    if skipped_examples:
        print("Sample skipped resolutions (up to 10):")
        for item in skipped_examples[:3]:
            print(f"  - key: {item['image_key']}")
            print(f"    image: {item['resolved_image_path']}")
            print(f"    instance_gt: {item['resolved_instance_gt_path']}")
            print(f"    label_gt: {item['resolved_label_gt_path']}")
    print(f"Mean IoU: {overall['mean_iou']:.6f}")
    print(f"Mean Boundary IoU: {overall['mean_boundary_iou']:.6f}")
    print(f"Mean Precision: {overall['mean_precision']:.6f}")
    print(f"Mean Recall: {overall['mean_recall']:.6f}")


if __name__ == "__main__":
    main()
