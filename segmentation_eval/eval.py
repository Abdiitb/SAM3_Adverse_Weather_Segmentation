from __future__ import annotations
import re
from pathlib import Path
import numpy as np
from PIL import Image

from tqdm.auto import tqdm
from typing import Iterable
from scipy import ndimage as ndi

class SAM3SemanticSeg:
    def __init__(
        self,
        classes: list,
        save_dir: str,
        lora_checkpoint_path=None,
        vision_lora_checkpoint_path=None,
        text_lora_checkpoint_path=None,
        lora_rank=32,
        lora_alpha=64,
    ):
        self.classes = classes
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        from sam3_app.inference import SAM3Inference

        self.model = SAM3Inference(
            lora_checkpoint_path=lora_checkpoint_path,
            vision_lora_checkpoint_path=vision_lora_checkpoint_path,
            text_lora_checkpoint_path=text_lora_checkpoint_path,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            confidence_threshold=0.2,
        )
        self._save_counter = 0
        self._image_counter = 0

    def generate_masks(self, image, image_name: str | None = None):
        image_np = np.asarray(image)
        if image_np.ndim != 3 or image_np.shape[-1] != 3:
            raise ValueError("Expected an RGB image with shape (H, W, 3).")

        if image_name is None:
            image_folder = f"image_{self._image_counter:05d}"
            self._image_counter += 1
        else:
            image_folder = str(image_name)

        self.model.set_image(image_np)

        generated_masks = {}
        saved_paths = {}
        for class_name in self.classes:
        # for class_name in tqdm(
        #     self.classes,
        #     desc=f"Generating class masks ({image_folder})",
        #     leave=False,
        # ):
            mask = self._generate_mask_for_class(image_np, class_name)
            mask_path = self._save_mask(mask, class_name, image_folder)
            generated_masks[class_name] = mask
            saved_paths[class_name] = str(mask_path)

        return {"masks": generated_masks, "paths": saved_paths}

    def generate_masks_batch(self, images):
        image_items = []
        if isinstance(images, (str, Path)):
            image_dir = Path(images)
            if not image_dir.exists() or not image_dir.is_dir():
                raise ValueError(f"Expected a valid image directory, got: {image_dir}")

            valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
            image_items = sorted(
                [
                    path
                    for path in image_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in valid_exts
                ]
            )
        elif isinstance(images, (list, tuple)):
            image_items = list(images)
        else:
            raise ValueError("Expected images as a directory path, list, or tuple.")

        if len(image_items) == 0:
            return []

        batch_results = []
        for idx, image in enumerate(
            tqdm(image_items, desc="Generating masks for images")
        ):
            if isinstance(image, (str, Path)):
                image_path = Path(image)
                if not image_path.exists() or not image_path.is_file():
                    raise ValueError(f"Image file not found: {image_path}")
                image_obj = Image.open(image_path).convert("RGB")
                result = self.generate_masks(image_obj, image_name=image_path.stem)
                result["image_path"] = str(image_path)
            else:
                result = self.generate_masks(image, image_name=f"image_{idx:05d}")
            batch_results.append(result)

        return batch_results

    def _generate_mask_for_class(self, image, class_id):
        class_name = str(class_id)
        prompt = f"All instances of '{class_name}' in the image"
        masks, _, scores = self.model.predict_text(prompt)

        if len(masks) == 0:
            return np.zeros(image.shape[:2], dtype=bool)

        best_idx = int(np.argmax(scores)) if len(scores) > 0 else 0
        return np.asarray(masks[best_idx]).astype(bool)

    def _save_mask(self, mask, class_id, image_name: str):
        class_name = str(class_id)
        class_dir = self.save_dir / str(image_name)
        class_dir.mkdir(parents=True, exist_ok=True)

        mask_img = (np.asarray(mask).astype(np.uint8) * 255)
        save_path = class_dir / f"mask_{self._save_counter:05d}_{class_name}.png"
        Image.fromarray(mask_img).save(save_path)
        self._save_counter += 1
        return save_path

class SAM3SemanticSegEvaluator:
    def __init__(
        self,
        classes: list,
        class_to_id: dict[str, int],
        id_to_class: dict[int, str],
        boundary_thickness: int = 3,
    ):
        self.classes = classes
        self.class_to_id = class_to_id
        self.id_to_class = id_to_class
        self.boundary_thickness = int(boundary_thickness)

    def _evaluate_mask(self, mask_dir, gt_mask_path):
        mask_dir = Path(mask_dir)
        gt_mask_path = Path(gt_mask_path)

        if not mask_dir.exists() or not mask_dir.is_dir():
            raise ValueError(f"Predicted mask directory not found: {mask_dir}")
        if not gt_mask_path.exists() or not gt_mask_path.is_file():
            raise ValueError(f"GT mask file not found: {gt_mask_path}")

        gt_label_map = np.asarray(Image.open(gt_mask_path).convert("L"))

        metrics = {}
        iou_values = []
        dice_values = []
        boundary_values = []
        valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

        for class_name in tqdm(
            self.classes,
            desc=f"Classes ({mask_dir.name})",
            leave=False,
        ):
            class_id = self.class_to_id[class_name]

            gt_class_mask = gt_label_map == class_id

            pred_candidates = sorted(
                [
                    p
                    for p in mask_dir.iterdir()
                    if p.is_file()
                    and p.suffix.lower() in valid_exts
                    and (
                        p.stem == str(class_name)
                        or p.stem.endswith(f"_{class_name}")
                        or p.stem.startswith(f"{class_name}_")
                    )
                ]
            )

            if len(pred_candidates) == 0:
                pred_class_mask = np.zeros_like(gt_class_mask, dtype=bool)
            elif len(pred_candidates) > 1:
                raise ValueError(
                    f"Expected one predicted mask for class '{class_name}' in {mask_dir}, found {len(pred_candidates)}"
                )
            else:
                pred_class_mask = np.asarray(
                    Image.open(pred_candidates[0]).convert("L")
                ) > 0
                if pred_class_mask.shape != gt_class_mask.shape:
                    pred_class_mask = np.asarray(
                        Image.fromarray(pred_class_mask.astype(np.uint8) * 255).resize(
                            (gt_class_mask.shape[1], gt_class_mask.shape[0]),
                            resample=Image.NEAREST,
                        )
                    ) > 0

            score = self._calc_scores(pred_class_mask, gt_class_mask)
            metrics[class_name] = score
            if score["has_positive_union"]:
                iou_values.append(score["iou"])
                dice_values.append(score["dice"])
                # collect boundary iou if available
                if "boundary_iou" in score:
                    boundary_values.append(score["boundary_iou"])

        metrics["mean"] = {
            "iou": float(np.mean(iou_values)) if len(iou_values) > 0 else 0.0,
            "dice": float(np.mean(dice_values)) if len(dice_values) > 0 else 0.0,
            "boundary_iou": float(np.mean(boundary_values)) if len(boundary_values) > 0 else 0.0,
            "has_positive_union": len(iou_values) > 0,
            "valid_class_count": len(iou_values),
            "total_class_count": len(self.classes),
        }
        return metrics

    def _calc_scores(self, pred_mask, gt_mask):
        pred_mask = np.asarray(pred_mask).astype(bool)
        gt_mask = np.asarray(gt_mask).astype(bool)

        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        pred_sum = pred_mask.sum()
        gt_sum = gt_mask.sum()

        has_positive_union = union > 0
        iou = float(intersection / union) if has_positive_union else 0.0
        dice_den = pred_sum + gt_sum
        dice = float((2 * intersection) / dice_den) if dice_den > 0 else 0.0

        # Boundary IoU: compute boundaries for pred and gt and evaluate IoU on them
        def _boundary_mask(mask: np.ndarray, thickness: int) -> np.ndarray:
            m = mask.astype(bool)
            structure = np.ones((3, 3), dtype=bool)
            eroded = ndi.binary_erosion(m, structure=structure, border_value=0)
            base_boundary = m & (~eroded)

            if thickness <= 1:
                return base_boundary

            return ndi.binary_dilation(
                base_boundary,
                structure=structure,
                iterations=thickness - 1,
                border_value=0,
            )

        pred_b = _boundary_mask(pred_mask, self.boundary_thickness)
        gt_b = _boundary_mask(gt_mask, self.boundary_thickness)
        b_inter = np.logical_and(pred_b, gt_b).sum()
        b_union = np.logical_or(pred_b, gt_b).sum()
        boundary_iou = float(b_inter / b_union) if b_union > 0 else 0.0

        return {
            "iou": iou,
            "dice": dice,
            "has_positive_union": bool(has_positive_union),
            "boundary_iou": boundary_iou,
        }

    def _candidate_gt_stems(self, pred_image_name: str) -> list[str]:
        candidates: list[str] = [pred_image_name]

        no_fog_suffix = re.sub(r"_foggy_beta_[0-9.]+$", "", pred_image_name)
        if no_fog_suffix != pred_image_name:
            candidates.append(no_fog_suffix)

        no_leftimg = re.sub(r"_leftImg8bit$", "", no_fog_suffix)
        if no_leftimg != no_fog_suffix:
            candidates.append(no_leftimg)

        if pred_image_name.endswith("_beta_0") and "_foggy" in pred_image_name:
            no_truncated_fog = pred_image_name.split("_foggy", 1)[0]
            candidates.append(no_truncated_fog)
            no_truncated_leftimg = re.sub(r"_leftImg8bit$", "", no_truncated_fog)
            if no_truncated_leftimg != no_truncated_fog:
                candidates.append(no_truncated_leftimg)

        cityscapes_suffixes = ["_gtFine_labelIds", "_gtFine_labelTrainIds"]
        expanded_candidates: list[str] = []
        for name in candidates:
            if not name:
                continue
            expanded_candidates.append(name)
            for suffix in cityscapes_suffixes:
                expanded_candidates.append(f"{name}{suffix}")

        unique_candidates = []
        for name in expanded_candidates:
            if name and name not in unique_candidates:
                unique_candidates.append(name)
        return unique_candidates

    def evaluate_masks(self, masks, gt_masks):
        pred_root = Path(masks)
        gt_root = Path(gt_masks)

        if not pred_root.exists() or not pred_root.is_dir():
            raise ValueError(f"Predicted masks root not found: {pred_root}")
        if not gt_root.exists() or not gt_root.is_dir():
            raise ValueError(f"GT masks root not found: {gt_root}")

        valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        image_dirs = sorted([p for p in pred_root.iterdir() if p.is_dir()])

        gt_by_stem: dict[str, list[Path]] = {}
        for gt_file in gt_root.iterdir():
            if not gt_file.is_file() or gt_file.suffix.lower() not in valid_exts:
                continue
            gt_by_stem.setdefault(gt_file.stem, []).append(gt_file)

        results = []
        overall_iou = []
        overall_dice = []
        overall_boundary = []
        classwise_iou_values: dict[str, list[float]] = {
            class_name: [] for class_name in self.classes
        }
        classwise_boundary_values: dict[str, list[float]] = {
            class_name: [] for class_name in self.classes
        }

        for image_dir in tqdm(image_dirs, desc="Evaluating semantic masks"):
            image_name = image_dir.name
            gt_stems = self._candidate_gt_stems(image_name)
            gt_candidates = []
            for stem in gt_stems:
                gt_candidates.extend(gt_by_stem.get(stem, []))

            if gt_candidates:
                gt_candidates = sorted(set(gt_candidates), key=lambda p: str(p))

            if len(gt_candidates) == 0:
                raise FileNotFoundError(
                    f"GT mask not found for image '{image_name}' in {gt_root}"
                )
            if len(gt_candidates) > 1:
                raise ValueError(
                    f"Multiple GT masks found for image '{image_name}' in {gt_root}"
                )

            image_metrics = self._evaluate_mask(image_dir, gt_candidates[0])
            results.append(
                {
                    "image_name": image_name,
                    "pred_dir": str(image_dir),
                    "gt_mask": str(gt_candidates[0]),
                    "metrics": image_metrics,
                }
            )
            if image_metrics["mean"]["has_positive_union"]:
                overall_iou.append(image_metrics["mean"]["iou"])
                overall_dice.append(image_metrics["mean"]["dice"])
                # overall boundary iou if available
                if "boundary_iou" in image_metrics["mean"]:
                    overall_boundary.append(image_metrics["mean"]["boundary_iou"])

            for class_name in self.classes:
                class_score = image_metrics.get(class_name, {})
                if class_score.get("has_positive_union", False):
                    classwise_iou_values[class_name].append(class_score["iou"])
                    if "boundary_iou" in class_score:
                        classwise_boundary_values[class_name].append(class_score["boundary_iou"])

        classwise_iou = {
            class_name: {
                "mean_iou": float(np.mean(values)) if len(values) > 0 else 0.0,
                "valid_image_count": len(values),
                "total_image_count": len(results),
            }
            for class_name, values in classwise_iou_values.items()
        }

        # attach classwise boundary IoU statistics alongside classwise IoU
        classwise_boundary = {
            class_name: {
                "mean_boundary_iou": float(np.mean(values)) if len(values) > 0 else 0.0,
                "valid_image_count": len(values),
                "total_image_count": len(results),
            }
            for class_name, values in classwise_boundary_values.items()
        }

        return {
            "num_images": len(results),
            "results": results,
            "overall": {
                "mean_iou": float(np.mean(overall_iou)) if len(overall_iou) > 0 else 0.0,
                "mean_dice": float(np.mean(overall_dice)) if len(overall_dice) > 0 else 0.0,
                "valid_image_count": len(overall_iou),
                "total_image_count": len(results),
                "classwise_iou": classwise_iou,
                "classwise_boundary_iou": classwise_boundary,
                "mean_boundary_iou": float(np.mean(overall_boundary)) if len(overall_boundary) > 0 else 0.0,
            },
        }

    def evaluate(self, masks, gt_masks):
        masks_path = Path(masks)
        gt_path = Path(gt_masks)

        if masks_path.is_dir() and gt_path.is_file():
            return self._evaluate_mask(masks_path, gt_path)
        if masks_path.is_dir() and gt_path.is_dir():
            return self.evaluate_masks(masks_path, gt_path)

        raise ValueError(
            "Unsupported input format. Use (pred_image_dir, gt_mask_file) or (pred_root_dir, gt_root_dir)."
        )
