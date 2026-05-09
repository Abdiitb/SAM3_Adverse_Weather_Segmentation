from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import json
from pathlib import Path

if __package__:
    from .eval import SAM3SemanticSeg
else:
    from eval import SAM3SemanticSeg

# ---------------------------
# User configuration
# ---------------------------
IMAGES_DIR = "/home/ie643_mindspring/External/datasets/separated_foggy/beta_0.02/train/aachen"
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
SAVE_DIR = "results/semantic_segmentation_masks_foggy_beta_0.02_lora_1"
GENERATION_JSON = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate semantic masks with SAM3")
    parser.add_argument("--images-dir", type=str, default=IMAGES_DIR, help="Directory containing input images.")
    parser.add_argument("--save-dir", type=str, default=SAVE_DIR, help="Directory to save generated masks.")
    parser.add_argument(
        "--generation-json",
        type=str,
        default=GENERATION_JSON,
        help="Optional path to save a JSON summary of the generated masks.",
    )
    parser.add_argument(
        "--lora-checkpoint-path",
        type=str,
        default=None,
        help="Path to a LoRA checkpoint directory containing adapter_model.safetensors or adapter_model.bin.",
    )
    parser.add_argument(
        "--vision-lora-checkpoint-path",
        type=str,
        default=None,
        help="Path to a vision LoRA checkpoint directory (e.g., epoch_xxx/vision_lora).",
    )
    parser.add_argument(
        "--text-lora-checkpoint-path",
        type=str,
        default=None,
        help="Path to a text LoRA checkpoint directory (e.g., epoch_xxx/text_lora).",
    )
    parser.add_argument("--lora-rank", type=int, default=32, help="LoRA rank used during finetuning.")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha used during finetuning.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.images_dir:
        raise ValueError("Set IMAGES_DIR in generate_masks.py before running.")
    if not isinstance(CLASSES, list) or len(CLASSES) == 0:
        raise ValueError("Set CLASSES as a non-empty list in generate_masks.py.")
    if not args.save_dir:
        raise ValueError("Set SAVE_DIR in generate_masks.py before running.")

    images_dir = Path(args.images_dir)
    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    segmenter = SAM3SemanticSeg(
        classes=[str(item) for item in CLASSES],
        save_dir=str(save_dir),
        lora_checkpoint_path=args.lora_checkpoint_path,
        vision_lora_checkpoint_path=args.vision_lora_checkpoint_path,
        text_lora_checkpoint_path=args.text_lora_checkpoint_path,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    generation_results = segmenter.generate_masks_batch(images_dir)

    payload = {
        "images_dir": str(images_dir),
        "save_dir": str(save_dir),
        "classes": [str(item) for item in CLASSES],
        "num_images": len(generation_results),
        "results": generation_results,
    }

    if args.generation_json:
        generation_json_path = Path(args.generation_json)
        generation_json_path.parent.mkdir(parents=True, exist_ok=True)
        with generation_json_path.open("w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)
        print(f"Saved generation summary JSON: {generation_json_path}")

    print(f"Generated masks for {len(generation_results)} images in: {save_dir}")


if __name__ == "__main__":
    main()
