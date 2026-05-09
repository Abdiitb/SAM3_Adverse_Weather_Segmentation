from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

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


def init_instance_counters() -> dict[str, int]:
    # Start from 1 so first ID is e.g. 7001 for class 7 (used for 'stuff')
    return {class_name: 1 for class_name in CLASS_TO_ID}


def clip_box(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    padding: int,
    padding_ratio: float,
    img_width: int,
    img_height: int,
) -> list[int]:
    box_w = float(xmax) - float(xmin)
    box_h = float(ymax) - float(ymin)
    max_dimension = max(box_w, box_h)
    dynamic_pad = int(round(max_dimension * padding_ratio))
    effective_pad = max(int(padding), dynamic_pad)

    x0 = max(0, int(round(xmin)) - effective_pad)
    y0 = max(0, int(round(ymin)) - effective_pad)
    x1 = min(img_width - 1, int(round(xmax)) + effective_pad)
    y1 = min(img_height - 1, int(round(ymax)) + effective_pad)
    return [x0, y0, x1, y1]


def extract_bboxes_for_image_json(
    polygon_json_path: Path,
    instance_mask: np.ndarray,
    padding: int,
    padding_ratio: float,
    img_width: int,
    img_height: int,
) -> dict[str, dict]:
    cityscapes_data = json.loads(polygon_json_path.read_text(encoding="utf-8"))
    image_dict: dict[str, dict] = {}
    instance_counters = init_instance_counters()

    for obj in cityscapes_data.get("objects", []):
        class_name = obj.get("label")
        if class_name not in CLASS_TO_ID:
            continue

        polygon_points = obj.get("polygon", [])
        if not polygon_points:
            continue

        x_coords = [point[0] for point in polygon_points]
        y_coords = [point[1] for point in polygon_points]
        if len(x_coords) == 0 or len(y_coords) == 0:
            continue

        base_id = CLASS_TO_ID[class_name]
        is_thing = bool(base_id >= 24)

        bbox = clip_box(
            xmin=min(x_coords),
            ymin=min(y_coords),
            xmax=max(x_coords),
            ymax=max(y_coords),
            padding=padding,
            padding_ratio=padding_ratio,
            img_width=img_width,
            img_height=img_height,
        )

        x0, y0, x1, y1 = bbox

        if is_thing:
            # --- DYNAMIC ID DISCOVERY FOR "THINGS" ---
            # Slice the mask using the bbox. Note: y1 and x1 are inclusive from clip_box
            cropped_mask = instance_mask[y0 : y1 + 1, x0 : x1 + 1]
            
            # Find pixels matching this class
            valid_pixels = cropped_mask[(cropped_mask // 1000) == base_id]
            
            if len(valid_pixels) == 0:
                # Fully occluded in the rendered PNG. Skip it.
                continue
                
            # Find the most frequent instance ID
            unique_vals, counts = np.unique(valid_pixels, return_counts=True)
            true_instance_id = int(unique_vals[np.argmax(counts)])
            unique_polygon_id = true_instance_id
        else:
            # --- SEQUENTIAL ID FOR "STUFF" ---
            current_count = instance_counters[class_name]
            unique_polygon_id = (base_id * 1000) + current_count
            instance_counters[class_name] = current_count + 1

        # Save to dictionary using the dynamically found or generated ID
        image_dict[str(unique_polygon_id)] = {
            "bbox_coordinates": bbox,
            "class_id": class_name,
            "base_pixel_value": int(base_id),
            "is_thing": is_thing,
        }

    return image_dict


def collect_polygon_jsons(json_dir: Path) -> list[Path]:
    if not json_dir.exists() or not json_dir.is_dir():
        raise FileNotFoundError(f"JSON directory not found: {json_dir}")

    json_paths = [
        p for p in sorted(json_dir.rglob("*_gtFine_polygons.json")) if p.is_file()
    ]
    if len(json_paths) == 0:
        raise RuntimeError(f"No '*_gtFine_polygons.json' files found under: {json_dir}")
    return json_paths


def json_path_to_image_key(json_path: Path, json_dir: Path) -> str:
    rel = json_path.relative_to(json_dir)
    rel_str = str(rel)
    if rel_str.endswith("_gtFine_polygons.json"):
        return rel_str.replace("_gtFine_polygons.json", "_leftImg8bit.png")
    return f"{rel.with_suffix('')}_leftImg8bit.png"


def json_path_to_instance_path(json_path: Path, json_dir: Path, gt_instance_dir: Path) -> Path:
    rel = json_path.relative_to(json_dir)
    # Replaces the JSON suffix with the instanceIds suffix
    name = rel.name.replace("_gtFine_polygons.json", "_gtFine_instanceIds.png")
    return gt_instance_dir / rel.parent / name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract all-class instance bboxes from Cityscapes polygon JSON files."
    )
    parser.add_argument(
        "--json-dir",
        type=Path,
        required=True,
        help="Directory containing polygon JSON files (e.g., *_gtFine_polygons.json).",
    )
    parser.add_argument(
        "--gt-instance-dir",
        type=Path,
        required=True,
        help="Directory containing the *_gtFine_instanceIds.png files.",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=3,
        help="Minimum padding applied to each bbox (default: 3).",
    )
    parser.add_argument(
        "--padding-ratio",
        type=float,
        default=0.2,
        help="Dynamic padding ratio based on max(bbox_width, bbox_height) (default: 0.2).",
    )
    parser.add_argument(
        "--img-width",
        type=int,
        default=2048,
        help="Image width for clipping bbox coordinates (default: 2048).",
    )
    parser.add_argument(
        "--img-height",
        type=int,
        default=1024,
        help="Image height for clipping bbox coordinates (default: 1024).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/dataset_bboxes.json"),
        help="Output JSON path (default: results/dataset_bboxes.json).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.padding < 0:
        raise ValueError("--padding must be >= 0")
    if args.padding_ratio < 0:
        raise ValueError("--padding-ratio must be >= 0")
    if args.img_width <= 0 or args.img_height <= 0:
        raise ValueError("--img-width and --img-height must be > 0")

    json_paths = collect_polygon_jsons(args.json_dir)

    dataset_bbox_dict: dict[str, dict] = {}
    skipped_instances_total = 0

    for polygon_file_path in json_paths:
        image_key = json_path_to_image_key(polygon_file_path, args.json_dir)
        instance_path = json_path_to_instance_path(polygon_file_path, args.json_dir, args.gt_instance_dir)

        if not instance_path.exists():
            print(f"Warning: Instance mask not found for {polygon_file_path.name}, skipping image.")
            continue

        # Load as int32 to safely perform (pixel // 1000) mathematical operations later
        instance_mask = np.asarray(Image.open(instance_path), dtype=np.int32)

        image_dict = extract_bboxes_for_image_json(
            polygon_json_path=polygon_file_path,
            instance_mask=instance_mask,
            padding=args.padding,
            padding_ratio=args.padding_ratio,
            img_width=args.img_width,
            img_height=args.img_height,
        )

        dataset_bbox_dict[image_key] = image_dict

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as file_pointer:
        json.dump(dataset_bbox_dict, file_pointer, indent=2)

    print(f"Saved bbox JSON: {args.output_json}")
    print(f"JSON files scanned: {len(json_paths)}")
    print(f"Images written: {len(dataset_bbox_dict)}")


if __name__ == "__main__":
    main()
