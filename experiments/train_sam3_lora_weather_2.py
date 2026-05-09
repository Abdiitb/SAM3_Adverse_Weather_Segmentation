from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import argparse
import importlib
import math
import random
import re
from importlib.resources import files
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm.auto import tqdm

from sam3 import build_sam3_image_model
from sam3.model.data_misc import FindStage

from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt


CITYSCAPES_ID_TO_NAME = {
    7: "road",
    8: "sidewalk",
    11: "building",
    12: "wall",
    13: "fence",
    17: "pole",
    19: "traffic light",
    20: "traffic sign",
    21: "vegetation",
    22: "terrain",
    23: "sky",
    24: "person",
    25: "rider",
    26: "car",
    27: "truck",
    28: "bus",
    31: "train",
    32: "motorcycle",
    33: "bicycle",
}


PROMPT_TEMPLATES = [
    "a street scene with {name}",
    "a photo of {name} on a city street",
    "an urban driving scene showing {name}",
    "a clear image of {name} in traffic",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAM3 LoRA weather fine-tuning (enhanced)")
    parser.add_argument("--images-root", type=Path,
                        default=Path("dataset/cityscapes/images/aachen"))
    parser.add_argument("--gt-root", type=Path,
                        default=Path("dataset/cityscapes/masks/aachen"))
    parser.add_argument("--checkpoint-path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--backward-per-class", action=argparse.BooleanOptionalAction, default=True,
                        help="Backprop each class prompt immediately to release decoder activations sooner.")
    parser.add_argument("--empty-cache-every", type=int, default=1,
                        help="Call torch.cuda.empty_cache() every N optimizer steps. Set <=0 to disable.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=None,
                        help="Defaults to rank (scaling=1.0).")
    parser.add_argument("--vision-lora-last-layers", type=int, default=4,
                        help="Apply vision LoRA only to the final N image encoder blocks.")
    parser.add_argument("--text-lora-last-layers", type=int, default=4,
                        help="Apply text LoRA only to the final N text encoder blocks.")
    parser.add_argument("--edge-weight", type=float, default=5.0)
    parser.add_argument("--lambda-consistency", type=float, default=0.3)
    parser.add_argument("--lambda-reg", type=float, default=0.3)
    parser.add_argument("--fog-weight", type=float, default=0.25)
    parser.add_argument("--rain-weight", type=float, default=0.25)
    parser.add_argument("--night-weight", type=float, default=0.25)
    parser.add_argument("--snow-weight", type=float, default=0.25)
    parser.add_argument("--haze-weight", type=float, default=0.0)
    parser.add_argument("--low-contrast-weight", type=float, default=0.0)
    parser.add_argument("--combined-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/lora_weather_finetune_enhanced"))
    parser.add_argument("--visualize-batch", action="store_true")
    parser.add_argument("--num-viz-batches", type=int, default=1)
    parser.add_argument("--viz-only", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_image_tensor_01(image_pil: Image.Image, resolution: int) -> torch.Tensor:
    image_np = np.asarray(image_pil.convert("RGB"), dtype=np.float32) / 255.0
    image = torch.from_numpy(image_np).permute(2, 0, 1)
    image = F.interpolate(
        image.unsqueeze(0),
        size=(resolution, resolution),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    return image.clamp(0.0, 1.0)


def normalize_for_sam(image_tensor_01: torch.Tensor) -> torch.Tensor:
    return (image_tensor_01 - 0.5) / 0.5


def resize_binary_mask(mask_hw: torch.Tensor, resolution: int, device: torch.device) -> torch.Tensor:
    mask = mask_hw.to(device=device, dtype=torch.float32)[None, None, ...]
    mask = F.interpolate(mask, size=(resolution, resolution), mode="nearest")
    return mask[0]


def build_prompt(class_name: str, class_id: int) -> str:
    template = PROMPT_TEMPLATES[class_id % len(PROMPT_TEMPLATES)]
    return template.format(name=class_name)


class CityscapesClearDataset(Dataset):
    def __init__(self, images_root: Path, gt_root: Path, class_map: dict[int, str]) -> None:
        self.images_root = images_root
        self.gt_root = gt_root
        self.class_map = class_map
        self.image_paths = sorted([p for p in images_root.iterdir()
                                   if p.is_file() and p.suffix.lower() == ".png"] )
        if len(self.image_paths) == 0:
            raise ValueError(f"No .png images found in {images_root}")

    def __len__(self) -> int:
        return len(self.image_paths)

    @staticmethod
    def _base_name(stem: str) -> str:
        if stem.endswith("_leftImg8bit"):
            return stem[: -len("_leftImg8bit")]
        return stem

    def _resolve_gt(self, image_path: Path) -> Path:
        base = self._base_name(image_path.stem).split("_leftImg8bit")[0]
        candidates = [
            self.gt_root / f"{base}_leftImg8bit_foggy_beta_0.02.png",
            self.gt_root / f"{base}_leftImg8bit_foggy_beta_0.01.png",
            self.gt_root / f"{base}_leftImg8bit_foggy_beta_0.005.png",
            self.gt_root / f"{base}_leftImg8bit.png",
            self.gt_root / f"{base}.png",
            self.gt_root / f"{base}_gtFine_labelIds.png",
            self.gt_root / f"{base}_gtFine_instanceIds.png",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"GT not found for image: {image_path.name}. Tried: {[c.name for c in candidates]}"
        )

    def __getitem__(self, index: int):
        image_path = self.image_paths[index]
        gt_path = self._resolve_gt(image_path)

        clear_image = Image.open(image_path).convert("RGB")
        semantic_map = np.asarray(Image.open(gt_path))
        if semantic_map.ndim == 3:
            semantic_map = semantic_map[..., 0]

        valid_ids = [int(v) for v in np.unique(semantic_map) if int(v) in self.class_map]

        text_prompts: list[str] = []
        gt_masks: list[torch.Tensor] = []
        class_ids: list[int] = []
        for class_id in valid_ids:
            # text_prompts.append(build_prompt(self.class_map[class_id], class_id))
            text_prompts.append(self.class_map[class_id])  # also include simple class name as prompt
            gt_masks.append(torch.from_numpy((semantic_map == class_id).astype(np.float32)))
            class_ids.append(class_id)
        return {
            "image": clear_image,
            "prompts": text_prompts,
            "gt_masks": gt_masks,
            "class_ids": class_ids,
            "image_path": str(image_path),
            "gt_path": str(gt_path),
        }


def generate_linear_depth_map(height: int, width: int, device: torch.device) -> torch.Tensor:
    y = torch.linspace(1.0, 0.0, steps=height, device=device)
    return y.view(1, height, 1).expand(1, height, width)


def directional_rain_kernel(length: int = 13, device: torch.device | None = None) -> torch.Tensor:
    kernel = torch.zeros((length, length), device=device)
    for idx in range(length):
        col = max(0, min(length - 1, idx - length // 4))
        kernel[idx, col] = 1.0
    return kernel / kernel.sum().clamp_min(1.0)


def simulate_fog(clear_tensor: torch.Tensor) -> torch.Tensor:
    _, height, width = clear_tensor.shape
    device = clear_tensor.device
    # Reduced intensity range to avoid extreme synthetic-to-real gap
    beta = random.uniform(0.5, 1.8)
    depth = generate_linear_depth_map(height, width, device)
    transmission = torch.exp(-beta * depth)
    atmosphere = random.uniform(0.80, 0.95)
    augmented = clear_tensor * transmission + atmosphere * (1.0 - transmission)
    noise = torch.randn_like(augmented) * 0.01
    return (augmented + noise).clamp(0.0, 1.0)


def simulate_night(clear_tensor: torch.Tensor) -> torch.Tensor:
    gamma = random.uniform(1.5, 3.0)
    darkened = clear_tensor.clamp(0.0, 1.0).pow(gamma)
    noise = torch.randn_like(darkened) * 0.03
    return (darkened + noise).clamp(0.0, 1.0)


def simulate_rain(clear_tensor: torch.Tensor) -> torch.Tensor:
    _, height, width = clear_tensor.shape
    device = clear_tensor.device
    rain_layer = (torch.rand((1, height, width), device=device) < 0.03).float()
    kernel = directional_rain_kernel(length=13, device=device)
    streaks = F.conv2d(
        rain_layer.unsqueeze(0),
        kernel.view(1, 1, kernel.shape[0], kernel.shape[1]),
        padding=kernel.shape[0] // 2,
    ).squeeze(0)
    streaks = streaks.expand(3, height, width)
    return (clear_tensor * 0.85 + streaks).clamp(0.0, 1.0)


def simulate_snow(clear_tensor: torch.Tensor) -> torch.Tensor:
    _, height, width = clear_tensor.shape
    device = clear_tensor.device
    brightened = clear_tensor * 1.2
    dense_noise = torch.rand((1, height, width), device=device)
    blurred = F.avg_pool2d(dense_noise.unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze(0)
    particles = (blurred > 0.6).float().expand(3, height, width)
    return (brightened * (1.0 - particles) + particles).clamp(0.0, 1.0)


def simulate_haze(clear_tensor: torch.Tensor) -> torch.Tensor:
    haze_density = random.uniform(0.2, 0.5)
    atmosphere = random.uniform(0.85, 1.0)
    return (clear_tensor * (1.0 - haze_density) + atmosphere * haze_density).clamp(0.0, 1.0)


def simulate_low_contrast(clear_tensor: torch.Tensor) -> torch.Tensor:
    factor = random.uniform(0.4, 0.8)
    mean = clear_tensor.mean()
    return ((clear_tensor - mean) * factor + mean).clamp(0.0, 1.0)


def simulate_combined(clear_tensor: torch.Tensor) -> torch.Tensor:
    options = [simulate_fog, simulate_night, simulate_rain, simulate_snow,
               simulate_haze, simulate_low_contrast]
    for fn in random.sample(options, 2):
        clear_tensor = fn(clear_tensor)
    return clear_tensor.clamp(0.0, 1.0)


def sample_weather(clear_tensor: torch.Tensor, weights: dict[str, float]) -> torch.Tensor:
    weather_fns = {
        "fog": simulate_fog,
        "night": simulate_night,
        "rain": simulate_rain,
        "snow": simulate_snow,
        "haze": simulate_haze,
        "low_contrast": simulate_low_contrast,
        "combined": simulate_combined,
    }
    conditions = list(weather_fns.keys())
    probs = [max(0.0, weights.get(c, 0.0)) for c in conditions]
    total = sum(probs)
    if total <= 0.0:
        probs = [1.0 / len(conditions)] * len(conditions)
    else:
        probs = [p / total for p in probs]

    chosen = random.choices(conditions, weights=probs, k=1)[0]
    return weather_fns[chosen](clear_tensor)


def compute_boundary_loss(predicted_logits: torch.Tensor,
                          binary_gt_mask: torch.Tensor,
                          edge_weight: float = 5.0) -> torch.Tensor:
    base_loss = F.binary_cross_entropy_with_logits(
        predicted_logits,
        binary_gt_mask,
        reduction="none",
    )
    dilated_mask = F.max_pool2d(binary_gt_mask.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
    boundary_pixels = (dilated_mask - binary_gt_mask).clamp_min(0.0)
    weight_matrix = torch.where(boundary_pixels > 0,
                                torch.full_like(binary_gt_mask, edge_weight),
                                torch.ones_like(binary_gt_mask))
    return (base_loss * weight_matrix).mean()


def dice_loss(predicted_logits: torch.Tensor, binary_gt_mask: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    pred_prob = torch.sigmoid(predicted_logits)
    intersection = (pred_prob * binary_gt_mask).sum()
    return 1.0 - (2.0 * intersection + smooth) / (pred_prob.sum() + binary_gt_mask.sum() + smooth)


def segmentation_loss(predicted_logits: torch.Tensor,
                      binary_gt_mask: torch.Tensor,
                      edge_weight: float) -> torch.Tensor:
    return compute_boundary_loss(predicted_logits, binary_gt_mask, edge_weight=edge_weight) + \
        dice_loss(predicted_logits, binary_gt_mask)


def feature_cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1).mean()


def compute_iou(predicted_logits: torch.Tensor,
                binary_gt_mask: torch.Tensor,
                threshold: float = 0.5) -> float:
    pred_binary = (torch.sigmoid(predicted_logits) > threshold).float()
    intersection = (pred_binary * binary_gt_mask).sum().item()
    union = (pred_binary + binary_gt_mask).clamp_max(1.0).sum().item()
    return intersection / max(union, 1.0)


def build_find_stage(device: torch.device) -> FindStage:
    return FindStage(
        img_ids=torch.tensor([0, 1], device=device, dtype=torch.long),
        text_ids=torch.tensor([0, 1], device=device, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )


def clear_cuda_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


def best_query_mask_logits(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    pred_logits = outputs["pred_logits"].squeeze(-1)
    pred_masks = outputs["pred_masks"]
    best_idx = pred_logits.argmax(dim=1)
    batch_idx = torch.arange(pred_masks.shape[0], device=pred_masks.device)
    return pred_masks[batch_idx, best_idx]


def freeze_all_params(model: torch.nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False


def _select_lora_targets(module_names: list[str], preferred: list[str], fallback: list[str]) -> list[str]:
    if all(any(name.endswith(target) for name in module_names) for target in preferred):
        return preferred
    if all(any(name.endswith(target) for name in module_names) for target in fallback):
        print(f"[LoRA] Falling back to targets: {fallback}")
        return fallback
    raise ValueError(
        "Could not find suitable LoRA target modules. "
        f"Tried {preferred} and {fallback}."
    )


def _select_lora_targets_any(module_names: list[str], candidates: list[str]) -> list[str]:
    found = [name for name in candidates if any(mod.endswith(name) for mod in module_names)]
    if not found:
        raise ValueError(
            "Could not find any LoRA target modules. "
            f"Tried {candidates}."
        )
    if len(found) < len(candidates):
        missing = set(candidates) - set(found)
        print(f"[LoRA] Warning: missing targets skipped: {sorted(missing)}")
    return found


def _select_last_layer_lora_targets(
    module_names: list[str],
    layer_regex: str,
    target_suffixes: list[str],
    last_layers: int,
    label: str,
) -> tuple[list[str], list[int]]:
    if last_layers <= 0:
        raise ValueError(f"--{label}-lora-last-layers must be > 0")

    layer_pattern = re.compile(layer_regex)
    layer_indices = sorted(
        {
            int(match.group(1))
            for name in module_names
            for match in [layer_pattern.search(name)]
            if match is not None
        }
    )
    if not layer_indices:
        raise ValueError(f"Could not infer {label} encoder layer indices from module names.")

    selected_layers = layer_indices[-last_layers:]
    selected_layer_set = set(selected_layers)
    targets = []
    for name in module_names:
        match = layer_pattern.search(name)
        if match is None or int(match.group(1)) not in selected_layer_set:
            continue
        if any(name.endswith(suffix) for suffix in target_suffixes):
            targets.append(name)

    if not targets:
        raise ValueError(
            f"Could not find {label} LoRA targets in final layers {selected_layers}. "
            f"Tried suffixes: {target_suffixes}."
        )
    return targets, selected_layers


def inject_lora_into_vision(
    model: torch.nn.Module,
    rank: int,
    alpha: int,
    last_layers: int,
) -> torch.nn.Module:
    try:
        peft_module = importlib.import_module("peft")
    except ImportError as exc:
        raise ImportError("Missing dependency 'peft'. Install it with: pip install peft") from exc

    vision_backbone = model.backbone.vision_backbone
    module_names = [name for name, _ in vision_backbone.named_modules()]
    selected_suffixes = _select_lora_targets(
        module_names,
        preferred=["q_proj", "k_proj", "v_proj"],
        fallback=["qkv", "proj"],
    )
    selected_targets, selected_layers = _select_last_layer_lora_targets(
        module_names=module_names,
        layer_regex=r"(?:^|\.)blocks\.(\d+)(?:\.|$)",
        target_suffixes=selected_suffixes,
        last_layers=last_layers,
        label="vision",
    )

    lora_cfg = peft_module.LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=selected_targets,
        bias="none",
    )
    model.backbone.vision_backbone = peft_module.get_peft_model(vision_backbone, lora_cfg)
    print(
        f"[LoRA] Vision layers: {selected_layers} | target count={len(selected_targets)} | "
        f"suffixes={selected_suffixes} | rank={rank} | alpha={alpha}"
    )
    return model


def inject_lora_into_text(
    model: torch.nn.Module,
    rank: int,
    alpha: int,
    last_layers: int,
) -> torch.nn.Module:
    try:
        peft_module = importlib.import_module("peft")
    except ImportError as exc:
        raise ImportError("Missing dependency 'peft'. Install it with: pip install peft") from exc

    text_backbone = model.backbone.language_backbone
    module_names = [name for name, _ in text_backbone.named_modules()]
    # Text encoder uses nn.MultiheadAttention (no q_proj/k_proj/v_proj modules).
    # Target the final transformer blocks only: attention out_proj and MLP layers.
    selected_suffixes = _select_lora_targets_any(
        module_names,
        candidates=["out_proj", "c_fc", "c_proj"],
    )
    selected_targets, selected_layers = _select_last_layer_lora_targets(
        module_names=module_names,
        layer_regex=r"(?:^|\.)resblocks\.(\d+)(?:\.|$)",
        target_suffixes=selected_suffixes,
        last_layers=last_layers,
        label="text",
    )

    lora_cfg = peft_module.LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=selected_targets,
        bias="none",
    )
    model.backbone.language_backbone = peft_module.get_peft_model(text_backbone, lora_cfg)
    print(
        f"[LoRA] Text layers: {selected_layers} | target count={len(selected_targets)} | "
        f"suffixes={selected_suffixes} | rank={rank} | alpha={alpha}"
    )
    return model


def enable_lora_params(model: torch.nn.Module) -> int:
    count = 0
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad_(True)
            count += 1
    return count


def count_trainable_params(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def collate_single(batch: list[dict]) -> dict:
    return batch[0]


def visualize_batch(dataloader: DataLoader,
                    resolution: int,
                    max_batches: int = 1,
                    seed: int | None = None,
                    save_dir: Path | None = None) -> None:
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    if save_dir is None:
        save_dir = Path("results/lora_weather_finetune_enhanced/visualize_batch")
    save_dir.mkdir(parents=True, exist_ok=True)

    batches_shown = 0
    for sample in dataloader:
        clear_01 = prepare_image_tensor_01(sample["image"], resolution)
        adverse_01 = sample_weather(clear_01, weights={
            "fog": 1.0, "night": 1.0, "rain": 1.0, "snow": 1.0,
            "haze": 1.0, "low_contrast": 1.0, "combined": 1.0,
        })

        clear_np = clear_01.permute(1, 2, 0).cpu().numpy()
        adverse_np = adverse_01.permute(1, 2, 0).cpu().numpy()

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(clear_np)
        axes[0].set_title("Clear (0-1 range)")
        axes[0].axis("off")

        axes[1].imshow(adverse_np)
        axes[1].set_title("Adverse (0-1 range)")
        axes[1].axis("off")

        image_name = Path(sample.get("image_path", "unknown")).name
        fig.suptitle(f"Batch sanity check: {image_name}")
        plt.tight_layout()
        out_path = save_dir / f"viz_batch_{batches_shown:03d}_{Path(image_name).stem}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(
            f"[visualize_batch] clear range=({clear_01.min().item():.4f}, {clear_01.max().item():.4f}) | "
            f"adverse range=({adverse_01.min().item():.4f}, {adverse_01.max().item():.4f}) | "
            f"saved={out_path}"
        )

        batches_shown += 1
        if batches_shown >= max_batches:
            break


def build_scheduler(optimizer: torch.optim.Optimizer,
                    warmup_steps: int,
                    total_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def forward_sample(sample: dict,
                   model: torch.nn.Module,
                   frozen_ref: torch.nn.Module,
                   find_input: FindStage,
                   weights: dict[str, float],
                   args: argparse.Namespace,
                   device: torch.device) -> tuple[torch.Tensor | None, float, float]:
    prompts: list[str] = sample["prompts"]
    gt_masks: list[torch.Tensor] = sample["gt_masks"]

    if len(prompts) == 0:
        return None, 0.0, 0.0

    clear_img_01 = prepare_image_tensor_01(sample["image"], args.resolution).to(device)
    adverse_img_01 = sample_weather(clear_img_01, weights)

    clear_img = normalize_for_sam(clear_img_01)
    adverse_img = normalize_for_sam(adverse_img_01)

    image_batch = torch.stack([clear_img, adverse_img], dim=0)
    backbone_out_images = model.backbone.forward_image(image_batch)

    feat_key = "vision_features" if "vision_features" in backbone_out_images else list(backbone_out_images.keys())[-1]
    vision_feats = backbone_out_images[feat_key]
    clear_feats = vision_feats[0:1]
    adverse_feats = vision_feats[1:2]

    loss_consistency = feature_cosine_distance(clear_feats, adverse_feats)

    with torch.no_grad():
        ref_out = frozen_ref.backbone.forward_image(adverse_img.unsqueeze(0))
        ref_feat_key = "vision_features" if "vision_features" in ref_out else list(ref_out.keys())[-1]
        ref_feats = ref_out[ref_feat_key]
    loss_reg = feature_cosine_distance(adverse_feats, ref_feats)

    loss_aux = args.lambda_consistency * loss_consistency + args.lambda_reg * loss_reg
    del ref_out, ref_feats

    accumulated_loss = torch.zeros((), device=device)
    total_iou = 0.0
    num_classes = len(prompts)
    backward_per_class = args.backward_per_class and torch.is_grad_enabled()

    for class_idx, prompt in enumerate(prompts):
        gt_mask = resize_binary_mask(gt_masks[class_idx], args.resolution, device)

        text_outputs = model.backbone.forward_text([prompt, prompt], device=device)
        backbone_out = dict(backbone_out_images)
        backbone_out.update(text_outputs)

        geometric_prompt = model._get_dummy_prompt(num_prompts=2)
        clear_cuda_cache(device)
        outputs = model.forward_grounding(
            backbone_out=backbone_out,
            find_input=find_input,
            find_target=None,
            geometric_prompt=geometric_prompt,
        )

        pred_mask_logits = best_query_mask_logits(outputs)
        pred_mask_logits = F.interpolate(
            pred_mask_logits.unsqueeze(1),
            size=(args.resolution, args.resolution),
            mode="bilinear",
            align_corners=False,
        )

        clear_pred = pred_mask_logits[0]
        adverse_pred = pred_mask_logits[1]

        loss_clear = segmentation_loss(clear_pred, gt_mask, edge_weight=args.edge_weight)
        loss_adverse = segmentation_loss(adverse_pred, gt_mask, edge_weight=args.edge_weight)
        # Slightly emphasize adverse condition
        step_loss = 0.3 * loss_clear + 0.7 * loss_adverse
        class_loss = step_loss / num_classes

        if backward_per_class:
            loss_to_backward = class_loss
            is_last_class = class_idx == num_classes - 1
            if is_last_class:
                loss_to_backward = loss_to_backward + loss_aux
            loss_to_backward.backward(retain_graph=not is_last_class)
            accumulated_loss = accumulated_loss + class_loss.detach()
        else:
            accumulated_loss = accumulated_loss + class_loss

        with torch.no_grad():
            total_iou += compute_iou(adverse_pred, gt_mask)

        del (
            gt_mask,
            text_outputs,
            backbone_out,
            geometric_prompt,
            outputs,
            pred_mask_logits,
            clear_pred,
            adverse_pred,
            loss_clear,
            loss_adverse,
            step_loss,
            class_loss,
        )
        if backward_per_class:
            del loss_to_backward
        clear_cuda_cache(device)

    total_loss = accumulated_loss + loss_aux.detach() if backward_per_class else accumulated_loss + loss_aux
    mean_iou = total_iou / max(1, num_classes)

    return total_loss, float(total_loss.detach().cpu().item()), mean_iou


def run_dry_run_sanity_check(model: torch.nn.Module,
                             device: torch.device,
                             resolution: int,
                             find_input: FindStage) -> None:
    print("\n" + "=" * 50)
    print("RUNNING PRE-TRAINING DRY RUN SANITY CHECK")
    print("=" * 50)

    model.eval()
    model.backbone.vision_backbone.train()

    dummy_image_batch = torch.randn(2, 3, resolution, resolution, device=device)
    dummy_prompt = "a photo of a car on a city street"
    dummy_gt_mask = torch.zeros(1, resolution, resolution, device=device)

    backbone_out_images = model.backbone.forward_image(dummy_image_batch)
    text_outputs = model.backbone.forward_text([dummy_prompt, dummy_prompt], device=device)

    backbone_out = dict(backbone_out_images)
    backbone_out.update(text_outputs)

    geometric_prompt = model._get_dummy_prompt(num_prompts=2)
    outputs = model.forward_grounding(
        backbone_out=backbone_out,
        find_input=find_input,
        find_target=None,
        geometric_prompt=geometric_prompt,
    )

    pred_mask_logits = best_query_mask_logits(outputs)
    pred_mask_logits = F.interpolate(
        pred_mask_logits.unsqueeze(1),
        size=(resolution, resolution),
        mode="bilinear",
        align_corners=False,
    )

    clear_pred = pred_mask_logits[0]
    dummy_loss = segmentation_loss(clear_pred, dummy_gt_mask, edge_weight=5.0)
    dummy_loss.backward()

    lora_gradients_found = False
    frozen_leakage_found = False

    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is not None and torch.sum(torch.abs(param.grad)) > 0:
                lora_gradients_found = True
            else:
                print(f"WARNING: Trainable layer {name} received no gradients.")
        else:
            if param.grad is not None and torch.sum(torch.abs(param.grad)) > 0:
                frozen_leakage_found = True
                print(f"CRITICAL: Frozen layer {name} is leaking gradients!")

    assert lora_gradients_found, "LoRA layers are disconnected from the computation graph."
    assert not frozen_leakage_found, "Frozen weights are receiving updates."

    model.zero_grad(set_to_none=True)
    print("Sanity check passed.\n" + "=" * 50 + "\n")


def main() -> None:
    args = parse_args()

    if args.batch_size != 1:
        raise ValueError("batch-size must be 1 for variable-length class lists")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    dataset = CityscapesClearDataset(
        images_root=args.images_root,
        gt_root=args.gt_root,
        class_map=CITYSCAPES_ID_TO_NAME,
    )
    val_size = max(1, int(len(dataset) * args.val_split))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_single,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_single,
    )

    if args.visualize_batch:
        print("Running pre-model batch visualization...")
        visualize_batch(
            dataloader=train_loader,
            resolution=args.resolution,
            max_batches=max(1, args.num_viz_batches),
            seed=args.seed,
            save_dir=args.output_dir / "visualize_batch",
        )
        if args.viz_only:
            print("Visualization-only mode enabled; exiting before model initialization.")
            return

    bpe_path = str(files("sam3").joinpath("assets", "bpe_simple_vocab_16e6.txt.gz"))

    print("Loading frozen reference model...")
    frozen_ref = build_sam3_image_model(
        bpe_path=bpe_path,
        device=str(device),
        eval_mode=True,
        checkpoint_path=args.checkpoint_path,
        load_from_HF=args.checkpoint_path is None,
        enable_inst_interactivity=False,
    )
    freeze_all_params(frozen_ref)
    frozen_ref.eval()

    print("Loading trainable model...")
    sam3_model = build_sam3_image_model(
        bpe_path=bpe_path,
        device=str(device),
        eval_mode=False,
        checkpoint_path=args.checkpoint_path,
        load_from_HF=args.checkpoint_path is None,
        enable_inst_interactivity=False,
    )

    freeze_all_params(sam3_model)

    lora_rank = args.lora_rank
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else lora_rank

    trainable_sam3 = inject_lora_into_vision(
        sam3_model,
        rank=lora_rank,
        alpha=lora_alpha,
        last_layers=args.vision_lora_last_layers,
    )

    text_rank = max(1, lora_rank // 2)
    text_alpha = text_rank
    trainable_sam3 = inject_lora_into_text(
        trainable_sam3,
        rank=text_rank,
        alpha=text_alpha,
        last_layers=args.text_lora_last_layers,
    )

    n_lora = enable_lora_params(trainable_sam3)
    assert n_lora > 0, "No LoRA parameter tensors found."

    trainable_sam3.eval()
    trainable_sam3.backbone.vision_backbone.train()

    trainable, total = count_trainable_params(trainable_sam3)
    print(f"Trainable parameters: {trainable}/{total} ({100.0 * trainable / max(total, 1):.4f}%)")

    if args.sanity_check:
        run_dry_run_sanity_check(trainable_sam3, device, args.resolution, build_find_stage(device))

    optimizer = torch.optim.AdamW(
        [p for p in trainable_sam3.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, args.warmup_steps, total_steps)

    tensorboard_dir = args.output_dir / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tensorboard_dir), flush_secs=30)

    global_step = 0
    best_val_iou = 0.0
    history_epoch_loss = []

    weather_weights = {
        "fog": args.fog_weight,
        "rain": args.rain_weight,
        "night": args.night_weight,
        "snow": args.snow_weight,
        "haze": args.haze_weight,
        "low_contrast": args.low_contrast_weight,
        "combined": args.combined_weight,
    }

    for epoch in range(1, args.epochs + 1):
        trainable_sam3.eval()
        trainable_sam3.backbone.vision_backbone.train()
        epoch_loss = 0.0
        epoch_iou = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for sample in progress:
            optimizer.zero_grad(set_to_none=True)
            total_loss, loss_val, iou_val = forward_sample(
                sample,
                trainable_sam3,
                frozen_ref,
                build_find_stage(device),
                weather_weights,
                args,
                device,
            )

            if total_loss is None:
                continue

            if not args.backward_per_class:
                total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in trainable_sam3.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            optimizer.step()
            scheduler.step()
            if args.empty_cache_every > 0 and (global_step + 1) % args.empty_cache_every == 0:
                clear_cuda_cache(device)

            epoch_loss += loss_val
            epoch_iou += iou_val
            progress.set_postfix(loss=f"{loss_val:.4f}", iou=f"{iou_val:.4f}")

            writer.add_scalar("Loss/train_step", loss_val, global_step)
            writer.add_scalar("IoU/train_step", iou_val, global_step)
            writer.add_scalar("LR", scheduler.get_last_lr()[0], global_step)
            global_step += 1

        mean_epoch_loss = epoch_loss / max(1, len(train_loader))
        mean_epoch_iou = epoch_iou / max(1, len(train_loader))
        history_epoch_loss.append(mean_epoch_loss)
        writer.add_scalar("Loss/train_epoch", mean_epoch_loss, epoch)
        writer.add_scalar("IoU/train_epoch", mean_epoch_iou, epoch)
        writer.flush()

        # Validation
        trainable_sam3.eval()
        val_loss = 0.0
        val_iou = 0.0
        with torch.no_grad():
            for sample in tqdm(val_loader, desc=f"Val {epoch}/{args.epochs}"):
                total_loss, loss_val, iou_val = forward_sample(
                    sample,
                    trainable_sam3,
                    frozen_ref,
                    build_find_stage(device),
                    weather_weights,
                    args,
                    device,
                )
                if total_loss is None:
                    continue
                val_loss += loss_val
                val_iou += iou_val

        mean_val_loss = val_loss / max(1, len(val_loader))
        mean_val_iou = val_iou / max(1, len(val_loader))
        writer.add_scalar("Loss/val_epoch", mean_val_loss, epoch)
        writer.add_scalar("IoU/val_epoch", mean_val_iou, epoch)
        writer.flush()

        print(
            f"Epoch {epoch}: train_loss={mean_epoch_loss:.6f}, train_iou={mean_epoch_iou:.4f} | "
            f"val_loss={mean_val_loss:.6f}, val_iou={mean_val_iou:.4f}"
        )

        epoch_dir = args.output_dir / f"epoch_{epoch:03d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        trainable_sam3.backbone.vision_backbone.save_pretrained(str(epoch_dir / "vision_lora"))
        if hasattr(trainable_sam3.backbone.language_backbone, "save_pretrained"):
            trainable_sam3.backbone.language_backbone.save_pretrained(str(epoch_dir / "text_lora"))
        torch.save(
            {
                "epoch": epoch,
                "mean_loss": mean_epoch_loss,
                "mean_iou": mean_epoch_iou,
                "val_loss": mean_val_loss,
                "val_iou": mean_val_iou,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            epoch_dir / "trainer_state.pt",
        )

        if mean_val_iou > best_val_iou:
            best_val_iou = mean_val_iou
            best_dir = args.output_dir / "best_checkpoint"
            best_dir.mkdir(parents=True, exist_ok=True)
            trainable_sam3.backbone.vision_backbone.save_pretrained(str(best_dir / "vision_lora"))
            if hasattr(trainable_sam3.backbone.language_backbone, "save_pretrained"):
                trainable_sam3.backbone.language_backbone.save_pretrained(str(best_dir / "text_lora"))
            print(f"New best val IoU: {best_val_iou:.4f} — checkpoint saved.")

    writer.close()

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, args.epochs + 1), history_epoch_loss, marker="o", linestyle="-", color="b")
    plt.title("SAM3 LoRA Fine-Tuning: Epoch Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(args.output_dir / "training_loss_curve.png", dpi=150)
    plt.close()

    print(f"LoRA fine-tuning complete. Best val IoU: {best_val_iou:.4f}")
    print(f"Artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
