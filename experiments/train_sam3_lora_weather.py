from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import argparse
import importlib
import random
import re
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAM3 LoRA weather fine-tuning")
    parser.add_argument(
        "--images-root",
        type=Path,
        default=Path("dataset/cityscapes/images/aachen"),
        help="Root with clear Cityscapes RGB images.",
    )
    parser.add_argument(
        "--gt-root",
        type=Path,
        default=Path("dataset/cityscapes/masks/aachen"),
        help="Root with GT semantic labelId masks.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Optional local SAM3 checkpoint.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument(
        "--vision-lora-last-layers",
        type=int,
        default=4,
        help="Apply vision LoRA only to the final N image encoder blocks.",
    )
    parser.add_argument("--edge-weight", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sanity-check", action="store_true", help="run quick dry-run sanity check and exit (calls run_dry_run_sanity_check)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/lora_weather_finetune"),
    )
    parser.add_argument(
        "--visualize-batch",
        action="store_true",
        help="Plot clear/adverse pairs from DataLoader before model initialization.",
    )
    parser.add_argument(
        "--num-viz-batches",
        type=int,
        default=1,
        help="Number of DataLoader batches to visualize when --visualize-batch is enabled.",
    )
    parser.add_argument(
        "--viz-only",
        action="store_true",
        help="Run batch visualization only and exit before SAM3/LoRA initialization.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_image_tensor_01(image_pil: Image.Image, resolution: int) -> torch.Tensor:
    """Prepares the image strictly in the [0.0, 1.0] range for physics simulation."""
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
    """Normalizes the [0.0, 1.0] tensor to [-1.0, 1.0] for SAM 3."""
    return (image_tensor_01 - 0.5) / 0.5


def resize_binary_mask(mask_hw: torch.Tensor, resolution: int, device: torch.device) -> torch.Tensor:
    """Resizes the mask and returns shape [1, H, W] to match predicted logits."""
    mask = mask_hw.to(device=device, dtype=torch.float32)[None, None, ...]
    mask = F.interpolate(mask, size=(resolution, resolution), mode="nearest")
    return mask[0]  # Returns [1, H, W]


class CityscapesClearDataset(Dataset):
    def __init__(self, images_root: Path, gt_root: Path, class_map: dict[int, str]) -> None:
        self.images_root = images_root
        self.gt_root = gt_root
        self.class_map = class_map
        self.image_paths = sorted([p for p in images_root.iterdir() if p.is_file() and p.suffix.lower() == ".png"])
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
        for class_id in valid_ids:
            text_prompts.append(self.class_map[class_id])
            gt_masks.append(torch.from_numpy((semantic_map == class_id).astype(np.float32)))
        return {
            "image": clear_image,
            "prompts": text_prompts,
            "gt_masks": gt_masks,
            "image_path": str(image_path),
            "gt_path": str(gt_path),
        }


def generate_linear_depth_map(height: int, width: int, device: torch.device) -> torch.Tensor:
    # 1.0 (Top / Horizon / Far away) down to 0.0 (Bottom / Foreground / Near)
    y = torch.linspace(1.0, 0.0, steps=height, device=device)
    return y.view(1, height, 1).expand(1, height, width)


def directional_rain_kernel(length: int = 13, device: torch.device | None = None) -> torch.Tensor:
    kernel = torch.zeros((length, length), device=device)
    for idx in range(length):
        col = max(0, min(length - 1, idx - length // 4))
        kernel[idx, col] = 1.0
    kernel = kernel / kernel.sum().clamp_min(1.0)
    return kernel


def simulate_adverse_weather(clear_tensor: torch.Tensor) -> torch.Tensor:
    """Expects clear_tensor in the range [0.0, 1.0]."""
    weather_type = random.choice(["fog", "night", "rain", "snow"])
    _, height, width = clear_tensor.shape
    device = clear_tensor.device
    
    if weather_type == "fog":
        # Beta controls thickness: 1.0 is light haze, 3.5 is dense fog
        beta = random.uniform(1.0, 3.5)
        depth = generate_linear_depth_map(height, width, device)
        
        # Koschmieder Transmission: t(x) = exp(-beta * d(x))
        # Foreground (depth=0) gets t=1.0 (clear)
        # Background (depth=1) gets t=exp(-3.5) ≈ 0.03 (foggy)
        transmission = torch.exp(-beta * depth)
        
        # Atmosphere color (light grey/white)
        atmosphere = random.uniform(0.80, 0.95)
        
        # Apply standard Koschmieder's Law
        augmented = (clear_tensor * transmission) + (atmosphere * (1.0 - transmission))
        
        # Add a tiny bit of Gaussian noise to prevent color banding in the grey areas
        noise = torch.randn_like(augmented) * 0.015
        augmented = augmented + noise

    elif weather_type == "night":
        gamma = random.uniform(1.5, 3.0)
        darkened = clear_tensor.clamp(0.0, 1.0).pow(gamma)
        noise = torch.randn_like(darkened) * 0.04
        augmented = darkened + noise

    elif weather_type == "rain":
        rain_layer = (torch.rand((1, height, width), device=device) < 0.03).float()
        kernel = directional_rain_kernel(length=13, device=device)
        streaks = F.conv2d(
            rain_layer.unsqueeze(0),
            kernel.view(1, 1, kernel.shape[0], kernel.shape[1]),
            padding=kernel.shape[0] // 2,
        ).squeeze(0)
        streaks = streaks.expand(3, height, width)  # Explicitly expand to 3 channels
        augmented = (clear_tensor * 0.85) + streaks

    else:
        brightened = clear_tensor * 1.3
        dense_noise = torch.rand((1, height, width), device=device)
        blurred = F.avg_pool2d(dense_noise.unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze(0)
        snow_particles = (blurred > 0.6).float()
        snow_particles = snow_particles.expand(3, height, width)  # Explicitly expand to 3 channels
        augmented = (brightened * (1.0 - snow_particles)) + snow_particles

    return augmented.clamp(0.0, 1.0)


def compute_boundary_loss(predicted_logits: torch.Tensor, binary_gt_mask: torch.Tensor, edge_weight: float = 5.0) -> torch.Tensor:
    """Expects both predicted_logits and binary_gt_mask to be shape [1, H, W]."""
    base_loss = F.binary_cross_entropy_with_logits(
        predicted_logits,
        binary_gt_mask,
        reduction="none",
    )
    
    # Expand to [1, 1, H, W] for max_pool2d, then squeeze back to [1, H, W]
    dilated_mask = F.max_pool2d(binary_gt_mask.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
    boundary_pixels = (dilated_mask - binary_gt_mask).clamp_min(0.0)
    
    weight_matrix = torch.ones_like(binary_gt_mask)
    weight_matrix = torch.where(boundary_pixels > 0, torch.full_like(weight_matrix, edge_weight), weight_matrix)
    
    return (base_loss * weight_matrix).mean()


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
        print(f"[LoRA] Vision backbone has no {preferred}; using fallback targets: {fallback}")
        return fallback
    raise ValueError(
        "Could not find suitable LoRA target modules in vision backbone. "
        f"Tried {preferred} and {fallback}."
    )


def _select_last_layer_lora_targets(
    module_names: list[str],
    layer_regex: str,
    target_suffixes: list[str],
    last_layers: int,
) -> tuple[list[str], list[int]]:
    if last_layers <= 0:
        raise ValueError("--vision-lora-last-layers must be > 0")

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
        raise ValueError("Could not infer vision encoder layer indices from module names.")

    selected_layers = layer_indices[-last_layers:]
    selected_layer_set = set(selected_layers)
    targets: list[str] = []
    for name in module_names:
        match = layer_pattern.search(name)
        if match is None or int(match.group(1)) not in selected_layer_set:
            continue
        if any(name.endswith(suffix) for suffix in target_suffixes):
            targets.append(name)

    if not targets:
        raise ValueError(
            "Could not find vision LoRA targets in final layers "
            f"{selected_layers}. Tried suffixes: {target_suffixes}."
        )
    return targets, selected_layers


def inject_lora_into_vision(model: torch.nn.Module, rank: int, alpha: int, last_layers: int) -> torch.nn.Module:
    try:
        peft_module = importlib.import_module("peft")
    except ImportError as exc:
        raise ImportError(
            "Missing dependency 'peft'. Install it with: pip install peft"
        ) from exc

    LoraConfig = peft_module.LoraConfig
    get_peft_model = peft_module.get_peft_model

    vision_backbone = model.backbone.vision_backbone
    module_names = [name for name, _ in vision_backbone.named_modules()]
    selected_suffixes = _select_lora_targets(
        module_names,
        preferred=["q_proj", "v_proj"],
        fallback=["qkv", "proj"],
    )
    selected_targets, selected_layers = _select_last_layer_lora_targets(
        module_names=module_names,
        layer_regex=r"(?:^|\.)blocks\.(\d+)(?:\.|$)",
        target_suffixes=selected_suffixes,
        last_layers=last_layers,
    )

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=selected_targets,
        bias="none",
    )
    model.backbone.vision_backbone = get_peft_model(
        vision_backbone,
        lora_cfg,
    )
    print(
        f"[LoRA] Vision layers: {selected_layers} | target count={len(selected_targets)} | "
        f"suffixes={selected_suffixes} | rank={rank} | alpha={alpha}"
    )
    return model


def count_trainable_params(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def collate_single(batch: list[dict]) -> dict:
    return batch[0]


def visualize_batch(
    dataloader: DataLoader,
    resolution: int,
    max_batches: int = 1,
    seed: int | None = None,
    save_dir: Path | None = None,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "visualize_batch requires matplotlib. Install it with: pip install matplotlib"
        ) from exc

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    if save_dir is None:
        save_dir = Path("results/lora_weather_finetune/visualize_batch")
    save_dir.mkdir(parents=True, exist_ok=True)

    batches_shown = 0
    for sample in dataloader:
        # Pre-process in [0, 1] scale for visualization and physics
        clear_01 = prepare_image_tensor_01(sample["image"], resolution)
        adverse_01 = simulate_adverse_weather(clear_01)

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


def run_dry_run_sanity_check(model: torch.nn.Module, device: torch.device, resolution: int, find_input: FindStage) -> None:
    print("\n" + "="*50)
    print("🚀 RUNNING PRE-TRAINING DRY RUN SANITY CHECK")
    print("="*50)
    
    model.eval()
    model.backbone.vision_backbone.train()
    
    # 1. Create dummy tensors simulating exactly what the Dataloader outputs
    print("[1/4] Generating fake image and text tensors...")
    dummy_image_batch = torch.randn(2, 3, resolution, resolution, device=device)
    dummy_prompt = "car"
    dummy_gt_mask = torch.zeros(1, resolution, resolution, device=device) # Fake ground truth
    
    try:
        # 2. Forward Pass (Checks for shape mismatches and VRAM OOM)
        print("[2/4] Executing Forward Pass...")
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
        
        # Upsample the logits
        pred_mask_logits = F.interpolate(
            pred_mask_logits.unsqueeze(1),
            size=(resolution, resolution),
            mode="bilinear",
            align_corners=False,
        )
        
        clear_pred = pred_mask_logits[0]
        print(f"      ↳ Success! Output mask shape: {clear_pred.shape}")
        
        # 3. Dummy Loss & Backward Pass
        print("[3/4] Calculating Loss and pushing Gradients backward...")
        dummy_loss = compute_boundary_loss(clear_pred, dummy_gt_mask)
        dummy_loss.backward()
        print("      ↳ Backward pass completed without crashing.")
        
        # 4. Verify Gradients (The most critical mathematical check)
        print("[4/4] Interrogating model parameter gradients...")
        
        lora_gradients_found = False
        frozen_leakage_found = False
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                # This is a LoRA layer. It MUST have a gradient.
                if param.grad is not None and torch.sum(torch.abs(param.grad)) > 0:
                    lora_gradients_found = True
                else:
                    print(f"      ↳ WARNING: Trainable layer {name} received NO gradients!")
            else:
                # This is a frozen SAM 3 layer. It MUST NOT have a gradient.
                if param.grad is not None and torch.sum(torch.abs(param.grad)) > 0:
                    frozen_leakage_found = True
                    print(f"      ↳ CRITICAL ERROR: Frozen layer {name} is leaking gradients!")

        assert lora_gradients_found, "LoRA layers are disconnected from the computation graph!"
        assert not frozen_leakage_found, "Frozen weights are receiving updates! Catastrophic forgetting imminent."
        
        # Clean up the dummy gradients so they don't pollute the real training loop
        model.zero_grad(set_to_none=True)
        
        print("      ↳ PERFECT. Gradients are locked safely inside the LoRA adapters.")
        print("="*50)
        print("✅ ALL SYSTEMS GO. STARTING ACTUAL TRAINING.")
        print("="*50 + "\n")
        
    except Exception as e:
        print(f"\n❌ FATAL ERROR DURING DRY RUN ❌\n{e}")
        raise e

def main() -> None:
    args = parse_args()
    
    # Strict safety check to prevent DataLoader discarding data silently
    if args.batch_size != 1:
        raise ValueError("Sequential gradient accumulation requires --batch-size 1. Do not change this!")
        
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    dataset = CityscapesClearDataset(
        images_root=args.images_root,
        gt_root=args.gt_root,
        class_map=CITYSCAPES_ID_TO_NAME,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_single,
    )

    if args.visualize_batch:
        print("Running pre-model batch visualization...")
        visualize_batch(
            dataloader=dataloader,
            resolution=args.resolution,
            max_batches=max(1, args.num_viz_batches),
            seed=args.seed,
            save_dir=args.output_dir / "visualize_batch",
        )
        if args.viz_only:
            print("Visualization-only mode enabled; exiting before model initialization.")
            return

    bpe_path = str(files("sam3").joinpath("assets", "bpe_simple_vocab_16e6.txt.gz"))
    sam3_model = build_sam3_image_model(
        bpe_path=bpe_path,
        device=str(device),
        eval_mode=False,
        checkpoint_path=args.checkpoint_path,
        load_from_HF=args.checkpoint_path is None,
        enable_inst_interactivity=False,
    )

    freeze_all_params(sam3_model)
    trainable_sam3 = inject_lora_into_vision(
        sam3_model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        last_layers=args.vision_lora_last_layers,
    )
    trainable_sam3.eval()
    trainable_sam3.backbone.vision_backbone.train()

    trainable, total = count_trainable_params(trainable_sam3)
    print(f"Trainable parameters: {trainable}/{total} ({100.0 * trainable / max(total, 1):.4f}%)")

    optimizer = torch.optim.AdamW(
        [p for p in trainable_sam3.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    find_input = build_find_stage(device)

    run_dry_run_sanity_check(trainable_sam3, device, args.resolution, find_input)

    # ---------------------------------------------------------
    # INITIALIZE METRIC TRACKING
    # ---------------------------------------------------------
    tensorboard_dir = args.output_dir / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tensorboard_dir), flush_secs=30)
    print(f"TensorBoard logs will be written to: {tensorboard_dir}", flush=True)

    global_step = 0
    history_epoch_loss = [] # For the Matplotlib backup plot

    for epoch in range(1, args.epochs + 1):
        trainable_sam3.eval()
        trainable_sam3.backbone.vision_backbone.train()
        epoch_loss = 0.0

        progress = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")
        for sample in progress:
            prompts: list[str] = sample["prompts"]
            gt_masks: list[torch.Tensor] = sample["gt_masks"]
            if len(prompts) == 0:
                continue

            # 1. Process Raw Tensor in [0.0, 1.0] scale
            clear_img_01 = prepare_image_tensor_01(sample["image"], args.resolution).to(device)
            adverse_img_01 = simulate_adverse_weather(clear_img_01)
            
            # 2. Normalize both sets to [-1.0, 1.0] for SAM 3
            clear_img = normalize_for_sam(clear_img_01)
            adverse_img = normalize_for_sam(adverse_img_01)

            # 3. Stack for forward pass
            image_batch = torch.stack([clear_img, adverse_img], dim=0)
            backbone_out_images = trainable_sam3.backbone.forward_image(image_batch)

            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = torch.zeros((), device=device)
            num_classes = len(prompts)

            for class_idx, prompt in enumerate(prompts):
                # Now perfectly shaped at [1, H, W]
                gt_mask = resize_binary_mask(gt_masks[class_idx], args.resolution, device)
                
                text_outputs = trainable_sam3.backbone.forward_text([prompt, prompt], device=device)
                backbone_out = dict(backbone_out_images)
                backbone_out.update(text_outputs)

                geometric_prompt = trainable_sam3._get_dummy_prompt(num_prompts=2)
                outputs = trainable_sam3.forward_grounding(
                    backbone_out=backbone_out,
                    find_input=find_input,
                    find_target=None,
                    geometric_prompt=geometric_prompt,
                )

                pred_mask_logits = best_query_mask_logits(outputs)
                
                # Upsample the [2, 288, 288] logits back to [2, 1, 1008, 1008]
                pred_mask_logits = F.interpolate(
                    pred_mask_logits.unsqueeze(1), 
                    size=(args.resolution, args.resolution),
                    mode="bilinear",
                    align_corners=False,
                )
                
                # Now perfectly shaped at [1, 1008, 1008] to match the GT Mask
                clear_pred = pred_mask_logits[0]
                adverse_pred = pred_mask_logits[1]

                loss_clear = compute_boundary_loss(clear_pred, gt_mask, edge_weight=args.edge_weight)
                loss_adverse = compute_boundary_loss(adverse_pred, gt_mask, edge_weight=args.edge_weight)
                step_loss = (0.3 * loss_clear) + (0.7 * loss_adverse)
                accumulated_loss = accumulated_loss + (step_loss / num_classes)

            accumulated_loss.backward()
            optimizer.step()

            loss_value = float(accumulated_loss.detach().cpu().item())
            epoch_loss += loss_value
            progress.set_postfix(loss=f"{loss_value:.4f}", classes=num_classes)

            # --- LOG STEP LOSS TO TENSORBOARD ---
            writer.add_scalar("Loss/train_step", loss_value, global_step)
            writer.flush()
            global_step += 1

        # Calculate and log the mean epoch loss
        mean_epoch_loss = epoch_loss / max(1, len(dataloader))
        history_epoch_loss.append(mean_epoch_loss)
        
        # --- LOG EPOCH LOSS TO TENSORBOARD ---
        writer.add_scalar("Loss/train_epoch", mean_epoch_loss, epoch)
        writer.flush()
        print(f"Epoch {epoch}: mean_loss={mean_epoch_loss:.6f}")

        epoch_dir = args.output_dir / f"epoch_{epoch:03d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        trainable_sam3.backbone.vision_backbone.save_pretrained(str(epoch_dir))
        torch.save(
            {
                "epoch": epoch,
                "mean_loss": mean_epoch_loss,
                "optimizer": optimizer.state_dict(),
            },
            epoch_dir / "trainer_state.pt",
        )

    # ---------------------------------------------------------
    # FINALIZE TRACKING
    # ---------------------------------------------------------
    writer.close()
    
    # Save a quick Matplotlib curve as a permanent PNG artifact
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, args.epochs + 1), history_epoch_loss, marker='o', linestyle='-', color='b')
    plt.title("SAM 3 LoRA Fine-Tuning: Epoch Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Boundary-Weighted BCE Loss")
    plt.grid(True)
    plt.savefig(args.output_dir / "training_loss_curve.png", dpi=150)
    plt.close()

    print(f"LoRA fine-tuning complete. Artifacts saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
