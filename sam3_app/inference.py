"""SAM3 inference wrapper used by the Gradio app."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


class SAM3Inference:
    """Thin wrapper around SAM3 model for use in the Gradio app.

    Supports two prediction modes:
      - **Interactive (SAM1-style):** point and/or box prompts → binary mask
        Uses the instance-interactive predictor under the hood.
      - **Grounding (text prompt):** text description → detected masks + boxes
        Uses the full SAM3 grounding pipeline.
    """

    def __init__(
        self,
        device: str = "cuda",
        checkpoint_path: Optional[str] = None,
        confidence_threshold: float = 0.5,
        lora_checkpoint_path: Optional[str] = None,
        vision_lora_checkpoint_path: Optional[str] = None,
        text_lora_checkpoint_path: Optional[str] = None,
        lora_rank: int = 32,
        lora_alpha: int = 64,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.confidence_threshold = confidence_threshold
        self.lora_checkpoint_path = lora_checkpoint_path
        self.vision_lora_checkpoint_path = vision_lora_checkpoint_path
        self.text_lora_checkpoint_path = text_lora_checkpoint_path
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"

        print(f"[SAM3] Loading model on {device} …", flush=True)
        self._load_model(device=device)
        self._inference_state = None

    @staticmethod
    def _is_cuda_allocation_error(exc: Exception) -> bool:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
        if not isinstance(exc, RuntimeError):
            return False
        msg = str(exc)
        needles = (
            "CUDA out of memory",
            "CUBLAS_STATUS_ALLOC_FAILED",
            "cublasCreate(handle)",
        )
        return any(item in msg for item in needles)

    def _load_model(self, device: str) -> None:
        bpe_path = str(files("sam3").joinpath("assets", "bpe_simple_vocab_16e6.txt.gz"))

        try:
            self.model = build_sam3_image_model(
                bpe_path=bpe_path,
                device=device,
                checkpoint_path=self.checkpoint_path,
                load_from_HF=self.checkpoint_path is None,
                enable_inst_interactivity=True,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if device == "cuda" and self._is_cuda_allocation_error(exc):
                raise RuntimeError(
                    "[SAM3] CUDA memory allocation failed while loading the model. "
                    "Stopping without CPU fallback. Free GPU memory and retry."
                )
                
            else:
                raise

        # Load LoRA adapters if checkpoints provided
        if self.lora_checkpoint_path or self.vision_lora_checkpoint_path or self.text_lora_checkpoint_path:
            self._load_lora_adapters(device)

        self.processor = Sam3Processor(
            self.model,
            device=device,
            confidence_threshold=self.confidence_threshold,
        )
        self.device = device
        print(f"[SAM3] Model ready on {device}.", flush=True)

    def _resolve_lora_paths(self) -> tuple[Optional[Path], Optional[Path]]:
        """Resolve vision/text LoRA paths from explicit args or a base checkpoint dir."""
        vision_path = Path(self.vision_lora_checkpoint_path) if self.vision_lora_checkpoint_path else None
        text_path = Path(self.text_lora_checkpoint_path) if self.text_lora_checkpoint_path else None

        if self.lora_checkpoint_path:
            base = Path(self.lora_checkpoint_path)
            if base.is_dir():
                vision_candidate = base / "vision_lora"
                text_candidate = base / "text_lora"
                if vision_candidate.exists():
                    vision_path = vision_candidate
                elif vision_path is None:
                    vision_path = base
                if text_candidate.exists():
                    text_path = text_candidate
        return vision_path, text_path

    def _load_lora_adapters(self, device: str) -> None:
        """Load LoRA adapter weights for vision and/or text using PEFT."""
        from peft import PeftModel

        vision_path, text_path = self._resolve_lora_paths()

        if vision_path is not None:
            print(f"[SAM3] Loading vision LoRA adapter from {vision_path}...", flush=True)
            self.model.backbone.vision_backbone = PeftModel.from_pretrained(
                self.model.backbone.vision_backbone,
                str(vision_path),
            )
            print("[SAM3] Vision LoRA adapter loaded.", flush=True)

        if text_path is not None:
            print(f"[SAM3] Loading text LoRA adapter from {text_path}...", flush=True)
            self.model.backbone.language_backbone = PeftModel.from_pretrained(
                self.model.backbone.language_backbone,
                str(text_path),
            )
            print("[SAM3] Text LoRA adapter loaded.", flush=True)

        self.model.eval()

    # ── image embedding ──────────────────────────────────────────────────────

    def set_image(self, image_np: np.ndarray) -> None:
        """Embed an RGB uint8 numpy image (H×W×3) into the model."""
        from PIL import Image as PILImage

        pil_img = PILImage.fromarray(image_np)
        try:
            self._inference_state = self.processor.set_image(pil_img)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if self.device == "cuda" and self._is_cuda_allocation_error(exc):
                raise RuntimeError(
                    "[SAM3] CUDA memory allocation failed during set_image. "
                    "Stopping without CPU fallback. Free GPU memory and retry."
                )
            else:
                raise

    # ── interactive (SAM1-style) prediction ──────────────────────────────────

    def predict(
        self,
        points: Optional[List[Tuple[int, int]]] = None,
        labels: Optional[List[int]] = None,
        box: Optional[List[float]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Run SAM3 with point and/or box prompts (SAM1-style interactive).

        Parameters
        ----------
        points : list of (x, y) tuples, optional
        labels : list of int (1 = foreground, 0 = background), optional
        box    : [x1, y1, x2, y2] in pixel coords, optional

        Returns
        -------
        mask  : bool ndarray of shape (H, W)
        score : confidence score of the chosen mask
        """
        if self._inference_state is None:
            raise RuntimeError("Call set_image() before predict().")

        point_coords = np.array(points, dtype=np.float32) if points else None
        point_labels = np.array(labels, dtype=np.int32) if labels else None
        box_arr = np.array(box, dtype=np.float32) if box else None

        masks, scores, _ = self.model.predict_inst(
            self._inference_state,
            point_coords=point_coords,
            point_labels=point_labels,
            box=box_arr,
            multimask_output=True,
        )

        best_idx = int(np.argmax(scores))
        mask = masks[best_idx].astype(bool)
        return mask, float(scores[best_idx])

    # ── grounding (text prompt) prediction ───────────────────────────────────

    def predict_text(
        self,
        text_prompt: str,
        confidence_threshold: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
        """Run SAM3 grounding with a text prompt.

        Parameters
        ----------
        text_prompt : descriptive text (e.g. "dog", "red car")
        confidence_threshold : override default threshold, optional

        Returns
        -------
        masks  : list of bool ndarrays, each (H, W)
        boxes  : list of [x1, y1, x2, y2] ndarrays
        scores : list of float confidence scores
        """
        if self._inference_state is None:
            raise RuntimeError("Call set_image() before predict_text().")

        if confidence_threshold is not None:
            self._inference_state = self.processor.set_confidence_threshold(
                confidence_threshold, state=self._inference_state
            )

        self.processor.reset_all_prompts(self._inference_state)
        self._inference_state = self.processor.set_text_prompt(
            prompt=text_prompt, state=self._inference_state
        )

        masks_tensor = self._inference_state.get("masks")  # (N, 1, H, W)
        boxes_tensor = self._inference_state.get("boxes")  # (N, 4)
        scores_tensor = self._inference_state.get("scores")  # (N,)

        if masks_tensor is None or len(masks_tensor) == 0:
            return [], [], []

        masks_np = [
            m.squeeze(0).to(dtype=torch.float32).cpu().numpy().astype(bool)
            for m in masks_tensor
        ]
        boxes_np = [b.to(dtype=torch.float32).cpu().numpy() for b in boxes_tensor]
        scores_list = scores_tensor.to(dtype=torch.float32).cpu().numpy().tolist()

        return masks_np, boxes_np, scores_list
