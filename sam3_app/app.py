"""SAM3 Gradio App — interactive point, box & text-grounding segmentation."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

#import torch
#print(torch.cuda.current_device())
#print(torch.cuda.get_device_name(torch.cuda.current_device()))

import sys
from pathlib import Path
from typing import List, Optional

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ── path setup ───────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sam3_app.inference import SAM3Inference  # noqa: E402

# ── constants ─────────────────────────────────────────────────────────────────
RESULTS_DIR = REPO_ROOT / "results"

# ── load model once at startup ────────────────────────────────────────────────
CHECKPOINT = os.environ.get("SAM3_CHECKPOINT", None)
DEVICE = os.environ.get("SAM3_DEVICE", "cuda")
sam3 = SAM3Inference(device=DEVICE, checkpoint_path=CHECKPOINT)


# ── drawing helpers ───────────────────────────────────────────────────────────
def _dot_radius(img_np: np.ndarray) -> int:
    return max(6, min(img_np.shape[1], img_np.shape[0]) // 80)


def _draw_state(
    img_np: np.ndarray,
    points: list,
    labels: list,
    box_tl: Optional[tuple],
    box_br: Optional[tuple],
) -> np.ndarray:
    """Render points and the current rectangle state onto a copy of img_np."""
    pil = Image.fromarray(img_np).convert("RGB")
    draw = ImageDraw.Draw(pil)
    r = _dot_radius(img_np)

    # ── points
    for (x, y), lbl in zip(points, labels):
        colour = (50, 205, 50) if lbl == 1 else (220, 50, 50)
        draw.ellipse(
            [x - r, y - r, x + r, y + r],
            fill=colour,
            outline=(255, 255, 255),
            width=2,
        )

    # ── bounding box
    if box_tl and box_br:
        x1, y1 = box_tl
        x2, y2 = box_br
        draw.rectangle([x1, y1, x2, y2], outline=(30, 100, 255), width=3)
        for cx, cy in [(x1, y1), (x2, y2)]:
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r],
                fill=(30, 100, 255),
                outline=(255, 255, 255),
                width=2,
            )
    elif box_tl:
        x1, y1 = box_tl
        draw.rectangle(
            [x1 - r, y1 - r, x1 + r, y1 + r],
            outline=(30, 100, 255),
            width=3,
        )

    return np.array(pil)


MASK_COLORS = [
    np.array([30, 144, 255], dtype=np.float32),  # dodger blue
    np.array([255, 105, 180], dtype=np.float32),  # hot pink
    np.array([50, 205, 50], dtype=np.float32),    # lime green
    np.array([255, 165, 0], dtype=np.float32),    # orange
    np.array([138, 43, 226], dtype=np.float32),   # blue violet
    np.array([0, 206, 209], dtype=np.float32),    # dark turquoise
    np.array([255, 215, 0], dtype=np.float32),    # gold
    np.array([220, 20, 60], dtype=np.float32),    # crimson
]


def _mask_overlay(
    img_np: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
    color: Optional[np.ndarray] = None,
) -> np.ndarray:
    if color is None:
        color = MASK_COLORS[0]
    mask = mask.astype(bool)
    out = img_np.copy().astype(np.float32)
    out[mask] = out[mask] * (1 - alpha) + color * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _multi_mask_overlay(
    img_np: np.ndarray,
    masks: List[np.ndarray],
    boxes: Optional[List[np.ndarray]] = None,
    scores: Optional[List[float]] = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay multiple masks with different colors, plus optional box annotations."""
    out = img_np.copy().astype(np.float32)
    for i, mask in enumerate(masks):
        color = MASK_COLORS[i % len(MASK_COLORS)]
        m = mask.astype(bool)
        out[m] = out[m] * (1 - alpha) + color * alpha
    out = np.clip(out, 0, 255).astype(np.uint8)

    if boxes is not None:
        pil = Image.fromarray(out)
        draw = ImageDraw.Draw(pil)
        for i, box in enumerate(boxes):
            color_tuple = tuple(MASK_COLORS[i % len(MASK_COLORS)].astype(int))
            x1, y1, x2, y2 = box[:4]
            draw.rectangle([float(x1), float(y1), float(x2), float(y2)],
                           outline=color_tuple, width=3)
            if scores is not None:
                label = f"{scores[i]:.2f}"
                draw.text((float(x1) + 4, float(y1) + 2), label,
                          fill=color_tuple)
        out = np.array(pil)
    return out


def _save_results(mask: np.ndarray, overlay: np.ndarray, stem: str) -> str:
    out_dir = RESULTS_DIR / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = len(list(out_dir.glob("mask_*.png"))) + 1
    Image.fromarray((mask * 255).astype(np.uint8)).save(out_dir / f"mask_{idx}.png")
    Image.fromarray(overlay).save(out_dir / f"overlay_{idx}.png")
    return str(out_dir)


def _save_text_results(
    masks: List[np.ndarray], overlay: np.ndarray, stem: str
) -> str:
    out_dir = RESULTS_DIR / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    base_idx = len(list(out_dir.glob("mask_*.png"))) + 1
    for i, mask in enumerate(masks):
        Image.fromarray((mask * 255).astype(np.uint8)).save(
            out_dir / f"mask_{base_idx + i}.png"
        )
    Image.fromarray(overlay).save(out_dir / f"overlay_{base_idx}.png")
    return str(out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — Interactive (point / box) segmentation
# ═══════════════════════════════════════════════════════════════════════════════

def on_upload(filepath):
    if filepath is None:
        return None, None, [], [], "output", None, None, None, "", ""
    img_np = np.array(Image.open(filepath).convert("RGB"))
    stem = Path(filepath).stem
    return img_np, img_np.copy(), [], [], stem, None, None, None, "", ""


def on_canvas_click(
    orig_img, points, labels,
    fg_bg, mode, click_action,
    box_tl, box_br,
    evt: gr.SelectData,
):
    if orig_img is None:
        return None, points, labels, box_tl, box_br, "", ""

    x, y = int(evt.index[0]), int(evt.index[1])

    if click_action == "Add Point":
        label = 1 if fg_bg == "Foreground" else 0
        points = points + [(x, y)]
        labels = labels + [label]
    elif click_action == "Set Corner 1 (Top-Left)":
        box_tl = (x, y)
        box_br = None
    elif click_action == "Set Corner 2 (Bottom-Right)":
        if box_tl is not None:
            box_br = (x, y)

    drawn = _draw_state(orig_img, points, labels, box_tl, box_br)

    pts_txt = ", ".join([f"({px},{py})" for px, py in points]) if points else ""
    if box_tl and box_br:
        box_txt = f"{box_tl[0]},{box_tl[1]},{box_br[0]},{box_br[1]}"
    elif box_tl:
        box_txt = f"{box_tl[0]},{box_tl[1]}"
    else:
        box_txt = ""

    return drawn, points, labels, box_tl, box_br, pts_txt, box_txt


def on_undo_point(orig_img, points, labels, box_tl, box_br):
    if not points:
        drawn = (
            _draw_state(orig_img, [], [], box_tl, box_br)
            if orig_img is not None
            else None
        )
        return drawn, [], [], "", ""
    points, labels = points[:-1], labels[:-1]
    drawn = (
        _draw_state(orig_img, points, labels, box_tl, box_br)
        if orig_img is not None
        else None
    )
    pts_txt = ", ".join([f"({x},{y})" for x, y in points]) if points else ""
    box_txt = (
        f"{box_tl[0]},{box_tl[1]},{box_br[0]},{box_br[1]}"
        if (box_tl and box_br)
        else (f"{box_tl[0]},{box_tl[1]}" if box_tl else "")
    )
    return drawn, points, labels, pts_txt, box_txt


def on_clear_points(orig_img, box_tl, box_br):
    drawn = (
        _draw_state(orig_img, [], [], box_tl, box_br)
        if orig_img is not None
        else None
    )
    box_txt = (
        f"{box_tl[0]},{box_tl[1]},{box_br[0]},{box_br[1]}"
        if (box_tl and box_br)
        else (f"{box_tl[0]},{box_tl[1]}" if box_tl else "")
    )
    return drawn, [], [], "", box_txt


def on_clear_box(orig_img, points, labels):
    drawn = (
        _draw_state(orig_img, points, labels, None, None)
        if orig_img is not None
        else None
    )
    pts_txt = ", ".join([f"({x},{y})" for x, y in points]) if points else ""
    return drawn, None, None, pts_txt, ""


def on_predict(orig_img, points, labels, mode, box_tl, box_br, stem):
    if orig_img is None:
        return None, None, "❌  Upload an image first."

    has_pts = bool(points) and mode in ("Points", "Both")
    has_box = (box_tl is not None and box_br is not None) and mode in ("Box", "Both")

    if not has_pts and not has_box:
        return None, None, "❌  Add at least one point, or draw a bounding box.", "", ""

    sam3.set_image(orig_img)
    box = [box_tl[0], box_tl[1], box_br[0], box_br[1]] if has_box else None
    mask, score = sam3.predict(
        points=points if has_pts else None,
        labels=labels if has_pts else None,
        box=box,
    )

    overlay = _mask_overlay(orig_img, mask)
    overlay = _draw_state(
        overlay,
        points if has_pts else [],
        labels if has_pts else [],
        box_tl if has_box else None,
        box_br if has_box else None,
    )

    pts_txt = (
        ", ".join([f"({x},{y})" for x, y in (points if has_pts else [])])
        if has_pts
        else ""
    )
    box_txt = (
        f"{box_tl[0]},{box_tl[1]},{box_br[0]},{box_br[1]}" if has_box else ""
    )

    result_state = (mask, overlay, stem or "output")
    return overlay, result_state, f"✅  Score: {score:.3f}  —  click Save to write to disk.", pts_txt, box_txt


def add_point_from_coords(orig_img, points, labels, fg_bg, coord_str):
    if orig_img is None:
        return None, points, labels, "", ""
    try:
        x_str, y_str = coord_str.replace(" ", "").split(",")
        x, y = int(x_str), int(y_str)
    except Exception:
        return (
            None,
            points,
            labels,
            ", ".join([f"({px},{py})" for px, py in points]) if points else "",
            "",
        )
    label = 1 if fg_bg == "Foreground" else 0
    points = points + [(x, y)]
    labels = labels + [label]
    drawn = _draw_state(orig_img, points, labels, None, None)
    pts_txt = ", ".join([f"({px},{py})" for px, py in points])
    return drawn, points, labels, pts_txt, ""


def set_box_from_coords(orig_img, points, labels, coord_str):
    if orig_img is None:
        return None, None, None, "", ""
    try:
        parts = [p.strip() for p in coord_str.replace(" ", "").split(",")]
        if len(parts) != 4:
            return (
                None,
                None,
                None,
                ", ".join([f"({x},{y})" for x, y in points]) if points else "",
                "",
            )
        x1, y1, x2, y2 = map(int, parts)
    except Exception:
        return (
            None,
            None,
            None,
            ", ".join([f"({x},{y})" for x, y in points]) if points else "",
            "",
        )
    drawn = _draw_state(orig_img, points, labels, (x1, y1), (x2, y2))
    pts_txt = ", ".join([f"({x},{y})" for x, y in points]) if points else ""
    box_txt = f"{x1},{y1},{x2},{y2}"
    return drawn, (x1, y1), (x2, y2), pts_txt, box_txt


def on_save(result_state):
    if result_state is None:
        return "❌  Run Predict first."
    mask, overlay, stem = result_state
    out_dir = _save_results(mask, overlay, stem)
    return f"✅  Saved → {out_dir}"


def on_mode_change(mode):
    show_pts = mode in ("Points", "Both")
    show_box = mode in ("Box", "Both")

    if mode == "Points":
        actions, default = ["Add Point"], "Add Point"
    elif mode == "Box":
        actions = ["Set Corner 1 (Top-Left)", "Set Corner 2 (Bottom-Right)"]
        default = "Set Corner 1 (Top-Left)"
    else:
        actions = [
            "Add Point",
            "Set Corner 1 (Top-Left)",
            "Set Corner 2 (Bottom-Right)",
        ]
        default = "Add Point"

    return (
        gr.update(visible=show_pts),
        gr.update(visible=show_box),
        gr.update(choices=actions, value=default),
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — Text-grounding segmentation
# ═══════════════════════════════════════════════════════════════════════════════

def on_text_upload(filepath):
    if filepath is None:
        return None, None, "output_text", None, ""
    img_np = np.array(Image.open(filepath).convert("RGB"))
    stem = Path(filepath).stem
    return img_np, img_np.copy(), stem, None, ""


def on_text_predict(orig_img, text_prompt, confidence, stem):
    if orig_img is None:
        return None, None, "❌  Upload an image first."
    if not text_prompt or not text_prompt.strip():
        return None, None, "❌  Enter a text prompt."

    sam3.set_image(orig_img)
    masks, boxes, scores = sam3.predict_text(
        text_prompt.strip(),
        confidence_threshold=confidence,
    )

    if not masks:
        return None, None, f"ℹ️  No objects found for \"{text_prompt}\" above threshold {confidence:.2f}."

    overlay = _multi_mask_overlay(orig_img, masks, boxes, scores)
    result_state = (masks, overlay, stem or "output_text")
    detail = ", ".join([f"{s:.3f}" for s in scores])
    return (
        overlay,
        result_state,
        f"✅  Found {len(masks)} object(s)  —  scores: {detail}  —  click Save to write to disk.",
    )


def on_text_save(result_state):
    if result_state is None:
        return "❌  Run Predict first."
    masks, overlay, stem = result_state
    out_dir = _save_text_results(masks, overlay, stem)
    return f"✅  Saved → {out_dir}"


# ═══════════════════════════════════════════════════════════════════════════════
#  UI
# ═══════════════════════════════════════════════════════════════════════════════

CSS = """
#canvas img { cursor: crosshair !important; }
#text_canvas img { cursor: default !important; }
#save_btn   { margin-top: 6px; }
"""

with gr.Blocks(title="SAM3 Segmentation", css=CSS) as demo:

    gr.Markdown(
        "## SAM3 Segmentation Tool\n"
        "Two modes: **Interactive** (point / box prompts, SAM1-style) and "
        "**Text Grounding** (describe what to segment)."
    )

    # ══════════════════════════════════════════════════════════════════════════
    #  Tab 1 — Interactive
    # ══════════════════════════════════════════════════════════════════════════
    with gr.Tab("Interactive (Point / Box)"):

        # ── persistent state
        orig_state = gr.State(None)
        points_state = gr.State([])
        labels_state = gr.State([])
        stem_state = gr.State("output")
        box_tl_state = gr.State(None)
        box_br_state = gr.State(None)
        result_state = gr.State(None)

        gr.Markdown(
            "**1** Upload &nbsp;·&nbsp; "
            "**2** Choose mode &nbsp;·&nbsp; "
            "**3** Click canvas to place prompts &nbsp;·&nbsp; "
            "**4** Predict &nbsp;·&nbsp; "
            "**5** Save"
        )

        with gr.Row():

            # ── left column — controls
            with gr.Column(scale=1, min_width=300):

                upload = gr.Image(
                    label="Upload Image",
                    type="filepath",
                    height=180,
                )

                mode = gr.Radio(
                    choices=["Points", "Box", "Both"],
                    value="Points",
                    label="Prompt Mode",
                )

                click_action = gr.Radio(
                    choices=["Add Point"],
                    value="Add Point",
                    label="Click Action",
                )

                gr.Markdown("---")

                # Point controls
                with gr.Group(visible=True) as point_group:
                    fg_bg = gr.Radio(
                        choices=["Foreground", "Background"],
                        value="Foreground",
                        label="Point type  🟢 Foreground  |  🔴 Background",
                    )
                    with gr.Row():
                        undo_btn = gr.Button("↩ Undo point", size="sm")
                        clrpt_btn = gr.Button("🗑 Clear points", size="sm")
                    with gr.Row():
                        point_coord_input = gr.Textbox(
                            label="Point coords (x,y)", placeholder="e.g. 150,200"
                        )
                        add_point_coord_btn = gr.Button(
                            "Add Point from coords", size="sm"
                        )
                    points_display = gr.Textbox(
                        label="Current Points", interactive=False
                    )

                # Box controls
                with gr.Group(visible=False) as box_group:
                    gr.Markdown(
                        "Click **Set Corner 1** then **Set Corner 2** on the canvas "
                        "to draw a rectangle."
                    )
                    clrbox_btn = gr.Button("✕  Clear box", size="sm")
                    with gr.Row():
                        box_coord_input = gr.Textbox(
                            label="Box coords (x1,y1,x2,y2)",
                            placeholder="e.g. 50,50,200,200",
                        )
                        set_box_coord_btn = gr.Button(
                            "Set Box from coords", size="sm"
                        )
                    box_display = gr.Textbox(
                        label="Current Box", interactive=False
                    )

                gr.Markdown("---")

                predict_btn = gr.Button(
                    "▶  Predict", variant="primary", size="lg"
                )
                save_btn = gr.Button(
                    "💾  Save",
                    variant="secondary",
                    size="lg",
                    elem_id="save_btn",
                )
                status_box = gr.Textbox(
                    label="Status", interactive=False, lines=2, max_lines=4
                )

            # ── right column — canvas + result
            with gr.Column(scale=2, min_width=420):
                canvas = gr.Image(
                    label="Canvas  — click to place prompts",
                    type="numpy",
                    interactive=True,
                    elem_id="canvas",
                )
                result_img = gr.Image(
                    label="Segmentation Result",
                    type="numpy",
                    interactive=False,
                )

        # ── wire events
        mode.change(
            on_mode_change,
            inputs=mode,
            outputs=[point_group, box_group, click_action],
        )

        upload.upload(
            on_upload,
            inputs=upload,
            outputs=[
                orig_state,
                canvas,
                points_state,
                labels_state,
                stem_state,
                box_tl_state,
                box_br_state,
                result_state,
                points_display,
                box_display,
            ],
        )

        canvas.select(
            on_canvas_click,
            inputs=[
                orig_state,
                points_state,
                labels_state,
                fg_bg,
                mode,
                click_action,
                box_tl_state,
                box_br_state,
            ],
            outputs=[
                canvas,
                points_state,
                labels_state,
                box_tl_state,
                box_br_state,
                points_display,
                box_display,
            ],
        )

        undo_btn.click(
            on_undo_point,
            inputs=[
                orig_state,
                points_state,
                labels_state,
                box_tl_state,
                box_br_state,
            ],
            outputs=[canvas, points_state, labels_state, points_display, box_display],
        )

        clrpt_btn.click(
            on_clear_points,
            inputs=[orig_state, box_tl_state, box_br_state],
            outputs=[
                canvas,
                points_state,
                labels_state,
                points_display,
                box_display,
            ],
        )

        clrbox_btn.click(
            on_clear_box,
            inputs=[orig_state, points_state, labels_state],
            outputs=[
                canvas,
                box_tl_state,
                box_br_state,
                points_display,
                box_display,
            ],
        )

        predict_btn.click(
            on_predict,
            inputs=[
                orig_state,
                points_state,
                labels_state,
                mode,
                box_tl_state,
                box_br_state,
                stem_state,
            ],
            outputs=[
                result_img,
                result_state,
                status_box,
                points_display,
                box_display,
            ],
        )

        add_point_coord_btn.click(
            add_point_from_coords,
            inputs=[
                orig_state,
                points_state,
                labels_state,
                fg_bg,
                point_coord_input,
            ],
            outputs=[
                canvas,
                points_state,
                labels_state,
                points_display,
                box_display,
            ],
        )

        set_box_coord_btn.click(
            set_box_from_coords,
            inputs=[orig_state, points_state, labels_state, box_coord_input],
            outputs=[
                canvas,
                box_tl_state,
                box_br_state,
                points_display,
                box_display,
            ],
        )

        save_btn.click(
            on_save,
            inputs=[result_state],
            outputs=[status_box],
        )

    # ══════════════════════════════════════════════════════════════════════════
    #  Tab 2 — Text Grounding
    # ══════════════════════════════════════════════════════════════════════════
    with gr.Tab("Text Grounding"):

        # ── persistent state
        text_orig_state = gr.State(None)
        text_stem_state = gr.State("output_text")
        text_result_state = gr.State(None)

        gr.Markdown(
            "**1** Upload &nbsp;·&nbsp; "
            "**2** Enter a text description &nbsp;·&nbsp; "
            "**3** Predict &nbsp;·&nbsp; "
            "**4** Save"
        )

        with gr.Row():

            # ── left column
            with gr.Column(scale=1, min_width=300):
                text_upload = gr.Image(
                    label="Upload Image",
                    type="filepath",
                    height=180,
                )

                text_prompt_input = gr.Textbox(
                    label="Text Prompt",
                    placeholder='e.g. "dog", "red car on the left"',
                    lines=1,
                )

                confidence_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.5,
                    step=0.05,
                    label="Confidence Threshold",
                )

                gr.Markdown("---")

                text_predict_btn = gr.Button(
                    "▶  Predict", variant="primary", size="lg"
                )
                text_save_btn = gr.Button(
                    "💾  Save",
                    variant="secondary",
                    size="lg",
                    elem_id="save_btn",
                )
                text_status_box = gr.Textbox(
                    label="Status", interactive=False, lines=2, max_lines=4
                )

            # ── right column
            with gr.Column(scale=2, min_width=420):
                text_canvas = gr.Image(
                    label="Image Preview",
                    type="numpy",
                    interactive=False,
                    elem_id="text_canvas",
                )
                text_result_img = gr.Image(
                    label="Segmentation Result",
                    type="numpy",
                    interactive=False,
                )

        # ── wire events
        text_upload.upload(
            on_text_upload,
            inputs=text_upload,
            outputs=[
                text_orig_state,
                text_canvas,
                text_stem_state,
                text_result_state,
                text_status_box,
            ],
        )

        text_predict_btn.click(
            on_text_predict,
            inputs=[
                text_orig_state,
                text_prompt_input,
                confidence_slider,
                text_stem_state,
            ],
            outputs=[text_result_img, text_result_state, text_status_box],
        )

        text_save_btn.click(
            on_text_save,
            inputs=[text_result_state],
            outputs=[text_status_box],
        )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
        theme=gr.themes.Soft(),
    )
