"""ComfyUI API-format workflow loading, node detection and parameter editing.

One workflow can be driven either as text-to-image (empty latent) or
image-to-image (encoded reference image); the detection layer figures out which
nodes carry the prompt, the canvas, the seed, the initial image and the
diffusion strength, and :func:`apply_generation` writes the requested values in.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import WorkflowInvalid

MODES = ("txt2img", "img2img")

# class_type -> {input key -> human readable model kind}
MODEL_INPUT_KEYS: dict[str, dict[str, str]] = {
    "UNETLoader": {"unet_name": "unet"},
    "CheckpointLoaderSimple": {"ckpt_name": "checkpoint"},
    "CLIPLoader": {"clip_name": "clip"},
    "VAELoader": {"vae_name": "vae"},
    "LoraLoader": {"lora_name": "lora"},
    "LoraLoaderModelOnly": {"lora_name": "lora"},
    "ControlNetLoader": {"control_net_name": "controlnet"},
    "CLIPVisionLoader": {"clip_name": "clip_vision"},
    "UpscaleModelLoader": {"model_name": "upscale_model"},
}

SAMPLER_CLASS_HINTS = ("KSampler", "SamplerCustom")
SEED_KEYS = ("noise_seed", "seed")
STEPS_KEYS = ("steps",)
RESIZE_CLASS_HINTS = ("ImageScale", "ImageResize")
INIT_IMAGE_CLASS_HINTS = ("LoadImage", "LoadImageMask", "ImageLoad")


@dataclass
class WorkflowSpec:
    """Detected editable parameters of one workflow."""

    prompt_node: str | None = None
    prompt_class: str | None = None
    prompt_mode: str = "text"  # "concat" (string_a/string_b) or "text"
    style_key: str = "string_a"
    subject_key: str = "string_b"
    negative_node: str | None = None
    negative_class: str | None = None
    size_node: str | None = None
    size_class: str | None = None
    resize_node: str | None = None
    resize_class: str | None = None
    init_image_node: str | None = None
    init_image_class: str | None = None
    init_image_key: str | None = None
    latent_source: str | None = None  # "empty" | "image"
    seed_node: str | None = None
    seed_class: str | None = None
    seed_key: str | None = None
    steps_key: str | None = None
    strength_mode: str | None = None  # "denoise" | "start_at_step"
    strength_node: str | None = None
    strength_key: str | None = None
    save_node: str | None = None
    save_class: str | None = None
    save_image_nodes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "prompt_node": self.prompt_node,
            "prompt_class": self.prompt_class,
            "prompt_mode": self.prompt_mode,
            "style_key": self.style_key if self.prompt_mode == "concat" else None,
            "subject_key": self.subject_key if self.prompt_mode == "concat" else "text",
            "negative_node": self.negative_node,
            "negative_class": self.negative_class,
            "size_node": self.size_node,
            "size_class": self.size_class,
            "resize_node": self.resize_node,
            "init_image_node": self.init_image_node,
            "init_image_class": self.init_image_class,
            "latent_source": self.latent_source,
            "seed_node": self.seed_node,
            "seed_class": self.seed_class,
            "seed_key": self.seed_key,
            "steps_key": self.steps_key,
            "strength_mode": self.strength_mode,
            "strength_node": self.strength_node,
            "strength_key": self.strength_key,
            "save_node": self.save_node,
            "save_class": self.save_class,
            "save_image_nodes": list(self.save_image_nodes),
            "warnings": list(self.warnings),
        }

    @property
    def supports_img2img(self) -> bool:
        return self.init_image_node is not None and self.strength_mode is not None

    @property
    def supports_txt2img(self) -> bool:
        return self.latent_source != "image"


def _class_type(node: dict[str, Any]) -> str:
    return str(node.get("class_type") or "")


def _inputs(node: dict[str, Any]) -> dict[str, Any]:
    inputs = node.get("inputs")
    return inputs if isinstance(inputs, dict) else {}


def _link_target(value: Any) -> str | None:
    if isinstance(value, (list, tuple)) and value:
        return str(value[0])
    return None


def load_workflow(path: Path) -> dict[str, Any]:
    """Read and structurally validate a ComfyUI API-format workflow file."""
    if not path.is_file():
        raise WorkflowInvalid(
            f"Workflow file not found: {path}",
            hint="Set WORKFLOW_PATH / WORKFLOW_IMG2IMG (or the workflow keys in COMFY_CONFIG) to existing JSON files.",
            details={"path": str(path)},
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise WorkflowInvalid(f"Workflow file is not readable: {path} ({exc})", details={"path": str(path)}) from exc
    except json.JSONDecodeError as exc:
        raise WorkflowInvalid(
            f"Workflow file is not valid JSON: {path} ({exc})",
            details={"path": str(path), "line": exc.lineno, "column": exc.colno},
        ) from exc
    if not isinstance(data, dict) or not data:
        raise WorkflowInvalid(
            f"Workflow must be a non-empty JSON object in ComfyUI API format: {path}",
            details={"path": str(path)},
        )
    malformed = [
        node_id
        for node_id, node in data.items()
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict)
    ]
    if malformed:
        raise WorkflowInvalid(
            "Workflow contains malformed nodes (missing 'inputs'): " + ", ".join(malformed[:8]),
            details={"path": str(path), "malformed_nodes": malformed},
        )
    return data


def required_models(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the model/VAE/clip files the workflow loads, with their node context."""
    requirements: list[dict[str, Any]] = []
    for node_id, node in workflow.items():
        class_type = _class_type(node)
        mapping = MODEL_INPUT_KEYS.get(class_type)
        if not mapping:
            continue
        inputs = _inputs(node)
        for input_key, kind in mapping.items():
            value = inputs.get(input_key)
            if isinstance(value, str) and value.strip():
                requirements.append(
                    {
                        "node": str(node_id),
                        "class_type": class_type,
                        "input": input_key,
                        "kind": kind,
                        "file": value,
                    }
                )
    return requirements


def _is_resize_node(class_type: str, inputs: dict[str, Any]) -> bool:
    if not any(hint in class_type for hint in RESIZE_CLASS_HINTS):
        return False
    return isinstance(inputs.get("width"), int) and isinstance(inputs.get("height"), int)


def detect_nodes(workflow: dict[str, Any]) -> WorkflowSpec:
    """Best-effort detection of the nodes that carry prompt/seed/size/save/init-image."""
    spec = WorkflowSpec()
    node_ids = list(workflow.keys())

    concat_id: str | None = None
    for node_id in node_ids:
        node = workflow[node_id]
        inputs = _inputs(node)
        class_type = _class_type(node)
        if "StringConcat" in class_type or ("string_a" in inputs and "string_b" in inputs):
            concat_id = node_id
            break

    sampler_ids = [
        node_id for node_id in node_ids if any(hint in _class_type(workflow[node_id]) for hint in SAMPLER_CLASS_HINTS)
    ]

    positive_target: str | None = None
    negative_target: str | None = None
    for node_id in sampler_ids:
        inputs = _inputs(workflow[node_id])
        positive_target = positive_target or _link_target(inputs.get("positive"))
        negative_target = negative_target or _link_target(inputs.get("negative"))

    if concat_id is not None:
        spec.prompt_node = concat_id
        spec.prompt_class = _class_type(workflow[concat_id])
        spec.prompt_mode = "concat"
    elif positive_target is not None and "CLIPTextEncode" in _class_type(workflow.get(positive_target, {})):
        spec.prompt_node = positive_target
        spec.prompt_class = _class_type(workflow[positive_target])
        spec.prompt_mode = "text"

    if spec.prompt_node is None:
        for node_id in node_ids:
            node = workflow[node_id]
            inputs = _inputs(node)
            text = inputs.get("text")
            if (
                "CLIPTextEncode" in _class_type(node)
                and isinstance(text, str)
                and text.strip()
                and node_id != negative_target
            ):
                spec.prompt_node = node_id
                spec.prompt_class = _class_type(node)
                spec.prompt_mode = "text"
                spec.warnings.append(
                    f"No StringConcatenate node found; falling back to CLIPTextEncode node {node_id} for the prompt."
                )
                break

    if negative_target is not None and "CLIPTextEncode" in _class_type(workflow.get(negative_target, {})):
        spec.negative_node = negative_target
        spec.negative_class = _class_type(workflow[negative_target])
    else:
        for node_id in node_ids:
            node = workflow[node_id]
            inputs = _inputs(node)
            if (
                "CLIPTextEncode" in _class_type(node)
                and node_id != spec.prompt_node
                and isinstance(inputs.get("text"), str)
                and not inputs["text"].strip()
            ):
                spec.negative_node = node_id
                spec.negative_class = _class_type(node)
                break

    # -- initial image / latent source (image-to-image) ---------------------
    for node_id in node_ids:
        node = workflow[node_id]
        inputs = _inputs(node)
        class_type = _class_type(node)
        if any(hint == class_type or class_type.startswith(hint) for hint in INIT_IMAGE_CLASS_HINTS):
            if isinstance(inputs.get("image"), str):
                spec.init_image_node = node_id
                spec.init_image_class = class_type
                spec.init_image_key = "image"
                break

    for node_id in sampler_ids:
        latent_target = _link_target(_inputs(workflow[node_id]).get("latent_image"))
        if latent_target is None:
            continue
        latent_class = _class_type(workflow.get(latent_target, {}))
        spec.latent_source = "empty" if "EmptyLatent" in latent_class else "image"
        break

    # -- canvas: EmptyLatentImage for txt2img, ImageScale resize for img2img --
    for node_id in node_ids:
        node = workflow[node_id]
        inputs = _inputs(node)
        class_type = _class_type(node)
        if "EmptyLatent" in class_type and isinstance(inputs.get("width"), int) and isinstance(inputs.get("height"), int):
            spec.size_node = node_id
            spec.size_class = class_type
            break
    for node_id in node_ids:
        node = workflow[node_id]
        inputs = _inputs(node)
        class_type = _class_type(node)
        if _is_resize_node(class_type, inputs):
            spec.resize_node = node_id
            spec.resize_class = class_type
            break
    if spec.size_node is None and spec.resize_node is not None:
        spec.size_node = spec.resize_node
        spec.size_class = spec.resize_class
    if spec.size_node is None:
        for node_id in node_ids:
            node = workflow[node_id]
            inputs = _inputs(node)
            if isinstance(inputs.get("width"), int) and isinstance(inputs.get("height"), int):
                spec.size_node = node_id
                spec.size_class = _class_type(node)
                spec.warnings.append(
                    f"No EmptyLatentImage node found; using node {node_id} for width/height."
                )
                break

    search_order = sampler_ids + [node_id for node_id in node_ids if node_id not in sampler_ids]
    for node_id in search_order:
        inputs = _inputs(workflow[node_id])
        for seed_key in SEED_KEYS:
            if seed_key in inputs:
                spec.seed_node = node_id
                spec.seed_class = _class_type(workflow[node_id])
                spec.seed_key = seed_key
                break
        if spec.seed_node is not None:
            for steps_key in STEPS_KEYS:
                if steps_key in inputs:
                    spec.steps_key = steps_key
            break

    # -- diffusion strength: KSampler.denoise or KSamplerAdvanced.start_at_step
    for node_id in sampler_ids:
        inputs = _inputs(workflow[node_id])
        if "denoise" in inputs:
            spec.strength_mode = "denoise"
            spec.strength_node = node_id
            spec.strength_key = "denoise"
            break
        if "start_at_step" in inputs:
            spec.strength_mode = "start_at_step"
            spec.strength_node = node_id
            spec.strength_key = "start_at_step"
            break

    for node_id in node_ids:
        node = workflow[node_id]
        if "SaveImage" in _class_type(node):
            spec.save_node = node_id
            spec.save_class = _class_type(node)
            break
    spec.save_image_nodes = [
        node_id
        for node_id in node_ids
        if isinstance(_inputs(workflow[node_id]).get("images"), (list, tuple))
        and ("Save" in _class_type(workflow[node_id]) or "Preview" in _class_type(workflow[node_id]))
    ]
    if spec.save_node is None and spec.save_image_nodes:
        spec.save_node = spec.save_image_nodes[0]
        spec.save_class = _class_type(workflow[spec.save_node])
        spec.warnings.append(
            f"No SaveImage node found; falling back to image output node {spec.save_node}."
        )

    return spec


def validate_spec(spec: WorkflowSpec, mode: str = "txt2img") -> None:
    """Raise WorkflowInvalid when the workflow cannot drive the requested mode."""
    problems: list[str] = []
    if spec.prompt_node is None:
        problems.append("no prompt text node (StringConcatenate / CLIPTextEncode) found")
    if spec.seed_node is None:
        problems.append("no sampler node with a noise_seed/seed input found")
    if spec.save_node is None and not spec.save_image_nodes:
        problems.append("no SaveImage-like node with an images output found")
    if mode == "img2img":
        if spec.init_image_node is None:
            problems.append("no LoadImage node with an 'image' input found (needed for image-to-image)")
        if spec.strength_mode is None:
            problems.append(
                "no diffusion-strength input found (KSampler.denoise or KSamplerAdvanced.start_at_step)"
            )
        if spec.size_node is None:
            problems.append("no resize node with numeric width/height (ImageScale) found")
    else:
        if spec.size_node is None:
            problems.append("no node with numeric width/height (EmptyLatentImage) found")
        if spec.latent_source == "image":
            problems.append(
                "workflow feeds the sampler from an encoded image (VAEEncode); "
                "use mode='img2img' or point WORKFLOW_PATH at a text-to-image workflow"
            )
    if problems:
        raise WorkflowInvalid(
            f"Workflow cannot run mode '{mode}': " + "; ".join(problems),
            details={"mode": mode, "problems": problems, "parameters": spec.summary()},
        )


def _effective_steps(workflow: dict[str, Any], spec: WorkflowSpec, steps: int | None) -> int:
    if steps is not None:
        return int(steps)
    if spec.strength_node is not None:
        raw = _inputs(workflow[spec.strength_node]).get("steps")
        if isinstance(raw, (int, float)) and int(raw) > 0:
            return int(raw)
    return 10


def _strength_to_start_step(strength: float, steps: int) -> int:
    # strength 1.0 -> start at step 0 (full re-noise); strength 0.2 -> last 20% of steps
    start = int(round(steps * (1.0 - float(strength))))
    return max(0, min(int(steps), start))


def apply_generation(
    workflow: dict[str, Any],
    spec: WorkflowSpec,
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    style_prefix: str | None = None,
    negative_prompt: str | None = None,
    steps: int | None = None,
    filename_prefix: str | None = None,
    mode: str = "txt2img",
    strength: float | None = None,
    init_image: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a copy of the workflow with the generation parameters applied."""
    edited = copy.deepcopy(workflow)
    applied: dict[str, Any] = {"mode": mode}

    prompt_inputs = _inputs(edited[spec.prompt_node])
    if spec.prompt_mode == "concat":
        prompt_inputs[spec.subject_key] = prompt
        if style_prefix is not None:
            prompt_inputs[spec.style_key] = style_prefix
        applied["prompt"] = {"node": spec.prompt_node, "mode": "concat", "key": spec.subject_key}
    else:
        text = f"{style_prefix} {prompt}".strip() if style_prefix else prompt
        prompt_inputs["text"] = text
        applied["prompt"] = {"node": spec.prompt_node, "mode": "text", "key": "text"}

    if negative_prompt is not None:
        if spec.negative_node is not None:
            _inputs(edited[spec.negative_node])["text"] = negative_prompt
            applied["negative"] = {"node": spec.negative_node, "applied": True}
        else:
            applied["negative"] = {"applied": False, "reason": "workflow has no negative CLIPTextEncode node"}

    size_inputs = _inputs(edited[spec.size_node])
    size_inputs["width"] = width
    size_inputs["height"] = height
    applied["size"] = {
        "node": spec.size_node,
        "width": width,
        "height": height,
        "node_class": spec.size_class,
    }

    seed_inputs = _inputs(edited[spec.seed_node])
    seed_inputs[spec.seed_key] = seed
    applied["seed"] = {"node": spec.seed_node, "key": spec.seed_key, "value": seed}

    if steps is not None:
        if spec.steps_key is None:
            raise WorkflowInvalid(
                f"Workflow sampler node {spec.seed_node} has no 'steps' input to override.",
                details={"node": spec.seed_node},
            )
        _inputs(edited[spec.seed_node])[spec.steps_key] = steps
        applied["steps"] = {"node": spec.seed_node, "key": spec.steps_key, "value": steps}

    if mode == "img2img":
        if init_image is None or spec.init_image_node is None:
            raise WorkflowInvalid(
                "image-to-image requested but the workflow has no LoadImage node to receive the reference image.",
                details={"parameters": spec.summary()},
            )
        _inputs(edited[spec.init_image_node])[spec.init_image_key or "image"] = init_image
        applied["init_image"] = {
            "node": spec.init_image_node,
            "class_type": spec.init_image_class,
            "value": init_image,
        }
        if strength is not None:
            if spec.strength_mode == "denoise":
                _inputs(edited[spec.strength_node])["denoise"] = float(strength)
                applied["strength"] = {
                    "node": spec.strength_node,
                    "key": "denoise",
                    "value": float(strength),
                }
            elif spec.strength_mode == "start_at_step":
                effective_steps = _effective_steps(edited, spec, steps)
                start_step = _strength_to_start_step(strength, effective_steps)
                _inputs(edited[spec.strength_node])["start_at_step"] = start_step
                applied["strength"] = {
                    "node": spec.strength_node,
                    "key": "start_at_step",
                    "value": float(strength),
                    "start_at_step": start_step,
                    "steps": effective_steps,
                }
            else:
                raise WorkflowInvalid(
                    "image-to-image needs a KSampler 'denoise' or KSamplerAdvanced 'start_at_step' input.",
                    details={"parameters": spec.summary()},
                )

    if filename_prefix and spec.save_node is not None:
        _inputs(edited[spec.save_node])["filename_prefix"] = filename_prefix
        applied["filename_prefix"] = {"node": spec.save_node, "value": filename_prefix}

    return edited, applied
