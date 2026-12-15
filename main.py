"""ComfyUI Studio - LLM-driven image generation plugin for KiraAI.

Design:
- The LLM decides everything creative (prompt content, resolution, count) via a
  registered tool. Built-in positive/negative quality words are injected by the
  plugin so the LLM only writes the actual scene description.
- Tool calls have a hard 60s framework timeout (asyncio.wait_for + cancel), so
  the tool only waits ``sync_wait_seconds`` for the job; if it is still running
  the job continues in a background task and the result is sent directly later.
"""

import asyncio
import copy
import json
import math
import random
import re
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from core.chat.message_elements import Image, Text
from core.chat.message_utils import MessageChain
from core.utils.network import download_file
from core.utils.path_utils import get_data_path
from core.plugin import (
    BasePlugin,
    PluginContext,
    PluginPage,
    PageMenu,
    logger,
    on,
    register,
)

from .comfy_client import ComfyClient, ComfyClientError
from .workflow_templates import compile_template, build_template, TemplateError
from .image_inputs import ImageInputStore, ImageInputError

PLUGIN_ID = "comfyui_studio"

#: Module-level job registry: survives plugin re-init (config save hot-reload).
_JOBS: list[dict] = []
_TASKS: set[asyncio.Task] = set()
_SEED_SPACE = 2**48
_SEED_PENDING: dict[Path, set[int]] = {}
_JOBS_MAX = 50

TOOL_DESCRIPTION = (
    "根据对话自主决定是否绘图或改图，无需用户操作。每次绘图依次调用本工具两次，不要并行。"
    "第一步仅传 action=select 和 model（一个模型组编号或完整名称），等返回该组资料。"
    "第二步传 action=generate、返回的 selection 和你编写的 prompt，可选尺寸和 LoRA。"
    "默认每次只生成一张图片。除非用户明确要求生成多张图片，否则禁止自行增加生成张数。"
    "文生图不传图片参数；改图必须选支持图生图的组，传 image_index 或 source_image，不能用文生图冒充。"
    "图片由插件自动发到会话，不要重复提交。"
)

LORA_PARAMS = {
    "type": "array",
    "description": "根据画面和资料库自主选用零个或多个 LoRA。按资料库范围自主选择一个权重 weight 和所需段号，叠加时适当降低权重。插件负责添加激活词，不要把激活词写进 prompt。",
    "items": {"type": "object", "required": ["name"], "properties": {
        "name": {"type": "string", "description": "资料库中的完整文件名"},
        "weight": {"type": "number", "minimum": -1, "maximum": 2,
                   "description": "在该 LoRA 的范围内选择一个权重，省略时用推荐值。"},
        "segments": {"type": "array", "items": {"type": "integer", "minimum": 1},
                     "description": "选择该 LoRA 的激活词段号，从 1 开始；必带段自动添加，不要同时选择互斥描述。"},
    }},
}

DRAW_PARAMS = {
    "type": "object", "required": ["action"],
    "properties": {
        "action": {"type": "string", "enum": ["select", "generate"]},
        "model": {"type": "string", "description": "select 时必填，模型组编号或完整名称"},
        "selection": {"type": "string", "description": "generate 时必填，原样复制本轮 select 返回的编号"},
        "prompt": {"type": "string", "description": "generate 时必填，画面或修改目标"},
        "source_image": {"type": "string", "description": "改图原图链接或 input:上传编号，不编造链接或路径"},
        "image_index": {"type": "integer", "minimum": 1, "description": "改图时当前或明确引用消息中的原图序号，从 1 开始"},
        "denoise": {"type": "number", "minimum": 0, "maximum": 1, "description": "重绘幅度 0~1；默认 0.6"},
        "width": {"type": "integer", "minimum": 0, "description": "输出宽度；文生图默认 1024，改图默认跟随原图"},
        "height": {"type": "integer", "minimum": 0, "description": "输出高度；文生图默认 1024，改图默认跟随原图"},
        "count": {"type": "integer", "minimum": 1, "description": "默认省略或填 1。仅当用户明确要求多张时才可填大于 1 的值。"},
        "resize_mode": {"type": "string", "enum": ["contain", "crop", "stretch"], "description": "留白适配、居中裁切、拉伸；默认等比留白"},
        "mask_image": {"type": "string", "description": "可选黑白蒙版链接或 input:上传编号"},
        "mask_index": {"type": "integer", "minimum": 1, "description": "可选蒙版在聊天附件中的序号；与 mask_image 二选一"},
        "reference_indices": {"type": "array", "maxItems": 2, "items": {"type": "integer", "minimum": 1}, "description": "额外参考图在聊天附件中的序号，如 [2,3]"},
        "reference_images": {"type": "array", "maxItems": 2, "items": {"type": "string"}, "description": "Qwen Edit Plus / 2.1 的额外参考图链接或上传编号"},
        "loras": LORA_PARAMS,
    },
}


def _now_str() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _new_job(source: str, session: str, prompt: str, width: int, height: int,
             count: int) -> dict:
    job = {
        "id": uuid.uuid4().hex[:12],
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "session": session,
        "prompt": prompt,
        "width": width,
        "height": height,
        "count": count,
        "status": "pending",
        "files": [],
        "loras": [],
        "error": "",
        "delivered": False,
        "deliver_directly": False,
        "done": asyncio.Event(),
    }
    _JOBS.append(job)
    while len(_JOBS) > _JOBS_MAX:
        _JOBS.pop(0)
    return job


def _job_public(job: dict) -> dict:
    """Serializable view of a job record (for the sidebar page)."""
    return {k: v for k, v in job.items() if k not in ("done", "preset") and not k.startswith("_")}


class ComfyStudioPlugin(BasePlugin):
    """ComfyUI generation with direct media delivery and a sidebar config page."""

    def __init__(self, ctx: PluginContext, cfg: dict):
        super().__init__(ctx, cfg)
        self._tasks = _TASKS
        self._data_dir = Path(ctx.get_plugin_data_dir())
        self._deliver_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    async def initialize(self):
        logger.info("[comfyui_studio] AI drawing tools ready")

    async def terminate(self):
        manager = getattr(self.ctx, "plugin_mgr", None)
        next_cfg = getattr(manager, "plugin_configs", {}).get(PLUGIN_ID)
        # Config saves replace the instance, but must not discard active jobs.
        if (next_cfg is not None and next_cfg is not self.plugin_cfg
                and manager.is_plugin_enabled(PLUGIN_ID)):
            return
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    # ------------------------------------------------------------------
    # config helpers
    # ------------------------------------------------------------------
    def _int(self, key: str, default: int) -> int:
        try:
            return int(self.plugin_cfg.get(key, default))
        except (TypeError, ValueError):
            return default

    def _float(self, key: str, default: float) -> float:
        try:
            return float(self.plugin_cfg.get(key, default))
        except (TypeError, ValueError):
            return default

    def _input_store(self) -> ImageInputStore:
        return ImageInputStore(
            self._data_dir / "inputs",
            max_bytes=max(1, min(100, self._int("img2img_max_input_mb", 20))) * 1048576,
            max_pixels=max(4096, min(100000000, self._int("img2img_max_input_pixels", 40000000))),
            downloader=download_file, timeout=min(45, self._float("request_timeout", 120)),
        )

    @staticmethod
    def _chain_images(chain, *, archived=False, depth=0) -> list:
        if depth > 2:
            return []
        direct, quoted = [], []
        for element in chain or []:
            if isinstance(element, dict):
                kind = element.get("type")
                if kind in ("image", "file") and (kind == "image" or str(element.get("mime", "")).startswith("image/")):
                    value = element.get("file")
                    if value and archived and element.get("file_type") == "archive":
                        path = (get_data_path() / value).resolve()
                        media_root = (get_data_path() / "session_media").resolve()
                        if path.is_relative_to(media_root):
                            direct.append({"kind": "trusted_path", "value": str(path)})
                elif kind == "reply":
                    quoted.extend(ComfyStudioPlugin._chain_images(element.get("chain"), archived=archived, depth=depth + 1))
                continue
            kind = getattr(getattr(element, "type", None), "value", "")
            if isinstance(element, Image) or (kind == "file" and str(getattr(element, "mime", "")).startswith("image/")):
                value = getattr(element, "file", None) or getattr(element, "image", None)
                file_type = getattr(element, "file_type", None)
                if value:
                    if file_type == "path":
                        direct.append({"kind": "trusted_path", "value": value})
                    elif file_type == "base64":
                        direct.append({"kind": "base64", "value": value})
                    else:
                        direct.append(value)
            elif kind == "reply" or element.__class__.__name__ == "Reply":
                quoted.extend(ComfyStudioPlugin._chain_images(getattr(element, "chain", None), depth=depth + 1))
        return direct + quoted

    @staticmethod
    def _current_chain(event):
        message = getattr(event, "message", None)
        if message is None:
            batch = getattr(event, "messages", None) or []
            message = batch[-1] if batch else None
        return getattr(message, "chain", None) or []

    async def _select_source(self, event, source_image=None, image_index=1):
        if source_image:
            return self._public_image_source(source_image)
        chain = self._current_chain(event)
        images = self._chain_images(chain)
        if not images:
            # A reply may carry only an ID. Resolve that exact quote, never scan recent messages.
            quote_id = next((getattr(e, "message_id", None) for e in chain
                             if getattr(getattr(e, "type", None), "value", "") == "reply"), None)
            if quote_id is not None:
                sid = getattr(event, "sid", None) or getattr(getattr(event, "session", None), "sid", "")
                lookup = getattr(getattr(self.ctx, "message_history", None), "get_message", None)
                if sid and lookup:
                    record = await lookup(session_id=sid, platform_message_id=quote_id)
                    images = self._chain_images(getattr(record, "chain", None), archived=True)
                if not images:
                    raise ImageInputError("无法读取引用的图片，请重新附带原图")
        if not images:
            raise ImageInputError("没有找到原图，请在当前消息附带图片或引用含图片的消息，再说明希望怎样修改")
        try:
            index = int(image_index)
        except (TypeError, ValueError) as exc:
            raise ImageInputError("图片序号必须从 1 开始") from exc
        if not 1 <= index <= len(images):
            raise ImageInputError(f"当前有 {len(images)} 张可用图片，请选择 1~{len(images)} 的图片序号")
        return images[index - 1]

    @staticmethod
    def _public_image_source(value):
        if not isinstance(value, str) or not value.strip():
            raise ImageInputError("图片来源必须是图片链接或上传编号")
        value = value.strip()
        if (value.startswith(("http://", "https://", "data:image/", "input:", "upload:"))
                or re.fullmatch(r"[0-9a-f]{32}", value)):
            return value
        raise ImageInputError("图片来源仅接受 HTTP(S) 图片链接或上传编号，不接受本地路径")

    def _optional_image_sources(self, mask_image=None, reference_images=None):
        mask = self._public_image_source(mask_image) if mask_image else None
        if reference_images is not None and not isinstance(reference_images, list):
            raise ImageInputError("额外参考图必须是图片链接或编号列表")
        references = reference_images or []
        if len(references) > 2:
            raise ImageInputError("最多可添加两张额外参考图")
        return mask, [self._public_image_source(value) for value in references]

    def _require_img2img(self, preset):
        if not preset or preset.get("supports_img2img") is not True:
            name = (preset or {}).get("name", "未指定")
            raise ImageInputError(f"模型组「{name}」仅支持文生图，无法上传图片进行图生图。请勿用文生图代替改图。")

    def _img2img_options(self, denoise=None, resize_mode=None) -> dict:
        try:
            amount = float(0.6 if denoise is None else denoise)
        except (TypeError, ValueError) as exc:
            raise ImageInputError("重绘幅度必须是 0~1 的数字") from exc
        if not math.isfinite(amount) or not 0 <= amount <= 1:
            raise ImageInputError("重绘幅度必须在 0~1 之间")
        mode = resize_mode or "contain"
        if mode not in ("contain", "crop", "stretch"):
            raise ImageInputError("请选择留白适配、居中裁切或拉伸")
        return {"denoise": amount, "resize_mode": mode}

    def _select_model(self, model):
        groups = self._get_presets()
        if not groups:
            raise ImageInputError("尚未配置模型组，请先添加并保存模型组。")
        if isinstance(model, str):
            query = model.strip()
            if re.fullmatch(r"#?[1-9][0-9]{0,5}", query):
                index = int(query.lstrip("#")) - 1
                if index < len(groups):
                    return groups[index]
            matches = [p for p in groups if p["name"].casefold() == query.casefold()]
            if len(matches) == 1:
                return matches[0]
        raise ImageInputError("每次只能选择一个有效模型组，请使用编号或完整组名：" +
                              "、".join(p["name"] for p in groups))

    # ------------------------------------------------------------------
    # generation pipeline
    # ------------------------------------------------------------------
    def _clamp_size(self, width: int, height: int, count: int) -> tuple[int, int, int]:
        """Clamp resolution to max side / max pixels; round to multiples of 8."""
        width = max(64, int(width or 1024))
        height = max(64, int(height or 1024))
        max_side = max(64, self._int("max_side", 1536))
        scale = min(1.0, max_side / max(width, height))
        width, height = max(64, int(width * scale)), max(64, int(height * scale))
        width = max(64, (width // 8) * 8)
        height = max(64, (height // 8) * 8)
        max_pixels = max(64 * 64, self._int("max_pixels", 1048576))
        if width * height > max_pixels:
            scale = (max_pixels / (width * height)) ** 0.5
            width = max(64, (int(width * scale) // 8) * 8)
            height = max(64, (int(height * scale) // 8) * 8)
            if width * height > max_pixels:
                width = max(64, min(width, (max_pixels // height // 8) * 8))
                height = max(64, min(height, (max_pixels // width // 8) * 8))
        count = max(1, min(self._int("max_batch", 4), int(count or 1)))
        return width, height, count

    def _build_graph(self, unet: str, clip: str, clip_type: str, vae: str,
                     weight_dtype: str, positive: str, negative: str,
                     width: int, height: int, batch: int, seed: int,
                     steps: int, cfg_scale: float, sampler: str,
                     scheduler: str, loras: Optional[list[dict]] = None,
                     input_image: Optional[str] = None, denoise: float = 1.0,
                     mask_image: Optional[str] = None, img2img_backend: str = "standard",
                     reference_images: Optional[list[str]] = None) -> dict:
        """Build an API graph in memory. Links are [node id, output slot]."""
        def node(kind, **inputs):
            return {"class_type": kind, "inputs": inputs}

        if unet.startswith("ckpt:"):
            graph = {"1": node("CheckpointLoaderSimple", ckpt_name=unet[5:])}
            clip_link, vae_link = ["1", 1], ["1", 2]
        else:
            graph = {
                "1": node("UNETLoader", unet_name=unet, weight_dtype=weight_dtype),
                "2": node("CLIPLoader", clip_name=clip, type=clip_type, device="default"),
                "3": node("VAELoader", vae_name=vae),
            }
            clip_link, vae_link = ["2", 0], ["3", 0]
        graph.update({
            "4": node("CLIPTextEncode", text=positive, clip=clip_link),
            "5": node("CLIPTextEncode", text=negative, clip=clip_link),
            "6": node("EmptyLatentImage", width=width, height=height, batch_size=batch),
            "7": node("KSampler", model=["1", 0], positive=["4", 0], negative=["5", 0],
                      latent_image=["6", 0], seed=seed, steps=steps, cfg=cfg_scale,
                      sampler_name=sampler, scheduler=scheduler, denoise=1.0),
            "8": node("VAEDecode", samples=["7", 0], vae=vae_link),
            "9": node("SaveImage", images=["8", 0], filename_prefix="kira_studio"),
        })
        model_key = re.sub(r"[^a-z0-9]", "", unet.lower())
        if not input_image and "krea2" in model_key and "raw" not in model_key:
            graph["5"] = node("ConditioningZeroOut", conditioning=["4", 0])
        if not input_image and "qwenimage21" in model_key:
            graph["4"] = node("TextEncodeQwenImage21", clip=clip_link, vae=vae_link,
                              prompt=positive, negative_prompt=negative, resolution=1024)
            del graph["5"]
            graph["7"]["inputs"]["negative"] = ["4", 1]
        if input_image:
            graph["10"] = {"class_type": "LoadImage", "inputs": {"image": input_image}}
            graph["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": vae_link}}
            graph["11"] = {"class_type": "RepeatLatentBatch", "inputs": {"samples": ["6", 0], "amount": batch}}
            graph["7"]["inputs"].update(latent_image=["11", 0], denoise=denoise)
            if mask_image:
                graph["12"] = {"class_type": "LoadImage", "inputs": {"image": mask_image}}
                graph["13"] = {"class_type": "ImageToMask", "inputs": {"image": ["12", 0], "channel": "red"}}
                graph["6"] = {"class_type": "VAEEncodeForInpaint", "inputs": {
                    "pixels": ["10", 0], "vae": vae_link, "mask": ["13", 0], "grow_mask_by": 6,
                }}
                graph["14"] = {"class_type": "ImageCompositeMasked", "inputs": {
                    "destination": ["17", 0], "source": ["8", 0], "x": 0, "y": 0,
                    "resize_source": False, "mask": ["13", 0],
                }}
                graph["17"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["10", 0], "amount": batch}}
                graph["9"]["inputs"]["images"] = ["14", 0]
            if img2img_backend in ("qwen_edit", "qwen_edit_plus"):
                node_type = "TextEncodeQwenImageEditPlus" if img2img_backend == "qwen_edit_plus" else "TextEncodeQwenImageEdit"
                image_key = "image1" if img2img_backend == "qwen_edit_plus" else "image"
                reference_links = {}
                for index, reference in enumerate(reference_images or []):
                    node_id = str(15 + index)
                    graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": reference}}
                    reference_links[f"image{index + 2}"] = [node_id, 0]
                for node_id, prompt in (("4", positive), ("5", negative)):
                    graph[node_id] = {"class_type": node_type, "inputs": {
                        "clip": clip_link, "prompt": prompt, "vae": vae_link,
                        image_key: ["10", 0], **reference_links,
                    }}
            elif img2img_backend == "qwen_image_2_1":
                image_links = {"images.image_1": ["10", 0]}
                for index, reference in enumerate(reference_images or []):
                    node_id = str(15 + index)
                    graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": reference}}
                    image_links[f"images.image_{index + 2}"] = [node_id, 0]
                graph["4"] = {"class_type": "TextEncodeQwenImage21", "inputs": {
                    "clip": clip_link, "prompt": positive, "negative_prompt": negative,
                    "vae": vae_link, "resolution": 0, **image_links,
                }}
                del graph["5"]
                graph["7"]["inputs"]["negative"] = ["4", 1]
                if not mask_image:
                    # Native Qwen conditioning already produces the input latent.
                    del graph["6"]
                    graph["11"]["inputs"]["samples"] = ["4", 2]
        self._apply_loras(graph, loras or [])
        return graph

    @staticmethod
    def _apply_loras(graph: dict, loras: list[dict]) -> None:
        """Chain LoraLoader nodes between the model/clip loaders and consumers."""
        if not loras:
            return
        base_clip = graph["4"]["inputs"]["clip"]
        prev_model, prev_clip = graph["7"]["inputs"]["model"], base_clip
        next_id = max((int(k) for k in graph if str(k).isdigit()), default=0) + 1
        for lora in loras:
            node_id = str(next_id)
            next_id += 1
            graph[node_id] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "lora_name": lora["name"],
                    "strength_model": lora["strength_model"],
                    "strength_clip": lora["strength_clip"],
                    "model": prev_model,
                    "clip": prev_clip,
                },
            }
            prev_model, prev_clip = [node_id, 0], [node_id, 1]
        for node in graph.values():
            inputs = node.get("inputs", {})
            if node.get("class_type") == "KSampler" and inputs.get("model") == ["1", 0]:
                inputs["model"] = prev_model
            elif node.get("class_type") in ("CLIPTextEncode", "TextEncodeQwenImageEdit", "TextEncodeQwenImageEditPlus", "TextEncodeQwenImage21") and inputs.get("clip") == base_clip:
                inputs["clip"] = prev_clip

    @staticmethod
    def _weight_number(value, fallback):
        if isinstance(value, bool):
            return fallback
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return fallback
        return max(-1.0, min(2.0, number)) if math.isfinite(number) else fallback

    @classmethod
    def _weight_range(cls, item):
        rec = cls._weight_number(item.get("strength"), 0.8)
        low, high = (min(0.4, rec), max(1.0, rec)) if rec > 0 else (rec, 0.0)
        low = cls._weight_number(item.get("strength_min"), low)
        high = cls._weight_number(item.get("strength_max"), high)
        if low > high:
            low = high = rec  # An inconsistent external config cannot widen the range.
        return {"min": low, "max": high, "recommended": max(low, min(high, rec))}

    @classmethod
    def _selected_weight(cls, item, value):
        limits = cls._weight_range(item)
        weight = cls._weight_number(value, limits["recommended"])
        return max(limits["min"], min(limits["max"], weight))

    def _lora_library(self) -> dict:
        """Only catalogued files are candidates; no LoRA is applied by default."""
        entries = self.plugin_cfg.get("lora_library")
        if entries is None:
            # Older configurations used one filename:strength per line.
            entries = []
            for raw in str(self.plugin_cfg.get("default_loras") or "").splitlines():
                name, sep, weight = raw.strip().rpartition(":")
                entries.append({"name": name if sep else raw.strip(), "strength": weight or 1})
        result = {}
        for item in entries if isinstance(entries, list) else []:
            if not isinstance(item, dict) or not item.get("enabled", True):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            segments = [seg for seg in item.get("segments") or []
                        if isinstance(seg, dict) and str(seg.get("text") or "").strip()]
            result[name] = {**item, "segments": segments}
        return result

    @staticmethod
    def _lora_matches(item, preset):
        ids = item.get("group_ids")
        if ids is None:
            return True
        group_id = (preset or {}).get("group_id")
        return bool(group_id) and isinstance(ids, list) and group_id in ids

    def _lora_catalog(self, preset):
        catalog = []
        for name, item in self._lora_library().items():
            if not self._lora_matches(item, preset):
                continue
            parts = [{"段号": i, "用途": seg.get("description") or seg["text"],
                      "必带": bool(seg.get("always"))}
                     for i, seg in enumerate(item["segments"], 1)]
            catalog.append({"name": name, "用途": item.get("description", ""), "分段": parts,
                            "weight": self._weight_range(item)})
        return catalog

    def _resolve_loras(self, tool_loras, available: list[str], preset=None) -> list[dict]:
        library = self._lora_library()
        choices = {}
        for selection in tool_loras or []:
            if not isinstance(selection, dict):
                continue
            name = str(selection.get("name") or "").strip()
            if name not in library or name not in available or not self._lora_matches(library[name], preset):
                continue
            choice = choices.setdefault(name, {"segments": set()})
            if "weight" in selection:
                choice["weight"] = selection["weight"]
            chosen = choice["segments"]
            indexes = selection.get("segments")
            if isinstance(indexes, list):
                chosen.update(n for n in indexes if type(n) is int and n > 0)
            elif len(library[name]["segments"]) == 1:
                chosen.add(1)
        resolved = []
        for name, choice in choices.items():
            item = library[name]
            strength = self._selected_weight(item, choice.get("weight"))
            clip = 0.0 if item.get("model_only") or item.get("clip") == 0 else strength
            if strength == 0:
                continue
            words = [str(seg["text"]).strip() for i, seg in enumerate(item["segments"], 1)
                     if seg.get("always") or i in choice["segments"]]
            resolved.append({"name": name, "strength_model": strength,
                             "strength_clip": clip,
                             "triggers": words})
        return resolved

    @staticmethod
    def _with_triggers(prompt, loras):
        # Preserve weighted expressions and phrases; deduplicate whole segments only.
        seen = {part.strip().casefold() for part in prompt.split(",")}
        words = []
        for lora in loras:
            for text in lora["triggers"]:
                key = text.strip(" ,").casefold()
                if key and key not in seen:
                    words.append(text.strip(" ,"))
                    seen.add(key)
        return ", ".join([*words, prompt])

    def _positive_prompt(self, prompt: str, preset: Optional[dict] = None) -> str:
        """Combine the selected group’s quality prefix with the scene."""
        quality = str((preset or {}).get("positive_quality") or "").strip()
        quality = quality.strip().rstrip(",")
        content = prompt.strip()
        return f"{quality}, {content}" if quality else content

    def _negative_prompt(self, preset: Optional[dict] = None) -> str:
        quality = str((preset or {}).get("negative_quality") or "").strip()
        return quality

    def _preset_cfg(self, preset: Optional[dict]) -> float:
        """Per-preset CFG; empty/0 inherits the global value."""
        raw = (preset or {}).get("cfg")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return self._float("cfg", 4.0)
        return value if value > 0 else self._float("cfg", 4.0)

    def _image_dir(self) -> Path:
        path = self._data_dir / "images"
        path.mkdir(parents=True, exist_ok=True)
        return path

    async def _deliver_job(self, job: dict):
        """Directly send a finished job's images to its session."""
        if job["delivered"]:
            return
        async with self._deliver_lock:
            await self._deliver_job_locked(job)

    async def _deliver_job_locked(self, job: dict):
        if job["delivered"]:
            return
        try:
            if job["status"] == "failed":
                await self.ctx.send_message_chain(
                    job["session"],
                    MessageChain([Text(f"绘图失败了：{job['error']}")]),
                )
                job["delivered"] = True
                return
            sent_files = job.setdefault("_delivered_files", [])
            for file_path in job["files"]:
                if file_path in sent_files:
                    continue
                await self.ctx.send_message_chain(
                    job["session"],
                    MessageChain([Image(image=str(file_path))]),
                )
                sent_files.append(file_path)
            job["delivered"] = True
            job.pop("delivery_error", None)
        except Exception as exc:  # noqa: BLE001 - delivery must never crash the job
            job["delivery_error"] = str(exc)
            logger.error("[comfyui_studio] direct send failed: %s", exc)

    async def _prepare_img2img_job(self, job: dict, client: ComfyClient, unet: str):
        store = self._input_store()
        data = await store.read(job["_source_image"])
        image = await asyncio.to_thread(store.decode, data)
        input_info = await store.save(data)
        job.update(input_id=input_info["id"], input_width=image.width, input_height=image.height)
        width, height = int(job["width"] or 0), int(job["height"] or 0)
        if width <= 0 and height <= 0:
            width, height = image.size
        elif width <= 0:
            width = round(height * image.width / image.height)
        elif height <= 0:
            height = round(width * image.height / image.width)
        width, height, count = self._clamp_size(width, height, job["count"])
        preset = job.get("preset") or {}
        custom = (preset.get("templates") or {}).get("img2img")
        if custom and (job.get("_mask_image") or job.get("_reference_images")):
            raise ImageInputError("当前图生图自定义模板只绑定一张原图，附加蒙版或参考图请使用通用模板")
        backend = "standard" if custom else preset.get("img2img_backend") or "auto"
        if backend == "auto":
            lowered = unet.lower()
            if "qwenimage21" in re.sub(r"[^a-z0-9]", "", lowered) or ("qwen" in lowered and "2.1" in lowered):
                backend = "qwen_image_2_1"
            elif "qwen" in lowered and "edit" in lowered:
                backend = "qwen_edit_plus" if any(s in lowered for s in ("plus", "2509", "2511")) else "qwen_edit"
            else:
                backend = "standard"
        if backend not in ("standard", "qwen_edit", "qwen_edit_plus", "qwen_image_2_1"):
            raise ImageInputError("图生图工作流类型无效，请检查模型组")
        if backend == "qwen_image_2_1":
            width, height = max(64, width // 32 * 32), max(64, height // 32 * 32)
        references = job.get("_reference_images") or []
        if references and backend not in ("qwen_edit_plus", "qwen_image_2_1"):
            raise ImageInputError("额外参考图需要 Qwen Edit Plus 或 Qwen Image 2.1 模型组")
        mask_data = await store.read(job["_mask_image"]) if job.get("_mask_image") else None
        prepared, mask = await asyncio.to_thread(store.prepare, data, width, height,
                                                job["resize_mode"], mask_data)
        if mask is not None:
            job["mask_id"] = (await store.save(mask_data))["id"]
        job.update(width=width, height=height, count=count, img2img_backend=backend)
        if job["denoise"] == 0:
            return {}, prepared
        if custom:
            uploaded = await client.upload_input_image(prepared, f"{job['id']}_source.png")
            return {"input_image": uploaded, "denoise": job["denoise"]}, prepared
        required = {"LoadImage", "VAEEncode", "RepeatLatentBatch"}
        if mask is not None:
            required.update({"VAEEncodeForInpaint", "ImageToMask", "ImageCompositeMasked", "RepeatImageBatch"})
        required.update({"qwen_edit": {"TextEncodeQwenImageEdit"},
                         "qwen_edit_plus": {"TextEncodeQwenImageEditPlus"},
                         "qwen_image_2_1": {"TextEncodeQwenImage21"}}.get(backend, set()))
        info = await client.object_info()
        missing = sorted(required.difference(info))
        if missing:
            raise ImageInputError("ComfyUI 缺少图生图节点：" + "、".join(missing))
        uploaded = await client.upload_input_image(prepared, f"{job['id']}_source.png")
        mask_name = await client.upload_input_image(mask, f"{job['id']}_mask.png") if mask else None
        reference_names = []
        for index, source in enumerate(references):
            raw = await store.read(source)
            reference = await asyncio.to_thread(store.decode, raw)
            rw, rh, _ = self._clamp_size(reference.width, reference.height, 1)
            normalized, _ = await asyncio.to_thread(store.prepare, raw, rw, rh, "contain")
            reference_names.append(await client.upload_input_image(normalized, f"{job['id']}_ref{index + 1}.png"))
        return {"input_image": uploaded, "denoise": job["denoise"], "mask_image": mask_name,
                "img2img_backend": backend, "reference_images": reference_names}, prepared

    def _reserve_seed(self, preset, job):
        mode = preset.get("seed_mode", "random")
        if mode == "random":
            return random.randrange(_SEED_SPACE)
        start = preset.get("seed", 0)
        if type(start) is not int or not 0 <= start < _SEED_SPACE:
            raise ComfyClientError(f"种子必须是 0 到 {_SEED_SPACE - 1} 之间的整数")
        if mode == "fixed":
            return start
        if mode not in ("increment", "decrement"):
            raise ComfyClientError("无效的种子生成后处理方式")

        # Reserve distinct offsets without serializing generation. Each sequence has
        # its own cursor so an older job cannot overwrite a newly edited sequence.
        identity = json.dumps([preset.get("seed_series") or preset["name"], preset["unet"], mode, start])
        path = self._data_dir / "seeds" / (uuid.uuid5(uuid.NAMESPACE_URL, identity).hex + ".txt")
        cursor = int(path.read_text(encoding="ascii")) if path.exists() else 0
        pending = _SEED_PENDING.setdefault(path, set())
        offset = max(cursor, max(pending, default=-1) + 1)
        pending.add(offset)
        job["_seed_slot"] = (path, offset)
        return (start + (offset if mode == "increment" else -offset)) % _SEED_SPACE

    @staticmethod
    def _finish_seed(job):
        slot = job.pop("_seed_slot", None)
        if slot is None:
            return
        path, offset = slot
        pending = _SEED_PENDING[path]
        pending.discard(offset)
        if not pending:
            del _SEED_PENDING[path]
        if job["status"] != "done":
            return
        try:
            # Out-of-order completions must not move the cursor backwards.
            if path.exists() and int(path.read_text(encoding="ascii")) > offset:
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_text(str(offset + 1), encoding="ascii")
            temp.replace(path)
        except (OSError, ValueError) as exc:
            logger.warning("[comfyui_studio] failed to persist seed position: %s", exc)

    async def _execute_job(self, job: dict):
        """Run one generation job end-to-end and deliver if requested."""
        client = ComfyClient(
            str(self.plugin_cfg.get("comfy_url") or ""),
            timeout=self._float("request_timeout", 120.0),
        )
        try:
            job["status"] = "preparing"
            preset = job.get("preset")
            if not preset:
                raise ComfyClientError("未指定模型组")
            job["group_name"] = preset["name"]
            unet = await client.resolve_unet(preset["unet"])
            job["unet"] = unet
            mode = job.get("mode", "txt2img")
            template = preset.get("templates", {}).get(mode)
            if template is not None and (not isinstance(template, dict) or not template.get("graph")
                                         or template.get("mode") != mode):
                raise TemplateError(f"{mode} 模板数据不完整，请重新导入")
            fixed = template["fixed"] if template else []
            fixed_names = {item["name"].replace("\\", "/") for item in fixed}
            needs_loras = job.get("tool_loras") and self._lora_library()
            available_loras = await client.list_loras() if needs_loras else []
            loras = self._resolve_loras(job.get("tool_loras"), available_loras, preset)
            if template:
                job["template"] = template.get("filename", mode)
                loras = [l for l in loras if l["name"].replace("\\", "/") not in fixed_names]
            if loras or fixed:
                job["loras"] = [f"{l['name']} × {l['weight']}（固定）" for l in fixed] + [
                    f"{l['name']} × {l['strength_model']:g}" for l in loras
                ]
            img2img_args, prepared = {}, None
            if job.get("mode") == "img2img":
                img2img_args, prepared = await self._prepare_img2img_job(job, client, unet)
            # A zero-strength edit returns the prepared image without any sampling.
            # Only this group's loaders are eligible; never borrow global components.
            clip, vae, clip_type = preset["clip"], preset["vae"], preset["clip_type"]
            return_original = prepared is not None and job["denoise"] == 0
            if not unet.startswith("ckpt:") and not return_original:
                clip, clip_type, vae = await client.resolve_components(unet, clip, clip_type, vae)
            if return_original:
                output_data = [prepared] * job["count"]
            else:
                job["seed"] = self._reserve_seed(preset, job)
                graph_args = dict(
                    unet=unet,
                    clip=clip, clip_type=clip_type, vae=vae,
                    weight_dtype=preset["weight_dtype"],
                    positive=self._positive_prompt(self._with_triggers(job["prompt"], loras), preset),
                    negative=self._negative_prompt(preset),
                    width=job["width"],
                    height=job["height"],
                    batch=job["count"],
                    seed=job["seed"],
                    steps=int(preset.get("steps") or 0) or self._int("steps", 30),
                    cfg_scale=self._preset_cfg(preset),
                    sampler=(str(preset.get("sampler") or "").strip()
                             or str(self.plugin_cfg.get("sampler") or "euler")),
                    scheduler=(str(preset.get("scheduler") or "").strip()
                               or str(self.plugin_cfg.get("scheduler") or "simple")),
                    loras=loras,
                    **img2img_args,
                )
                graph = build_template(template, **graph_args) if template else self._build_graph(**graph_args)
                result = await client.generate(
                    graph, self._int("job_timeout_seconds", 300), job.update
                )
                if not result.ok:
                    raise ComfyClientError(result.error)
                job["status"] = "downloading"
                output_data = [await client.download_image(ref) for ref in result.images]

            out_dir = self._image_dir()
            paths: list[Path] = []
            for data in output_data:
                path = out_dir / f"{_now_str()}_{uuid.uuid4().hex[:8]}.png"
                await asyncio.to_thread(path.write_bytes, data)
                paths.append(path)
            if not paths:
                raise ComfyClientError("ComfyUI 未返回任何输出图片")
            job["files"] = [str(p) for p in paths]
            job["status"] = "done"

        except asyncio.CancelledError:
            job["status"] = "failed"
            job["error"] = "任务已取消"
            raise
        except Exception as exc:  # noqa: BLE001 - report any failure to the user
            job["status"] = "failed"
            job["error"] = str(exc)
            logger.error("[comfyui_studio] job %s failed: %s", job["id"], exc)
        finally:
            self._finish_seed(job)
            job["done"].set()
            if job["deliver_directly"]:
                await self._deliver_job(job)

    def _start_job(self, source: str, session: str, prompt: str, width: int,
                   height: int, count: int, deliver_directly: bool,
                   tool_loras: Optional[list] = None,
                   preset: Optional[dict] = None, *, source_image=None,
                   denoise=None, resize_mode=None, mask_image=None,
                   reference_images=None) -> dict:
        if source_image is not None:
            self._require_img2img(preset)
        options = self._img2img_options(denoise, resize_mode) if source_image is not None else {}
        job = _new_job(source, session, prompt, width, height, count)
        job["deliver_directly"] = deliver_directly
        job["tool_loras"] = tool_loras
        job["preset"] = preset
        job["mode"] = "img2img" if source_image is not None else "txt2img"
        if source_image is not None:
            job.update(options)
            job["_source_image"] = source_image
            job["_mask_image"] = mask_image
            job["_reference_images"] = reference_images or []
        # Each job uses the settings that were active when it was submitted.
        worker = copy.copy(self)
        worker.plugin_cfg = copy.deepcopy(self.plugin_cfg)
        task = asyncio.create_task(worker._execute_job(job))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    # ------------------------------------------------------------------
    # The initial tool description only lists groups. Details are returned on selection.
    @on.llm_request()
    async def inject_group_hint(self, event, request, tag_set=None):
        tools = getattr(getattr(request, "tool_set", None), "tools", None) or []
        for tool in tools:
            if getattr(tool, "name", "") != "comfyui_draw":
                continue
            groups = []
            for i, p in enumerate(self._get_presets(), 1):
                mode = "文生图、图生图" if p["supports_img2img"] else "仅文生图"
                groups.append(f"#{i}. {p['name']}（{mode}）{p['description']}")
            tool.description = TOOL_DESCRIPTION + "\n" + ("\n".join(groups) or "暂无模型组，请勿调用。")

    def _select_for_draw(self, event, model):
        preset = self._select_model(model)
        selection = uuid.uuid4().hex[:12]
        # Kira reuses the batch event throughout one agent loop, not across messages.
        event._comfyui_studio_selection = (selection, preset)
        result = {"selection": selection, "model": preset["name"],
                  "下一步": "现在调用 comfyui_draw，传 action=generate、selection 和 prompt。质量词和激活词由插件拼接。",
                  "用途": preset["description"], "支持图生图": preset["supports_img2img"],
                  "像素上限": self._int("max_pixels", 1048576),
                  "最大张数": self._int("max_batch", 4), "单边上限": self._int("max_side", 1536)}
        if preset["prompt_guide"]:
            result["提示词写法"] = preset["prompt_guide"]
        if preset["supports_img2img"]:
            result["改图"] = "传 image_index 或 source_image；蒙版白改黑留，额外参考图最多两张。"
            images = self._chain_images(self._current_chain(event))
            if images:
                result["消息图片数"] = len(images)
        else:
            result["限制"] = "只可文生图，不能上传图片。改图请重新选择支持图生图的组。"
        for mode, label in (("txt2img", "文生图"), ("img2img", "图生图")):
            if mode == "img2img" and not preset["supports_img2img"]:
                continue
            tpl = preset.get("templates", {}).get(mode)
            if tpl and tpl.get("fixed"):
                result[label + "固定LoRA（无需重复选择）"] = [item["name"] for item in tpl["fixed"]]
            if tpl and mode == "img2img":
                result["改图"] = "自定义模板只接收一张原图，传 image_index 或 source_image，不要传蒙版或额外参考图。"
        result["可选LoRA"] = self._lora_catalog(preset)
        return json.dumps(result, ensure_ascii=False)

    @register.tool(name="comfyui_draw", description=TOOL_DESCRIPTION, params=DRAW_PARAMS)
    async def tool_draw(self, event, action: str, model: Optional[str] = None,
                        selection: Optional[str] = None, prompt: Optional[str] = None,
                        source_image: Optional[str] = None, image_index: Optional[int] = None,
                        denoise: Optional[float] = None, width: int = 0, height: int = 0,
                        count: int = 1, loras: Optional[list] = None, resize_mode: Optional[str] = None,
                        mask_image: Optional[str] = None, reference_images: Optional[list] = None,
                        mask_index: Optional[int] = None, reference_indices: Optional[list] = None):
        try:
            if action == "select":
                return self._select_for_draw(event, model)
            current = getattr(event, "_comfyui_studio_selection", None)
            if action != "generate" or not current or selection != current[0]:
                return "请先用 action=select 和 model 选择模型组，再使用返回的 selection 生成。"
            preset = current[1]
            if model is not None and self._select_model(model) != preset:
                return "模型组与 selection 不一致，请重新 select。"
            if not isinstance(prompt, str) or not prompt.strip():
                return "generate 需要填写 prompt。"
            editing = (image_index is not None or source_image is not None or mask_index is not None
                       or mask_image is not None or reference_images or reference_indices
                       or denoise is not None or resize_mode is not None)
            if not editing:
                width, height, count = self._clamp_size(width, height, count)
                job = self._start_job(source="llm", session=event.sid, prompt=prompt.strip(),
                                      width=width, height=height, count=count, deliver_directly=True,
                                      tool_loras=loras, preset=preset)
                event._comfyui_studio_selection = None
                return await self._wait_for_job(job)
            self._require_img2img(preset)
            if image_index is not None and source_image:
                raise ImageInputError("原图请只指定链接或图片序号中的一种")
            if image_index is None and not source_image:
                raise ImageInputError("改图请指定 image_index 或 source_image。")
            options = self._img2img_options(denoise, resize_mode)
            source = await self._select_source(event, source_image, image_index)
            mask, references = self._optional_image_sources(mask_image, reference_images)
            if mask_index is not None:
                if mask is not None:
                    raise ImageInputError("蒙版请只指定链接或图片序号中的一种")
                mask = await self._select_source(event, image_index=mask_index)
            if reference_indices is not None and not isinstance(reference_indices, list):
                raise ImageInputError("参考图序号必须是列表")
            if len(references) + len(reference_indices or []) > 2:
                raise ImageInputError("最多可添加两张额外参考图")
            for index in reference_indices or []:
                references.append(await self._select_source(event, image_index=index))
            width, height = self._requested_image_size(width, height)
            count = max(1, min(self._int("max_batch", 4), int(count or 1)))
            job = self._start_job("llm", event.sid, prompt.strip(), width, height, count,
                                  True, tool_loras=loras, preset=preset, source_image=source,
                                  mask_image=mask, reference_images=references, **options)
        except (ImageInputError, TypeError, ValueError) as exc:
            return f"绘图未开始：{exc}"
        event._comfyui_studio_selection = None
        return await self._wait_for_job(job)

    @staticmethod
    def _requested_image_size(width, height):
        try:
            width, height = int(width or 0), int(height or 0)
        except (TypeError, ValueError) as exc:
            raise ImageInputError("宽高必须是非负整数，0 表示跟随原图") from exc
        if width < 0 or height < 0:
            raise ImageInputError("宽高不能为负数，0 表示跟随原图")
        return width, height

    async def _wait_for_job(self, job):
        sync_wait = max(5.0, min(55.0, self._int("sync_wait_seconds", 45)))
        try:
            await asyncio.wait_for(job["done"].wait(), timeout=sync_wait)
        except asyncio.TimeoutError:
            if not job["done"].is_set():
                # Hand delivery over to the background task; tell the LLM to wait.
                job["deliver_directly"] = True
                return (
                    "任务已提交，完成后会自动发送图片文件。"
                    "不要发送进度通知、复述生成参数或重复调用本工具。"
                )
        except asyncio.CancelledError:
            job["deliver_directly"] = True
            if job["done"].is_set():
                await asyncio.shield(self._deliver_job(job))
            raise

        # Completion is signalled before background delivery finishes. Await the
        # same locked delivery before telling the LLM whether to send an image.
        if job.get("deliver_directly"):
            await self._deliver_job(job)
        return self._tool_result_for_done_job(job)

    def _tool_result_for_done_job(self, job: dict):
        """Build the tool return value for a finished job."""
        if job["status"] == "failed":
            return f"绘图失败：{job['error']}。请告知用户这次没有画出来。"

        if job.get("delivered"):
            return "图片文件已直接发到当前会话。不要重复发图、发链接、发送 Markdown、进度通知或复述参数。"
        return ("图片已生成，但图片文件发送未完成：" + str(job.get("delivery_error") or "发送失败")
                + "。请告知用户发送失败，不要声称已发送，也不要自动重新生成。")

    def _get_presets(self) -> list[dict]:
        """Normalized model presets from config (order = the #number)."""
        raw = self.plugin_cfg.get("model_presets")
        presets = raw if isinstance(raw, list) else []
        out = []
        for item in presets:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            unet = str(item.get("unet") or "").strip()
            if not name or not unet:
                continue
            out.append({
                "name": name,
                "description": str(item.get("description") or "").strip(),
                "group_id": item.get("group_id"),
                "templates": item.get("templates") or {},
                "prompt_guide": str(item.get("prompt_guide") or "").strip(),
                "supports_img2img": item.get("supports_img2img") is True,
                "seed_mode": item.get("seed_mode", "random"),
                "seed": item.get("seed", 0),
                "seed_series": str(item.get("seed_series") or name),
                "unet": unet,
                "clip": str(item.get("clip") or "").strip(),
                "clip_type": str(item.get("clip_type") or "").strip(),
                "vae": str(item.get("vae") or "").strip(),
                "weight_dtype": (str(item.get("weight_dtype") or "").strip()
                                 or "default"),
                "sampler": str(item.get("sampler") or "").strip(),
                "scheduler": str(item.get("scheduler") or "").strip(),
                "steps": self._preset_steps(item.get("steps")),
                "cfg": self._preset_cfg_raw(item.get("cfg")),
                "positive_quality": str(item.get("positive_quality", self.plugin_cfg.get("positive_quality")) or "").strip(),
                "negative_quality": str(item.get("negative_quality", self.plugin_cfg.get("negative_quality")) or "").strip(),
                "img2img_backend": str(item.get("img2img_backend") or "").strip(),
            })
        return out

    @staticmethod
    def _preset_cfg_raw(value) -> float:
        """Per-preset CFG as stored; 0 means inherit the global value."""
        try:
            cfg = float(value)
        except (TypeError, ValueError):
            return 0.0
        return cfg if cfg > 0 else 0.0

    def _preset_steps(self, value) -> int:
        """Per-preset steps; 0 means inherit the global default."""
        try:
            steps = int(value)
        except (TypeError, ValueError):
            return 0
        return steps if steps > 0 else 0

    # WebUI sidebar page + helper APIs
    # ------------------------------------------------------------------
    @register.page(
        "/index",
        menu=PageMenu(label={"zh": "ComfyUI 绘图", "en": "ComfyUI Draw"},
                      icon="Picture", order=60),
    )
    def studio_page(self) -> PluginPage:
        return PluginPage.from_folder("./web")

    #: Short timeout for interactive sidebar probes so the page never hangs.
    _PROBE_TIMEOUT = 15.0

    @register.api("GET", "/comfy-info")
    async def api_comfy_info(self):
        return await self._model_catalog(str(self.plugin_cfg.get("comfy_url") or ""))

    @register.api("POST", "/preview-models")
    async def api_preview_models(self, request: Request):
        """Read the draft address without saving or reloading the plugin."""
        payload = await request.json()
        url = str(payload.get("comfy_url") or "").strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            return {"ok": False, "error": "请输入完整的 ComfyUI 地址"}
        return await self._model_catalog(url)

    @register.api("POST", "/read-template")
    async def api_read_template(self, request: Request):
        payload = await request.json()
        url = str(payload.get("comfy_url") or "").strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            return {"ok": False, "error": "请先填写 ComfyUI 地址"}
        try:
            info = await ComfyClient(url, timeout=self._PROBE_TIMEOUT).object_info()
        except ComfyClientError as exc:
            return {"ok": False, "error": str(exc)}
        errors = []
        for doc in payload.get("documents") or []:
            try:
                template = compile_template(doc, payload.get("mode"), info)
                return {"ok": True, "template": template}
            except TemplateError as exc:
                errors.append(str(exc))
            except (KeyError, TypeError, ValueError, IndexError, AttributeError, RecursionError) as exc:
                errors.append(f"工作流节点或连线格式异常：{exc}，请尝试导出 API JSON")
        return {"ok": False, "error": "；".join(dict.fromkeys(errors)) or "没有找到工作流数据"}

    async def _model_catalog(self, url):
        client = ComfyClient(url, timeout=self._PROBE_TIMEOUT)
        try:
            info, queue = await asyncio.gather(client.object_info(), client.queue_status(), return_exceptions=True)
            if isinstance(info, BaseException):
                raise info
            if not isinstance(queue, dict):
                queue = {}
            options = lambda node, key: client._required_options(info, node, key)
            checkpoints = options("CheckpointLoaderSimple", "ckpt_name")
            unets = ["ckpt:" + name for name in checkpoints] + options("UNETLoader", "unet_name")
            clips = options("CLIPLoader", "clip_name")
            vaes = options("VAELoader", "vae_name")
            loras = options("LoraLoader", "lora_name")
            samplers = options("KSampler", "sampler_name")
            schedulers = options("KSampler", "scheduler")
            clip_types = options("CLIPLoader", "type")
            weight_dtypes = options("UNETLoader", "weight_dtype")
            return {
                "ok": True,
                "comfy_url": url,
                "unets": unets,
                "clips": clips,
                "vaes": vaes,
                "loras": loras,
                "samplers": samplers,
                "schedulers": schedulers,
                "clip_types": clip_types,
                "weight_dtypes": weight_dtypes,
                "queue_running": len(queue.get("queue_running", []) or []),
                "queue_pending": len(queue.get("queue_pending", []) or []),
                "img2img_ready": all(node in info for node in ("LoadImage", "VAEEncode", "RepeatLatentBatch")),
                "img2img_backends": [name for name, node in (
                    ("standard", "VAEEncode"), ("qwen_edit", "TextEncodeQwenImageEdit"),
                    ("qwen_edit_plus", "TextEncodeQwenImageEditPlus"),
                    ("qwen_image_2_1", "TextEncodeQwenImage21")) if node in info],
                "inpaint_ready": all(node in info for node in ("VAEEncodeForInpaint", "ImageToMask", "ImageCompositeMasked", "RepeatImageBatch")),
            }
        except Exception as exc:  # noqa: BLE001 - surface the error to the page
            return {"ok": False, "error": str(exc)}

    @register.api("POST", "/test-comfy")
    async def api_test_comfy(self):
        """Check connectivity independently of configured groups."""
        client = ComfyClient(
            str(self.plugin_cfg.get("comfy_url") or ""),
            timeout=self._PROBE_TIMEOUT,
        )
        try:
            stats = await client.system_stats()
            return {"ok": True, "system": stats.get("system", {})}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

    @register.api("GET", "/progress")
    async def api_progress(self):
        # A read-only stream: closing the page never affects generation.
        async def events():
            previous = None
            heartbeat = 0
            while True:
                snapshot = [{k: job.get(k) for k in ("id", "status", "step", "total", "delivery_error")}
                            for job in reversed(_JOBS)]
                now = time.monotonic()
                if snapshot != previous:
                    yield "data: " + json.dumps(snapshot) + "\n\n"
                    previous = snapshot
                    heartbeat = now
                elif now - heartbeat >= 15:
                    yield ": keepalive\n\n"
                    heartbeat = now
                await asyncio.sleep(0.25)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @register.api("GET", "/jobs")
    async def api_jobs(self):
        """Recent generation jobs for the sidebar page."""
        return {"ok": True, "jobs": [_job_public(j) for j in reversed(_JOBS)]}

    @register.api("GET", "/output-image/{job_id}/{index}")
    async def api_output_image(self, job_id: str, index: int):
        job = next((j for j in _JOBS if j["id"] == job_id), None)
        if job is None or not 0 <= index < len(job["files"]):
            raise HTTPException(404, "图片不存在或任务记录已清理")
        path = Path(job["files"][index])
        if not path.is_file():
            raise HTTPException(404, "图片文件不存在")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})
