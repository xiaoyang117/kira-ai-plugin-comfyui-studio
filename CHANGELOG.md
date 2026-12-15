# Changelog

## 0.0.15 — 模型组自定义模板

- 文生图、图生图独立选择通用模板或自定义工作流，支持拖入文件、查看节点连线及固定 LoRA。
- 导入失败显示节点和原因，保留原模板；README 新增操作示例和排错说明。

## 0.0.14 — 绘图张数

- 在工具描述和 count 参数中明确默认只出一张，用户明确要求多张时才增加张数。

## 0.0.13 — 分步绘图

- 文生图与图生图合并为 `comfyui_draw`，先选组再提交，只返回本组适配的 LoRA 资料。
- 模型组支持手填提示词写法或填入模板，留空不附加写法。

## 0.0.12 — LoRA 适配模型组

- 支持为每条 LoRA 多选适配的模型组，AI 选用和生成时均检查适配范围。

## 0.0.11 — LoRA 管理

- 移除 LoRA 资料库搜索框，直接显示全部条目。

## 0.0.10 — 配置页布局

- 生成范围改为整行卡片，生成限制和超时设置分行排列。
- 在 LoRA 名称右侧直接启用或停用，无需展开详情。

## 0.0.9 — 简化连接与限制

- 移除绘图总开关和用户黑白名单。文生图和图生图均忽略旧版权限设置。

## 0.0.8 — 种子生成后处理

- 模型组支持随机、固定、递增、递减。任务记录显示采样种子，序列按组保存。

## 0.0.7 — 原图限制

- 原图大小和像素上限移到「连接与限制」，移除单独的图生图设置页。
- 仅按模型组控制图生图；不再缓存最近图片或检索最近消息。

## 0.0.6 — 分组图生图开关

- 每组独立声明是否支持图生图。AI 可查看各组能力；不支持时不读取或上传原图。

## 0.0.5 — 模型组导入

- 合并模型配置入口。模型组初始为空，AI 必须明确选择一组。
- 支持拖入普通 JSON、API JSON 或含工作流的 PNG、WebP、JPEG，预览后新增模型组。
- 移除分体组件推断。文本编码器、类型和 VAE 必须明确指定。

## 0.0.4 — 模型组与单一权重

- 填写服务地址后自动发现文件，不必先保存。
- 以模型组为单位选择底模和组件，拒绝模糊匹配和一次指定多组。
- 每个 LoRA 只需一套权重范围，插件对 AI 选择的权重限幅，保留仅模型模式。

## 0.0.3 — 自动拼装与 LoRA 资料库

- 移除 JSON 模板依赖，按输入自动拼装节点，新增完整模型与分体组件匹配。
- 可从普通工作流或 API JSON 提取标准加载器配置，不执行导入工作流。
- 为 LoRA 增加描述、独立权重、启用状态与多段激活词。AI 决定选用哪些文件和段号，插件拼词并串联节点。

## 0.0.2 — AI 自动绘图

- 仅保留 AI 文生图和图生图工具，自动发送本地图片。移除指令、向导、个人预设和消息按钮。
- 新增可选绘图名单，默认不限制。
- 任务记录显示实时采样步数，连接异常时自动查询结果，关闭页面不影响任务。
- 不使用 LoRA 时，生成阶段跳过对应的模型列表请求。

## 0.0.1 — First public release

- First public GitHub and plugin-store release for KiraAI >=3.0.0.
- Text-to-image, image-to-image, masked editing, Qwen editing, LoRA and upscaling.
- Sequential chat configuration, paginated LoRA selection and persistent per-user profiles, with administrator editing.
- All command features default to disabled; AI generation stays available.
- AI jobs send local image files without progress notices, Markdown, buttons.
- Verified with 52 regression tests, configuration-page interaction checks and user testing on KiraAI 3.0.

## Internal development history

The versions below were internal development labels before public version 0.0.1, not published release numbers.

## 1.6.2 — 2026-11-09

- Send AI-generated images directly as local image files for both text-to-image and image-to-image calls, without progress notices, Markdown or action buttons.
- Keep command generation notices and configured delivery unchanged.
- Track successfully delivered files so a partial media-send retry does not resend the successful part; report delivery failures truthfully to the AI.

## 1.6.1 — 2026-11-09

- Add a default-off master switch for every command feature, including the settings wizard, custom prefixes and old callback buttons.
- Consume disabled plugin commands before LLM processing; preserve natural-language AI image generation and configuration APIs.
- Hide command action buttons while disabled, and prevent AI from opening an unusable settings wizard.
- Require explicit opt-in after upgrades instead of inheriting the legacy default-on command flag.

## 1.6.0 — 2026-11-08

- Add a per-user chat setup wizard: model, resolution, batch, paginated LoRA selection, per-LoRA strength and confirmation; each transition sends a separate keyboard message within the 5×5 limit.
- Bind wizard buttons to the sender/session and invalidate consumed, cancelled, restarted and expired steps.
- Persist profiles atomically by adapter and user; bare `/comfy prompt` reuses saved preferences, with explicit command arguments supported.
- Add a native `comfyui_user_settings` tool and a configurable setup command.
- Add authenticated profile listing/editing APIs and a searchable, paginated sidebar administration tab with independent saves and optimistic revisions.
- Emit one consistent generation notice with the actual model, dimensions, batch and resolved LoRAs for command and AI generation paths.

## 1.5.1 — 2026-11-08

- Reorganize the configuration-only page into connection, defaults, image-editing settings, presets, LoRA, delivery and task history; fix unclosed nested panels.
- Keep retry, upscale and callback-button behavior from 1.5.0; move message buttons to delivery settings and synchronize Chinese/English configuration labels.
- Await locked direct delivery before returning an LLM result, preventing duplicate images during concurrent completion.
- Preserve masks and extra reference images when retrying an image-editing task.
- Explain disabled image editing or generation-size limits before attempting upscale.
- Refresh documentation to match chat-only generation and configuration-only WebUI.

## 1.5.0 — 2026-11-08

- Fix a crash that killed every chat command: the im_message hook used `event.sid`, which only exists on batch events; non-@ group messages raised AttributeError before command matching (commands stopped activating).
- Add a text-only button bar under every delivered image (再来一张 / 倍数放大), toggleable via `buttons_enabled`.
- Buttons use the bridge keyboard payload with graceful degradation: delivery falls back to plain markdown when the bridge is absent.
- Add `/comfy again` to rerun the latest job in the session with a fresh seed.
- Add `/upscale` hires-fix: pixel upscale by `upscale_scale` (default 1.5x) through the img2img pipeline at `upscale_denoise` (default 0.8), reusing the original prompt/preset/LoRA.
- Fix button clicks not firing: the bridge embeds the clicker's nickname in the synthetic event text ("[按钮] <昵称> 点击了：<data>"), which the prefix match missed — clicks leaked to the LLM, which regenerated with different params. Now a regex extracts the data from both formats, matches the command, and stops the event so the LLM stays out.
- Wire the `comfyui_img2img` LLM tool to buttons-enabled delivery too (it previously returned a plain markdown block for the LLM to re-send, without buttons), and guard `_deliver_job` with a lock against double delivery when the tool wait races job completion.
- Action buttons are now CALLBACK buttons: clicks fire immediately in groups (command buttons only filled the input box there). The bridge's synthetic click event ("[按钮] 用户点击了：…") is recognised and executed directly, without @ or manual send.


## 1.4.1 — 2026-11-08

- The web page is configuration-only again: removed the image-editing workspace UI and its page-driven generation/upload APIs (`/generate`, `/inputs`, `/input-image`), keeping `/output-image` for job-history thumbnails.
- Image-to-image remains available through `/img2img`, `/comfy` with attached images, and the `comfyui_img2img` LLM tool; the removed workspace settings live in the "连接与限制" tab.
- Dropped the two regression tests that targeted the removed page APIs; command/tool paths keep their coverage.


## 1.4.0 — 2026-11-08

- Add the native `comfyui_img2img` LLM tool, current/quoted/recent image selection, explicit source URLs and upload identifiers.
- Add image-to-image, mask-based inpainting, repeatable seeds, aspect-aware sizing, batches, preset overrides and LoRA support.
- Support generic VAE workflows, Qwen Edit, Qwen Edit Plus and Qwen Image 2.1 native image conditioning, including up to two extra reference images for multi-image backends.
- Add bounded ComfyUI image uploads, EXIF orientation normalization, image validation, and per-sender/session image history isolation.
- Add a full image-editing workspace with drag-and-drop, source/mask/reference uploads, progress, authenticated output previews and iterative editing.
- Add authenticated input, output and generation APIs; exclude source URLs and credentials from job history.
- Add `/img2img`, `/comfy --img2img`, automatic attached-image handling and an explicit `--txt2img` override.
- Preserve all existing text-to-image and message-delivery flows; zero denoise performs resizing without sampling.
- Add Chinese and English configuration labels and hints for image-editing settings.

## 1.3.0 — 2026-11-08

### Fixes

- Build workflow inputs as typed JSON values, preserving quotes, newlines, backslashes and literal placeholder text in prompts.
- Report missing configured diffusion models instead of silently selecting another model.
- Keep active jobs and their original settings during configuration saves; disabling or explicitly reloading the plugin still cancels active jobs.
- Hand off image delivery when an LLM tool call is cancelled by the framework.
- Keep aspect ratio when limiting the maximum side and enforce small pixel budgets.
- Exclude unavailable LoRAs even when the server's list is empty.
- Avoid stale or growing tool descriptions and accidental command prefix matches.
- Record failed delivery accurately in job history.

### Workspace

- New responsive green-and-neutral workspace with connection status and dark theme support.
- Track unsaved changes, support Ctrl/Cmd+S, and prevent saving after configuration loading fails.
- Preserve model selections when refreshing lists, retain explicit inheritance options in presets, and validate incomplete presets before saving.
- Record edits to preset sampling parameters and preserve zero LoRA strength.
- Show image thumbnails, readable job states, delivery errors and automatic job refresh while the history tab is visible.
- Read model metadata once instead of repeating node-schema requests.

### Validation

Run `python -m unittest discover -s tests -v` from the plugin directory. These tests run offline and do not submit generation jobs or send chat messages.

## Public package metadata

- Set the repository URL and the tested minimum KiraAI version to 3.0.0.
- Refresh installation and AI delivery documentation.
