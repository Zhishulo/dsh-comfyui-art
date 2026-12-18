# dsh-comfyui-art

把本地 **ComfyUI** 变成 Agent 的图像生成能力：一个零依赖启动器 + 一个已验证的 MCP 服务端，
DeepSeek Harness、Codex、Claude Desktop、Cursor 等任何 MCP 客户端都可以挂载同一份后端。

- 开箱自带 **Krea 2 Turbo** 工作流（`python/workflows/krea2_turbo.json`），出图约 2 分钟/张（4060 笔记本 GPU，1024×1024）。
- 服务端实现为 Python（FastMCP），随包分发，无需另行安装本项目的 Python 包；只需要 Python 3.10+ 与 `mcp`、`httpx`。
- 既可作为 **DeepSeek Harness 插件**安装（`dsh.bundle`），也可作为普通 **MCP 服务器**被任何客户端拉起。

[![M8ven Score](https://m8ven.ai/badge/mcp/zhishulo/dsh-comfyui-art)](https://m8ven.ai/mcp/zhishulo/dsh-comfyui-art?s=readme)

## 能力（MCP 工具）

| 工具 | 说明 |
| --- | --- |
| `generate_game_art` | 主工具。文生图 / 图生图都走它：`mode="auto"` 时传了 `init_image` 就是图生图，否则是文生图；返回 JSON（模式、路径、尺寸、种子、耗时、ComfyUI prompt_id）。`include_image=true` 时还会内联返回图片（data URI）。 |
| `generate_image` | `generate_game_art` 的完全别名（参数、行为一致），方便通用图像客户端直接调用。 |
| `list_modes` | 列出两种模式的当前工作流、图生图参数范围（strength 默认 0.55 / 0.05-1.0）、`init_image` 支持的四种来源。不确定怎么传时先调它。 |
| `comfy_health` | 体检：ComfyUI 连通性/版本、队列深度、**两种模式各自**的工作流有效性与模型文件是否齐备。 |
| `list_workflows` | 列出工作流目录里的 JSON，标注每个工作流绑定的模式（txt2img / img2img）与可编辑节点（prompt/seed/size/save/init_image/strength）。 |

另注册了 4 个 MCP 资源：`comfyui://config`、`comfyui://workflows`、`comfyui://modes`、`comfyui://last-image`（最近一次生成的 PNG 字节）。

## 两种模式：文生图 / 图生图

- **文生图**（txt2img）：给提示词，从空 latent 开始采样。工作流 `krea2_turbo.json`。
- **图生图**（img2img）：给一张参考图 + 提示词，按 `strength` 保多少原图来重绘。工作流 `krea2_turbo_img2img.json`
  （LoadImage → ImageScale → VAEEncode → KSamplerAdvanced，用 `start_at_step` 表达重绘强度，采样器与文生图完全一致）。

`init_image` 支持四种来源（服务端会自动识别格式与尺寸，并上传到 ComfyUI 的 `input/`）：

1. `data:image/png;base64,...`（Agent 刚生成的图、剪贴板图最方便）；
2. `http(s)://...` 图片 URL（20 MB / 20 秒上限）；
3. 绝对路径，如 `C:/art/ref.png`；
4. `ASSET_ROOT` 下的相对路径，如 `concepts/hero.png`。

img2img 的默认画布 = 参考图的像素尺寸（自动对齐到 8 的倍数）；也可以显式传 `width`/`height` 或 `aspect_ratio` 覆盖。
`strength` 越小越贴近原图，`0.55` 是“保留构图、换风格”的默认值。

示例：

```jsonc
// 文生图
{ "prompt": "冷蓝色雷达天线竖立在荒原上，电影级构图", "save_path": "scenes/radar.png", "aspect_ratio": "16:9" }

// 图生图（自动识别模式）
{ "prompt": "把这张概念图改成赛博朋克霓虹夜景", "save_path": "scenes/radar-neon.png",
  "init_image": "scenes/radar.png", "strength": 0.6 }
```

```json
{ "status": "ok", "ok": true, "mode": "img2img",
  "saved_to": "scenes/radar-neon.png", "absolute_path": "C:/…/scenes/radar-neon.png",
  "width": 1920, "height": 1080, "size_source": "init_image",
  "strength": 0.6, "noise_seed": 123456, "steps": 10, "elapsed": 104.2,
  "prompt_id": "4f0c…", "workflow": "krea2_turbo_img2img.json" }
```

`generate_game_art` 返回示例：

```json
{ "status": "ok", "ok": true, "path": "/…/assets/generated/hero.png",
  "width": 1024, "height": 1024, "seed": 123456, "elapsed_s": 104.2,
  "prompt_id": "4f0c…", "workflow": "krea2_turbo.json" }
```

## 环境要求

1. **Python 3.10+**，并安装依赖：`pip install -U mcp httpx`（Windows 建议用 `pythonw.exe` 免黑框）。
2. **ComfyUI 正在运行**（默认 `http://127.0.0.1:8188`）。
3. 工作流所需的模型文件已就位。默认的 Krea 2 Turbo 工作流需要：
   - `diffusion_models/krea2_turbo_nvfp4.safetensors`
   - `text_encoders/qwen3vl_4b_fp8_scaled.safetensors`
   - `vae/qwen_image_vae.safetensors`
   - LoRA：`50sAtomPunkKrea2Raw`、`sci-fi-environments-krea-2-base`、`ErenARIK_v1`、`anime-sketch-style-krea-krea-2-base-epoch-05`
   - 用 `comfy_health` 可以一键核对缺哪些。

先自检（不进 Agent，直接看输出）：

```bash
node bin/comfyui-art-mcp.mjs --diagnose
```

它会告诉你找到了哪个 Python、依赖是否齐、工作流/落盘目录解析成了什么。

## 安装到 DeepSeek Harness

发布到 npm 之后（本仓库 `npm publish` 即可），任选一种：

```bash
# 1) CLI（推荐：装进 desktop 或 web 配置档）
dsh plugin --profile desktop add dsh-comfyui-art
#
# 2) 本地调试：直接指向本目录，不用发版
dsh plugin --profile desktop add link:C:\\path\\to\\dsh-comfyui-art
```

3) 桌面端图形界面：**设置 → 插件 → 添加插件**，选择本目录（或市场条目）。

装完**重启 DeepSeek Harness**，工具会以 `mcp__comfyui-art__generate_game_art` 等名字出现。

> 想改默认 ComfyUI 地址 / 落盘目录 / 工作流，在 Harness 的 `~/.dsh/cordis.patch.yml` 里
> 找到 `serverName: comfyui-art` 那条，编辑它的 `env:` 即可（见下面的变量表）。

## 安装到 Codex / 其他 MCP 客户端

Codex（`~/.codex/config.toml`）：

```toml
[mcp_servers."comfyui-art"]
command = 'C:\\Program Files\\nodejs\\node.exe'
args = ['C:\\path\\to\\dsh-comfyui-art\\bin\\comfyui-art-mcp.mjs']
enabled = true
startup_timeout_sec = 120
tool_timeout_sec = 900          # 单张出图约 2 分钟，不要用默认 60 秒

[mcp_servers."comfyui-art".env]
COMFY_URL = "http://127.0.0.1:8188"
ASSET_ROOT = 'C:\\path\\to\\assets\\generated'
```

Claude Desktop / Cursor 等同理，`command` 用 `node`，`args` 指向 `bin/comfyui-art-mcp.mjs`；
已全局安装的话也可以 `npx -y dsh-comfyui-art`（`bin` 名 `comfyui-art-mcp`）。

## 配置

优先级：**环境变量 > `COMFY_CONFIG` 指向的 JSON > 内置默认**。

默认落盘目录在用户目录下（`~/.dsh/comfyui-art/generated`），不放在包内，避免 `npm update` 时被清掉。

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `COMFY_URL` | `http://127.0.0.1:8188` | ComfyUI 服务地址。 |
| `WORKFLOW_PATH` | 包内 `python/workflows/krea2_turbo.json` | **文生图**工作流 JSON（ComfyUI “API 格式”导出）。旧名 `COMFY_WORKFLOW`、新别名 `WORKFLOW_TXT2IMG` 都可用。 |
| `WORKFLOW_IMG2IMG` | 包内 `python/workflows/krea2_turbo_img2img.json` | **图生图**工作流 JSON；没配也能用，默认走内置的那份。 |
| `WORKFLOW_DIR` | 包内 `python/workflows` | `list_workflows` 扫描的目录。 |
| `ASSET_ROOT` | 用户目录 `~/.dsh/comfyui-art/generated` | 出图落盘根目录（首次使用时自动创建）；`save_path` 相对它解析，且不允许逃出该目录。 |
| `COMFY_TIMEOUT_SECONDS` | `600` | 单次出图的总等待上限。 |
| `COMFY_POLL_INTERVAL` | `2.0` | 轮询 `/history` 的间隔（秒）。 |
| `COMFY_OUTPUT_PREFIX` | `comfy-mcp` | ComfyUI 侧 `SaveImage` 的 `filename_prefix`。 |
| `COMFY_CONFIG` | 无 | 指向一个 JSON 配置文件，键名同上（小写）；环境变量优先级更高。 |
| `COMFY_PYTHON` | 自动探测 | 指定 Python 解释器，例如 `C:\\Python312\\python.exe`。 |

## 换工作流

1. 在 ComfyUI 里搭好流程，用 **Save (API Format)** 导出 JSON；
2. 放进 `python/workflows/`，或把 `WORKFLOW_PATH` 指向它；
3. 确认服务端能找到关键节点：提示词拼接、latent 来源（文生图的空 latent / 图生图的 LoadImage+ImageScale+VAEEncode）、
   采样器（seed/steps）、SaveImage。`list_workflows` 会打印它识别到的节点映射与 `supports`（能否文生图/图生图）；
   识别不到会给出 `warnings`。
4. 想让新文件接管某个模式：文生图设 `WORKFLOW_PATH`，图生图设 `WORKFLOW_IMG2IMG`（或在 `COMFY_CONFIG` 里写
   `workflow_path` / `workflow_img2img`）。

## 故障排查

| 现象 | 处理 |
| --- | --- |
| 工具调用一直超时 | 先 `comfy_health` 看 ComfyUI 是否在跑、队列是否被占；把客户端 tool timeout 调到 ≥ 900s。 |
| 首次拉起很慢 | npm/包体首次解压 + Python 冷启动约 1-3s；出图本身约 2 分钟。 |
| `models.missing` 非空 | `comfy_health` 会列出缺的文件，放回对应的 models 子目录即可。 |
| 中文提示词乱码 | 启动器已强制 `PYTHONUTF8=1`；若自行调用 `python -m comfy_mcp`，请同样设置。 |
| Linux/macOS | 自动探测 `python3`；用 `COMFY_PYTHON` 可强制指定。 |

## 目录结构

```text
bin/comfyui-art-mcp.mjs     # 零依赖启动器（找 Python、定环境、转发 stdio）
lib/index.js                # DSH 宿主插件（只为让插件可被列出/开关）
python/comfy_mcp/           # MCP 服务端实现（FastMCP + ComfyUI HTTP 客户端）
python/workflows/           # 内置工作流
python/tests/               # mock ComfyUI 的单元测试（29 用例）
cordis.patch.yml            # DSH loader 补丁：注册插件 + MCP client 行
```

## 开发

```bash
npm test          # 跑 python/tests（需要 python 与 mcp、httpx）
npm run diagnose  # 同 --diagnose
```

## 许可

MIT。
