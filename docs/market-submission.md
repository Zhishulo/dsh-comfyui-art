# DSH 市场收录 — 提交素材

DeepSeek Harness 的插件市场（Settings → Plugins）读的是策展仓库
[`awesome-dsh-plugin/awesome-dsh-plugin`](https://github.com/awesome-dsh-plugin/awesome-dsh-plugin)。
收录 = 往 `data/plugins/` 里加**一个** YAML 文件，然后开 PR。

## 1. 条目文件

路径必须是恰好一层：`data/plugins/Zhishulo__dsh-comfyui-art.yml`

```yaml
url: https://github.com/Zhishulo/dsh-comfyui-art
name: Zhishulo/dsh-comfyui-art
category: tools
description:
  en: "Mounts a local ComfyUI instance as an MCP image-generation server for DeepSeek Harness, Codex and any MCP client, with switchable Krea 2 Turbo text-to-image and image-to-image workflows and a zero-dependency stdio launcher."
  zh: "把本地 ComfyUI 挂成 MCP 生图服务，DeepSeek Harness、Codex 及任意 MCP 客户端共用同一后端；内置 Krea 2 Turbo 文生图 / 图生图可切换工作流与零依赖启动器。"
```

要点：

- `description.en` 是上游必填；值里出现 `: ` 必须加引号（上面都加了）。
- `category` 目前用 `tools`。
- 目录条目只记录仓库 + npm 包名，**实际安装永远走 `npm latest`**，所以以后发新版本不需要重新提交条目。

## 2. 提交前的硬性条件

| 条件 | 说明 |
| --- | --- |
| 仓库存在且年龄 ≥ 1 天 | 先建 `github.com/Zhishulo/dsh-comfyui-art` 并推一版。 |
| 仓库有 `dsh-plugin` topic | 仓库设置 → Topics 添加。 |
| 包里有真实 `dsh.bundle` | 本包 `package.json` 已有 `dsh.bundle.patch`，满足。 |
| npm 上已发布 | `npm publish` 成功，`npm view dsh-comfyui-art version` 能查到。 |
| 未重复收录 | 先查 `data/plugins/Zhishulo__dsh-comfyui-art.yml` 是否已存在。 |

## 3. 开 PR（fork 必须先从 upstream 同步）

```bash
# 认领 fork 后，先把 fork 的 main 强制对齐 upstream，避免“误删别人条目”的 stale-fork 检查失败
git clone https://github.com/Zhishulo/awesome-dsh-plugin
cd awesome-dsh-plugin
git remote add upstream https://github.com/awesome-dsh-plugin/awesome-dsh-plugin
git fetch upstream && git reset --hard upstream/main

# 加条目（只加这一个文件）
mkdir -p data/plugins
# 写入 data/plugins/Zhishulo__dsh-comfyui-art.yml（内容见上）
git checkout -b add-dsh-comfyui-art
git add data/plugins/Zhishulo__dsh-comfyui-art.yml
git commit -m "Add Zhishulo/dsh-comfyui-art"
git push -u origin add-dsh-comfyui-art
gh pr create --repo awesome-dsh-plugin/awesome-dsh-plugin --title "Add Zhishulo/dsh-comfyui-art" --body "Adds dsh-comfyui-art: a local ComfyUI image-generation MCP backend shared by DeepSeek Harness and Codex."
```

> 注意：`pr-check.yml` 有 stale-fork 守卫 —— 如果 fork 落后 upstream 太多，PR 会因为“删除了别人的条目”而挂。
> 所以上面先 `git reset --hard upstream/main` 再提交。

## 4. 参考先例

同作者的 `dsh-rea-powerpack` 已经用同一套流程合并（PR #10097，条目 `data/plugins/Zhishulo__dsh-rea-powerpack.yml`），
完整记录见 <https://github.com/Zhishulo/dsh-rea-powerpack/blob/main/docs/market-submission.md>。

## 5. 未上架也能装

```bash
dsh plugin --profile desktop add link:C:\\path\\to\\dsh-comfyui-art   # 本地目录
dsh plugin --profile desktop add dsh-comfyui-art                      # npm 版本
```

桌面端也可以在 **设置 → 插件 → 添加插件** 里选目录安装。
