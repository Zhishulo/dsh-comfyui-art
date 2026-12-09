/**
 * dsh-comfyui-art — host-side cordis plugin.
 *
 * The plugin owns no tools of its own: it exists so DeepSeek Harness can list,
 * enable and disable the bundle, and so cordis.patch.yml can add the companion
 * MCP client row (`comfyui-art-mcp`) that mounts the actual image-generation
 * tools as `mcp__comfyui-art__*`.
 */

export const name = 'dsh-comfyui-art'

export const inject = []

export function apply(ctx) {
  const logger = ctx && typeof ctx.logger === 'function' ? ctx.logger : null
  if (logger) logger('dsh-comfyui-art loaded; image tools come from the comfyui-art MCP server')
}

export default { name, inject, apply }
