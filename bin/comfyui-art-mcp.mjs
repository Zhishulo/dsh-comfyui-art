#!/usr/bin/env node
/**
 * dsh-comfyui-art — stdio launcher.
 *
 * MCP clients (DeepSeek Harness, Codex, Claude Desktop, Cursor, ...) spawn this
 * file. It locates a Python interpreter, points PYTHONPATH at the bundled
 * server package, and hands stdin/stdout straight to `python -m comfy_mcp`.
 *
 * stdout is reserved for JSON-RPC: every diagnostic goes to stderr.
 */

import { spawn, spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { delimiter, dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const PKG_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const PY_ROOT = join(PKG_ROOT, 'python')
const DEFAULT_WORKFLOW = join(PY_ROOT, 'workflows', 'krea2_turbo.json')

function log(message) {
  process.stderr.write('[comfyui-art-mcp] ' + message + '\n')
}

/** Split a user supplied interpreter string, honouring simple quoting. */
function splitCommand(input) {
  const text = String(input).trim()
  if (!text) return null
  if (text.startsWith('"')) {
    const end = text.indexOf('"', 1)
    if (end === -1) return [text.slice(1)]
    const exe = text.slice(1, end)
    const rest = text.slice(end + 1).trim()
    return rest ? [exe, ...rest.split(/\s+/)] : [exe]
  }
  const parts = text.split(/\s+/)
  return parts.length ? parts : null
}

/** Interpreter candidates, most explicit first. */
function candidates() {
  const out = []
  const fromEnv = splitCommand(process.env.COMFY_PYTHON || '')
  if (fromEnv) out.push(fromEnv)
  if (process.platform === 'win32') {
    out.push(['python'], ['py', '-3'], ['python3'])
  } else {
    out.push(['python3'], ['python'])
  }
  return out
}

function buildEnv() {
  const env = { ...process.env }
  const parts = [PY_ROOT]
  if (env.PYTHONPATH) parts.push(env.PYTHONPATH)
  env.PYTHONPATH = parts.join(delimiter)

  // Chinese prompts must survive the Windows console code page.
  env.PYTHONUTF8 = env.PYTHONUTF8 || '1'
  env.PYTHONIOENCODING = env.PYTHONIOENCODING || 'utf-8'
  env.PYTHONUNBUFFERED = env.PYTHONUNBUFFERED || '1'

  // Default the workflow to the bundled copy unless the user (or a config
  // file) already decided. Env beats the config file, so never mask one.
  if (!env.WORKFLOW_PATH && !env.COMFY_WORKFLOW && !env.COMFY_CONFIG && existsSync(DEFAULT_WORKFLOW)) {
    env.WORKFLOW_PATH = DEFAULT_WORKFLOW
    env.COMFY_WORKFLOW = DEFAULT_WORKFLOW
  }

  // ASSET_ROOT is deliberately left alone: the Python server defaults it to a
  // user-scoped directory, so one place owns the default.
  return env
}

function probe(command) {
  const [exe, ...pre] = command
  try {
    const version = spawnSync(exe, [...pre, '--version'], { encoding: 'utf8', timeout: 15000, windowsHide: true })
    if (version.error || version.status !== 0) return null
    const text = (version.stdout || version.stderr || '').trim().split(/\r?\n/)[0]
    if (!/python/i.test(text)) return null
    return text
  } catch {
    return null
  }
}

function probeDependencies(command, env) {
  const [exe, ...pre] = command
  const probeCode = 'import mcp, httpx'
  try {
    const run = spawnSync(exe, [...pre, '-c', probeCode], { encoding: 'utf8', timeout: 60000, env, windowsHide: true })
    if (run.status === 0) return { ok: true }
    const detail = (run.stderr || run.stdout || '').trim().split(/\r?\n/).filter(Boolean).slice(-3).join(' | ')
    return { ok: false, detail }
  } catch (error) {
    return { ok: false, detail: String(error && error.message ? error.message : error) }
  }
}

function resolvePython(env) {
  const attempts = []
  for (const candidate of candidates()) {
    const version = probe(candidate)
    if (!version) {
      attempts.push({ command: candidate.join(' '), status: 'not found' })
      continue
    }
    const deps = probeDependencies(candidate, env)
    if (!deps.ok) {
      attempts.push({ command: candidate.join(' '), status: 'missing python packages', detail: deps.detail })
      continue
    }
    return { command: candidate, version, attempts }
  }
  return { command: null, version: null, attempts }
}

/** Ask the Python server what configuration it actually resolves. */
function readPythonConfig(command, env) {
  const [exe, ...pre] = command
  const code = 'import json; from comfy_mcp.config import load_config; print(json.dumps(load_config().to_public_dict(), ensure_ascii=True))'
  try {
    const run = spawnSync(exe, [...pre, '-c', code], { encoding: 'utf8', timeout: 60000, env, windowsHide: true })
    if (run.error) return { error: String(run.error.message || run.error) }
    if (run.status !== 0) {
      return { error: (run.stderr || run.stdout || '').trim().split(/\r?\n/).slice(-3).join(' | ') }
    }
    const line = (run.stdout || '').trim().split(/\r?\n/).filter(Boolean).pop() || ''
    return JSON.parse(line)
  } catch (error) {
    return { error: String(error && error.message ? error.message : error) }
  }
}

function diagnose() {
  const env = buildEnv()
  const resolved = resolvePython(env)
  const finalConfig = resolved.command ? readPythonConfig(resolved.command, env) : { error: 'no usable Python interpreter' }
  const report = {
    package: 'dsh-comfyui-art',
    packageRoot: PKG_ROOT,
    pythonRoot: PY_ROOT,
    defaultWorkflow: DEFAULT_WORKFLOW,
    defaultWorkflowExists: existsSync(DEFAULT_WORKFLOW),
    interpreters: resolved.attempts,
    python: resolved.command ? resolved.command.join(' ') : null,
    pythonVersion: resolved.version,
    rawEnv: {
      COMFY_URL: env.COMFY_URL || null,
      WORKFLOW_PATH: env.WORKFLOW_PATH || null,
      COMFY_WORKFLOW: env.COMFY_WORKFLOW || null,
      WORKFLOW_TXT2IMG: env.WORKFLOW_TXT2IMG || null,
      WORKFLOW_IMG2IMG: env.WORKFLOW_IMG2IMG || null,
      COMFY_CONFIG: env.COMFY_CONFIG || null,
      ASSET_ROOT: env.ASSET_ROOT || null
    },
    workflowPath: finalConfig.workflow_path || null,
    workflowImg2img: (finalConfig.modes && finalConfig.modes.img2img) || null,
    assetRoot: finalConfig.asset_root || null,
    finalConfig
  }
  process.stdout.write(JSON.stringify(report, null, 2) + '\n')
  process.exitCode = resolved.command ? 0 : 1
}

function main() {
  if (process.argv.includes('--diagnose')) return diagnose()
  if (process.argv.includes('--version')) {
    process.stdout.write('dsh-comfyui-art 0.2.0\n')
    return
  }

  const env = buildEnv()
  const resolved = resolvePython(env)
  if (process.env.COMFY_PYTHON && resolved.command && resolved.attempts.length > 0) {
    for (const attempt of resolved.attempts) {
      log('ignoring COMFY_PYTHON candidate ' + attempt.command + ': ' + attempt.status + (attempt.detail ? ' (' + attempt.detail + ')' : ''))
    }
  }
  if (!resolved.command) {
    log('no usable Python interpreter found.')
    for (const attempt of resolved.attempts) log('  ' + attempt.command + ': ' + attempt.status + (attempt.detail ? ' (' + attempt.detail + ')' : ''))
    log('install Python 3.10+ and run: pip install -U mcp httpx')
    log('or point COMFY_PYTHON at an interpreter, e.g. COMFY_PYTHON=C:\\Python312\\python.exe')
    process.exitCode = 1
    return
  }

  const [exe, ...pre] = resolved.command
  const child = spawn(exe, [...pre, '-m', 'comfy_mcp'], { stdio: 'inherit', env, windowsHide: true })

  const forward = (signal) => {
    if (!child.killed) {
      try { child.kill(signal) } catch { /* the child already exited */ }
    }
  }
  process.on('SIGINT', () => forward('SIGINT'))
  process.on('SIGTERM', () => forward('SIGTERM'))

  child.on('error', (error) => {
    log('failed to start ' + exe + ': ' + (error && error.message ? error.message : error))
    process.exitCode = 1
  })
  child.on('exit', (code, signal) => {
    if (signal) {
      const number = { SIGINT: 130, SIGTERM: 143 }[signal] || 1
      process.exitCode = number
      return
    }
    process.exitCode = code === null ? 1 : code
  })
}

main()