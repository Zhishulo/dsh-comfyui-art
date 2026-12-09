// npm runs this before packing/publishing: drop Python bytecode caches so they
// never land in the tarball.
import { readdirSync, rmSync, statSync } from 'node:fs'
import { join } from 'node:path'

let removed = 0
function walk(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) {
      if (entry.name === '__pycache__') {
        rmSync(full, { recursive: true, force: true })
        removed += 1
        continue
      }
      walk(full)
    } else if (entry.isFile() && entry.name.endsWith('.pyc')) {
      rmSync(full, { force: true })
      removed += 1
    }
  }
}
walk(process.cwd())
console.log('[prepack] removed ' + removed + ' bytecode artefact(s)')
