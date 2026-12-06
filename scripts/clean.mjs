import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'

const target = resolve('docs/.vitepress/dist')
if (!existsSync(target)) process.exit(0)

if (process.platform === 'win32') {
  execFileSync(
    'powershell',
    ['-NoProfile', '-Command', `Remove-Item -LiteralPath '${target}' -Recurse -Force`],
    { stdio: 'inherit' }
  )
} else {
  execFileSync('rm', ['-rf', target], { stdio: 'inherit' })
}
