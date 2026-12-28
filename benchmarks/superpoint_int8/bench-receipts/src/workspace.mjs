import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { resolve, dirname, join } from 'node:path'
import { readFileSync, writeFileSync, mkdtempSync, mkdirSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'

export const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
export const read = (path) => readFileSync(path, 'utf8')
export const json = (path) => JSON.parse(read(path))
export const write = (path, value) => writeFileSync(path, JSON.stringify(value, null, 2) + '\n')
export const bin = (name) =>
  join(
    root,
    'node_modules',
    '@knolo',
    name,
    'bin',
    name === 'cli' ? 'knolo.mjs' : 'knolo-' + name + '.mjs',
  )

export function sandbox() {
  const home = mkdtempSync(join(tmpdir(), 'bench-receipts-'))
  const env = { HOME: home, USERPROFILE: home, NO_COLOR: '1' }
  for (const k of ['PATH', 'SystemRoot', 'TEMP', 'TMP', 'TMPDIR', 'WINDIR', 'ComSpec', 'LANG']) {
    if (process.env[k]) env[k] = process.env[k]
  }
  const options = { env, cwd: home }
  function run(program, ...args) {
    const result = spawnSync(process.execPath, [bin(program), ...args], {
      ...options,
      encoding: 'utf8',
      timeout: 30000,
      maxBuffer: 8 * 1024 * 1024,
    })
    if (result.error) throw result.error
    if (result.status !== 0)
      throw Error(program + ' ' + args[0] + ' failed: ' + result.stderr + result.stdout)
    return result.stdout.trim()
  }
  function dir(...args) {
    const path = join(home, ...args)
    mkdirSync(path, { recursive: true })
    return path
  }
  return { home, options, run, dir, close: () => rmSync(home, { recursive: true, force: true }) }
}
