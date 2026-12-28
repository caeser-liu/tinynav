import { createHash } from 'node:crypto'
import { join, resolve } from 'node:path'
import assert from 'node:assert/strict'
import { root, read, json } from './workspace.mjs'

// These seven files are machine-written ASCII tables, without quoted fields.
// Reject an unexpected dialect instead of guessing or silently losing samples.
export const manifest = json(join(root, 'observations.json'))
export const digest = (bytes) => createHash('sha256').update(bytes).digest('hex')
export const sourceId = digest(JSON.stringify(manifest))

export function table(text) {
  assert(!/["\0]/.test(text), 'expected unquoted records')
  const [header, ...body] = text.trimEnd().split(/\r?\n/)
  const columns = header.split(',')
  assert.equal(new Set(columns).size, columns.length, 'duplicate column')
  return body.map((line, i) => {
    const cells = line.split(',')
    assert(
      cells.length === columns.length && cells.every((v) => v && v.trim() === v),
      'bad row ' + (i + 2),
    )
    return Object.fromEntries(
      columns.map((name, j) => {
        if (name === 'scene' || name === 'plan') return [name, cells[j]]
        const number = Number(cells[j])
        assert(Number.isFinite(number), 'invalid ' + name + ' in row ' + (i + 2))
        return [name, number]
      }),
    )
  })
}

// Linear quantiles match NumPy's default. The Orin samples are block means.
export function quantile(xs, p) {
  assert(xs.length && p >= 0 && p <= 1 && xs.every(Number.isFinite), 'invalid sample')
  const a = [...xs].sort((x, y) => x - y)
  const h = (a.length - 1) * p
  const i = Math.floor(h)
  return a[i] + (h - i) * (a[Math.ceil(h)] - a[i])
}
const q = (rows, key, p) =>
  quantile(
    rows.map((r) => r[key]),
    p,
  )
const positive = (x) => Number.isFinite(x) && x > 0

export function latency(rows) {
  assert.equal(rows.length, 128, 'need 64 pairs of measurements')
  const pairs = Array.from({ length: 64 }, () => ({}))
  for (const { block, order, plan, batch_us, single_copy_us } of rows) {
    assert(Number.isInteger(block) && pairs[block], 'invalid block')
    assert(['raw', 'opt'].includes(plan) && [0, 1].includes(order), 'invalid plan/order')
    assert(positive(batch_us) && positive(single_copy_us), 'invalid timing')
    assert(!pairs[block][plan], 'duplicate block / plan')
    pairs[block][plan] = { order, graph: batch_us, copy: single_copy_us }
  }
  for (const { raw, opt } of pairs) {
    assert(raw && opt && raw.order !== opt.order, 'incomplete timing pair')
  }
  const rawFirst = pairs.filter((d) => !d.raw.order).length
  assert.equal(rawFirst, 32, 'unbalanced order')
  const summary = (key) => {
    const raw = quantile(
      pairs.map((d) => d.raw[key]),
      0.5,
    )
    const opt = quantile(
      pairs.map((d) => d.opt[key]),
      0.5,
    )
    const faster = pairs.filter((d) => d.raw[key] > d.opt[key]).length
    return { raw, opt, faster, reduction: 100 * (1 - opt / raw) }
  }
  return { graph: summary('graph'), copy: summary('copy'), pairs }
}

function pose(r, key) {
  const mm = r[key + '_mm'],
    deg = r[key + '_deg']
  assert(Number.isFinite(mm) && mm >= 0 && deg >= 0 && deg <= 180, 'invalid pose error')
  const pass = mm <= 50 && deg <= 2
  assert.equal(Number(pass), r[key + '_accept'], 'decision disagrees with 50 mm and 2 degrees')
  return { mm, deg, pass }
}

export function compare(rows, left = 'fp16', right = 'int8') {
  assert(rows.length > 0, 'empty cohort')
  const ids = new Set()
  const pairs = rows.map((r) => {
    const id = r.scene + '/' + r.first + '-' + r.last
    assert(Number.isInteger(r.first) && r.first >= 0 && r.last === r.first + 3, 'wrong frame gap')
    assert(!ids.has(id), 'repeated frame pair')
    ids.add(id)
    const turn = r.turn_deg ?? r.turn
    assert(turn >= 0 && turn <= 180, 'missing reference angle')
    if (left === 'fp16')
      assert(r.fp16_ok === 1 && r.int8_ok === 1, 'solver failure needs explicit handling')
    return { id, turn, a: pose(r, left), b: pose(r, right) }
  })
  const pass = (k) => pairs.filter((x) => x[k].pass).length
  const p95 = (k) =>
    q(
      pairs.map((x) => x[k]),
      'mm',
      0.95,
    )
  const lost = pairs.filter((x) => x.a.pass && !x.b.pass)
  const gained = pairs.filter((x) => !x.a.pass && x.b.pass)
  const worst = pairs.reduce((a, b) => (b.b.mm - b.a.mm > a.b.mm - a.a.mm ? b : a))
  return {
    n: pairs.length,
    before: pass('a'),
    after: pass('b'),
    p95a: p95('a'),
    p95b: p95('b'),
    lost,
    gained,
    worst,
    pairs,
  }
}

export function measure(folder = process.env.BENCH_RECORDS || resolve(root, '..')) {
  const load = (name) => {
    const text = read(join(folder, name)).replace(/\r\n/g, '\n')
    assert.equal(digest(text), manifest.files[name], 'source mismatch ' + name)
    return table(text)
  }
  const runs = [0, 1, 2, 3].map((n) => latency(load('results/orin-' + n + '.csv')))
  const rows = ['xyz', 'desk'].flatMap((scene) =>
    load('tum/results/' + scene + '/pairs.csv')
      .filter((r) => r.lag === 3)
      .map((r) => ({ ...r, scene })),
  )
  const fast = rows.filter((r) => r.turn_deg >= 5)
  const other = load('tum/controls/results/rotation/fast.csv')
  assert(
    other.every((r) => r.turn >= 5 && r.scene === 'rpy'),
    'unexpected independent cohort',
  )
  return {
    runs,
    main: compare(rows),
    fast: compare(fast),
    refit: compare(other, 'int8_base', 'int8_cauchy'),
  }
}
