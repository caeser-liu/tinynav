import test from 'node:test'
import assert from 'node:assert/strict'
import { join } from 'node:path'
import { copyFileSync, cpSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { json, root, write } from '../src/workspace.mjs'
import { latency, compare, measure, quantile, table } from '../src/measure.mjs'
import { cards } from '../src/cards.mjs'
import { publish, review } from '../src/proof.mjs'

const inputs = measure()
const deck = cards(inputs)
const published = join(root, 'proof')
const scratch = async (fn) => {
  const d = mkdtempSync(join(tmpdir(), 'bench-test-'))
  try {
    await fn(d)
  } finally {
    rmSync(d, { recursive: true, force: true })
  }
}

test('linear quantiles use interpolation and preserve input order', () => {
  const xs = [48, 30, 0, 1, 28]
  assert.equal(quantile(xs, 0.5), 28)
  assert(Math.abs(quantile(xs, 0.95) - 44.4) < 1e-12)
  assert.deepEqual(xs, [48, 30, 0, 1, 28])
  for (const x of [[], [undefined], [NaN, 1]]) assert.throws(() => quantile(x, 0.95))
})

test('malformed measurements never become zeroes', () => {
  for (const data of ['x,y\n1,', 'x,x\n1,1', 'x\nNaN', 'x\nInfinity', 'x\n"1"', 'x,y\n1, ,6'])
    assert.throws(() => table(data))
  assert.deepEqual(table('x,y\r\n0,1\r\n'), [{ x: 0, y: 1 }])
})

test('timing denominators and plan attribution are stable under reordering', () => {
  const rows = inputs.runs[0].pairs.flatMap((p, block) =>
    ['raw', 'opt'].map((plan) => ({
      block,
      order: p[plan].order,
      plan,
      batch_us: p[plan].graph,
      single_copy_us: p[plan].copy,
    })),
  )
  assert.deepEqual(latency(rows.reverse()), inputs.runs[0])
  assert.throws(() => latency(rows.slice(1)), /64 pairs/)
  assert.throws(() => latency([rows[1], ...rows.slice(1)]), /duplicate/)
  assert.throws(() => latency([{ ...rows[0], order: rows[1].order }, ...rows.slice(1)]), /incomplete/)
  assert.deepEqual(deck[0].values.p50us, [2234.584, 1888.099])
  assert.deepEqual(deck[0].values.reductionPercent, [15.5, 17.3])
  assert.deepEqual(deck[0].values.wins, [64, 64, 64, 64])
})

test('a pair needs both limits, including at the exact boundary', () => {
  const r = {
    scene: 'x',
    first: 3,
    last: 6,
    turn_deg: 5,
    fp16_ok: 1,
    int8_ok: 1,
    fp16_mm: 50,
    fp16_deg: 2,
    fp16_accept: 1,
    int8_mm: 49,
    int8_deg: 2.0001,
    int8_accept: 0,
  }
  assert.equal(compare([r]).lost.length, 1)
  assert.throws(() => compare([r, r]), /repeated/)
  assert.throws(() => compare([{ ...r, int8_ok: 0 }]), /solver failure/)
  assert.throws(() => compare([{ ...r, int8_accept: 1 }]), /decision/)
  assert.throws(() => compare([{ ...r, last: 4 }]), /frame gap/)
})

test('reconstruct both directions of the net count and the fast-turn tail', () => {
  const { main, fast, refit } = inputs
  assert.deepEqual(
    [main.n, main.before, main.after, main.lost.length, main.gained.length],
    [1380, 1369, 1366, 8, 5],
  )
  assert.equal(main.worst.id, 'desk/190-193')
  assert.equal(fast.n, 86)
  assert.equal(deck[2].values.fromDesk, 85)
  assert.deepEqual(deck[2].values.p95mm, [47.83, 63.29])
  assert.equal(refit.n, 483)
  assert.deepEqual(
    refit.lost.map((x) => x.id),
    ['rpy/115-118', 'rpy/122-125'],
  )
  assert.deepEqual(deck[4].values.p95mm, [27.56, 20.89])
})

test('fresh reader replays the five committed receipts', async () => {
  const results = await review(published, deck)
  assert.equal(new Set(results.map((x) => x.receipt)).size, 5)
  assert(results.every((r) => r.pass))
})

test('independent rebuild makes identical image bytes without reusing a home', () =>
  scratch(async (d) => {
    const out = join(d, 'new')
    publish(out, deck)
    for (const name of ['pin.json', 'bench.v5', 'policy.json'])
      assert.deepEqual(readFileSync(join(out, name)), readFileSync(join(published, name)))
  }))

test('a valid graph receipt cannot attest to robot latency or an edited number', () =>
  scratch(async (d) => {
    cpSync(published, d, { recursive: true })
    const path = join(d, 'latency.answer.json')
    const a = json(path)
    a.claim.text = a.claim.text.replace('SuperPoint graph latency', 'End-to-end navigation latency')
    write(path, a)
    await assert.rejects(review(d, deck.slice(0, 1)), /statement differs/)
    a.claim.text = deck[0].text
    a.claim.values.p50us[0] += 1
    write(path, a)
    await assert.rejects(review(d, deck.slice(0, 1)), /statement differs/)
  }))

test('swapping a complete valid bundle plus citation still fails for the wrong question', () =>
  scratch(async (d) => {
    cpSync(published, d, { recursive: true })
    const a = json(join(d, 'turns.answer.json'))
    a.citation = json(join(d, 'latency.answer.json')).citation
    write(join(d, 'turns.answer.json'), a)
    copyFileSync(join(d, 'latency.receipt.json'), join(d, 'turns.receipt.json'))
    await assert.rejects(review(d, [deck[2]]), /query mismatch/)
  }))

test('new answer with correct text but another citation is rejected', () =>
  scratch(async (d) => {
    cpSync(published, d, { recursive: true })
    const a = json(join(d, 'example.answer.json'))
    a.citation = json(join(d, 'turns.answer.json')).citation
    write(join(d, 'example.answer.json'), a)
    await assert.rejects(review(d, [deck[3]]), /own receipt/)
  }))
