import { sourceId } from './measure.mjs'
import assert from 'node:assert/strict'

const round = (x, dp = 2) => Number(x.toFixed(dp))
const span = (values) => [round(Math.min(...values), 1), round(Math.max(...values), 1)]
const signed = (r) => ({
  records: r.n,
  passesBefore: r.before,
  passesAfter: r.after,
  gained: r.gained.length,
  lost: r.lost.length,
  p95mm: [round(r.p95a), round(r.p95b)],
})
const pair = (x) => ({
  id: x.id,
  mm: [round(x.a.mm), round(x.b.mm)],
  degrees: [round(x.a.deg), round(x.b.deg)],
})

export function cards({ runs, main, fast, refit }) {
  const g = runs[0].graph
  const speed = span(runs.map((r) => r.graph.reduction))
  const net = main.before - main.after
  const desk = fast.pairs.filter((p) => p.id.startsWith('desk/')).length
  const largest = pair(main.worst)
  const [risk0, risk1] = signed(fast).p95mm
  const [base, cauchy] = signed(refit).p95mm
  return [
    {
      key: 'latency',
      query: 'orin graph latency',
      scope: 'AGX Orin / SuperPoint / 1 x 1 x 320 x 424 / CUDA graph',
      values: {
        blocksPerRun: runs[0].pairs.length,
        launchesPerBlock: 12,
        p50us: [round(g.raw, 3), round(g.opt, 3)],
        reductionPercent: speed,
        wins: runs.map((r) => r.graph.faster),
      },
      text:
        'SuperPoint graph latency fell by ' +
        speed.join(' to ') +
        '% across four AGX Orin runs. The first run went from ' +
        (g.raw / 1000).toFixed(3) +
        ' to ' +
        (g.opt / 1000).toFixed(3) +
        ' ms. Each median uses 64 block means of 12 launches. The timer excludes transfers and the rest of the navigation pipeline.',
    },
    {
      key: 'crossings',
      query: 'paired threshold crossings',
      scope: 'TUM xyz + desk / lag 3 / FP16 to INT8 / translation <= 50 mm and rotation <= 2 degrees',
      values: signed(main),
      text:
        'Of ' +
        main.n +
        ' pairs, ' +
        main.before +
        ' passed with FP16 and ' +
        main.after +
        ' with INT8. The net loss of ' +
        net +
        ' hides ' +
        (main.lost.length + main.gained.length) +
        ' changed decisions. ' +
        main.lost.length +
        ' fell outside the limits and ' +
        main.gained.length +
        ' moved inside. These are descriptive tolerances chosen for this comparison.',
    },
    {
      key: 'turns',
      query: 'rapid turns tail',
      scope: 'TUM xyz + desk / lag 3 / reference rotation >= 5 degrees / original point order',
      values: { ...signed(fast), fromDesk: desk },
      text:
        'On ' +
        fast.n +
        ' fast turns translation error p95 rose from ' +
        risk0 +
        ' mm with FP16 to ' +
        risk1 +
        ' mm with INT8. ' +
        desk +
        ' came from desk. This subset is sensitive to point order and says little about other routes.',
    },
    {
      key: 'example',
      query: 'largest translation increase',
      scope: 'TUM xyz + desk / lag 3 / largest INT8 minus FP16 translation error',
      values: largest,
      text:
        'The largest increase was ' +
        largest.id +
        '. Translation error went from ' +
        largest.mm[0] +
        ' to ' +
        largest.mm[1] +
        ' mm. Inspect this pair before extrapolating from the median. The reference is a relative pose with registered depth.',
    },
    {
      key: 'refit',
      query: 'rpy cauchy refit',
      scope: 'TUM rpy / lag 3 / reference rotation >= 5 degrees / INT8 base to INT8 Cauchy',
      values: { ...signed(refit), losses: refit.lost.map(pair) },
      text:
        'On a separate ' +
        refit.n +
        '-turn replay the experimental Cauchy refit lowered INT8 translation p95 from ' +
        base +
        ' to ' +
        cauchy +
        ' mm. ' +
        refit.gained.length +
        ' more passed, but ' +
        refit.lost.map((x) => x.id).join(' and ') +
        ' failed the rotation limit. This replay changes the solver and cannot be credited to quantization.',
    },
  ].map((c) => ({ ...c, observations: sourceId }))
}

export function page(card) {
  return [card.query, card.scope, '', card.text, '', 'Observations ' + card.observations].join('\n')
}

// A citation covers a query, not arbitrary prose placed near the citation.
// Check the full, bounded answer against an independent replay of the observations.
export function matchClaim(claim, expected, receipt, hit, object) {
  assert.deepEqual(claim, expected, 'statement differs from the measured result')
  assert.equal(receipt.query, expected.query, 'query mismatch')
  assert.equal(receipt.hitCount, 1, 'ambiguous receipt')
  assert.equal(receipt.match, 'all', 'partial match')
  assert.equal(hit.match, 'all', 'partial replay')
  assert.equal(receipt.returned.length, 1)
  const [{ objectId, start, end }] = receipt.returned
  assert.deepEqual(
    [hit.objectId, hit.start, hit.end],
    [objectId, start, end],
    'different retrieved passage',
  )
  assert.equal(receipt.stateRoot, hit.stateRoot, 'stale search')
  assert.equal(object.stateRoot, receipt.stateRoot, 'stale document')
  assert.equal(object.objectId, objectId)
  const marker = object.content.indexOf('\n\n')
  assert(marker > 0)
  assert.equal(object.content.slice(marker + 2).trimEnd(), page(expected), 'wrong measured page')
}
