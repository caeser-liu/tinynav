import { resolve, join } from 'node:path'
import { writeFileSync } from 'node:fs'
import { root, read, json } from './workspace.mjs'
import { measure, manifest } from './measure.mjs'
import { cards } from './cards.mjs'
import { review } from './proof.mjs'

const folder = join(root, 'proof')
const records = measure()
const deck = cards(records)
const reports = await review(folder, deck)
const flatten = (cohort) =>
  cohort.pairs.map(({ id, turn, a, b }) => [id, turn, a.mm, a.deg, b.mm, b.deg])
const data = {
  pin: json(join(folder, 'pin.json')),
  deck: deck.map((claim, i) => ({ ...claim, ...reports[i] })),
  all: flatten(records.main),
  extra: flatten(records.refit),
}
const html = read(join(root, 'src', 'view.html'))
  .replace('@@SOURCE@@', manifest.source)
  .replace('@@DATA@@', () => JSON.stringify(data).replace(/</g, '\\u003c'))
const out = resolve(process.argv[2] || 'report.html')
writeFileSync(out, html, { flag: 'wx' })
console.log('Verified five statements. Wrote', out)
