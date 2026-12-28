import { resolve, join } from 'node:path'
import { root, json } from './workspace.mjs'
import { publish, review } from './proof.mjs'
import { measure } from './measure.mjs'
import { cards } from './cards.mjs'

const [cmd = 'verify', path, key] = process.argv.slice(2)
if (!['measure', 'verify', 'issue'].includes(cmd)) throw Error('Use measure, verify or issue')
const folder = resolve(path || join(root, 'proof'))
const deck = cards(measure())
if (cmd === 'measure') {
  console.log(JSON.stringify(deck, null, 2))
} else {
  if (cmd === 'issue') {
    if (!path || key) throw Error('Provide a new directory, without a key')
    publish(folder, deck)
  }
  const selected = deck.filter((c) => !key || c.key === key)
  if (!selected.length) throw Error('Unknown statement key')
  const ok = await review(folder, selected, cmd === 'issue')
  console.log('Image', json(join(folder, 'pin.json')))
  for (const item of ok) {
    console.log('PASS', item.key, item.receipt, item.citation)
    console.log(selected.find((c) => c.key === item.key).text)
  }
}
