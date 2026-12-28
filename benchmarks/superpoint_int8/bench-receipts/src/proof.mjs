import assert from 'node:assert/strict'
import { resolve, join } from 'node:path'
import { copyFileSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { json, write, sandbox } from './workspace.mjs'
import { withMount } from './mcp.mjs'
import { page, matchClaim } from './cards.mjs'

export function publish(out, deck) {
  mkdirSync(out) // Deliberately require a fresh directory.
  const w = sandbox()
  try {
    const cfg = join(w.home, 'publisher.json')
    for (const c of deck) {
      const dir = w.dir('skills', c.key)
      writeFileSync(join(dir, 'SKILL.md'), page(c) + '\n')
    }
    w.run(
      'box',
      'init',
      '--config',
      cfg,
      '--skills',
      w.dir('skills'),
      '--managed-skills',
      w.dir('managed'),
      '--agent',
      'publisher',
    )
    w.run('box', 'build', '--config', cfg)
    const box = join(w.home, '.knolo', 'box')
    const { scopes } = json(join(box, 'pins.json'))
    assert.deepEqual(Object.keys(scopes), ['skills'])
    const { sha256, stateRoot } = scopes.skills
    write(join(out, 'pin.json'), { sha256, stateRoot })
    for (const [src, dst] of [
      ['skills.v5', 'bench.v5'],
      ['policy.json', 'policy.json'],
    ]) {
      const from = join(box, src)
      assert(!readFileSync(from).includes(w.home), 'publisher path in image')
      copyFileSync(from, join(out, dst))
    }
  } finally {
    w.close()
  }
}

function prove(w, bundle, img, pin) {
  const report = JSON.parse(w.run('cli', 'receipt', 'verify', bundle, '--pack', img))
  assert.equal(report.ok, true)
  assert.equal(report.byteSha256, pin.sha256)
  const citation = JSON.parse(w.run('cli', 'receipt', 'cite', bundle, '--pack', img))
  assert.deepEqual(citation.pack, { byteSha256: pin.sha256, stateRoot: pin.stateRoot })
  return { report, citation }
}

// Independent reader: fresh policy mount, storage and stdio server per session.
// Only the immutable image, policy and portable records cross this boundary.
export async function review(folder, deck, issuing = false) {
  const base = resolve(folder)
  const pin = json(join(base, 'pin.json'))
  const w = sandbox()
  const config = join(w.home, 'reader.json')
  const img = join(base, 'bench.v5')
  try {
    w.run(
      'cli',
      'mount',
      'add',
      'sha256:' + pin.sha256,
      '--id',
      'report',
      '--agent',
      'benchmark',
      '--audit-dir',
      w.dir('audit'),
      '--config',
      config,
      '--policy',
      join(base, 'policy.json'),
      '--path',
      img,
    )
    return await withMount(w, config, async (call) => {
      const result = []
      for (const c of deck) {
        const found = await call('knolo_search', { query: c.query, imageIds: ['report'], limit: 5 })
        const all = found.hits.filter((h) => h.match === 'all')
        assert.equal(all.length, 1, c.key + ' must identify one complete match')
        const hit = all[0]
        const object = await call('knolo_get', {
          imageId: 'report',
          objectId: hit.objectId,
          stateRoot: pin.stateRoot,
        })
        const path = join(base, c.key + '.receipt.json')
        const answer = join(base, c.key + '.answer.json')
        if (issuing) {
          w.run('cli', 'receipt', 'export', hit.receiptId, '--config', config, '--out', path)
          assert(!readFileSync(path).includes(w.home), 'reader path in receipt')
        }
        const { report, citation } = prove(w, path, img, pin)
        const { receipt } = json(path)
        assert.equal(report.receiptId, receipt.receiptId)
        if (issuing) write(answer, { claim: c, citation })
        const doc = json(answer)
        assert.deepEqual(Object.keys(doc).sort(), ['citation', 'claim'])
        assert.deepEqual(doc.citation, citation, c.key + ' needs its own receipt')
        matchClaim(doc.claim, c, receipt, hit, object)
        result.push({
          key: c.key,
          receipt: receipt.receiptId,
          pass: report.ok,
          citation: citation.bundleSha256,
        })
      }
      return result
    })
  } finally {
    w.close()
  }
}
