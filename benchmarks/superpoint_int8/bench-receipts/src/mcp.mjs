import { spawn } from 'node:child_process'
import { createInterface } from 'node:readline'
import { bin } from './workspace.mjs'

// One isolated stdio connection. Keep a single in-flight request.
export async function withMount(work, config, fn) {
  const child = spawn(process.execPath, [bin('mcp'), '--config', config], {
    ...work.options,
    stdio: ['pipe', 'pipe', 'pipe'],
  })
  const closed = new Promise((done) => child.once('close', done))
  const lines = createInterface({ input: child.stdout, crlfDelay: Infinity })
  const replies = lines[Symbol.asyncIterator]()
  let next = 1,
    log = '',
    timedOut = false
  child.on('error', (e) => {
    log += e.message
  })
  const watchdog = setTimeout(() => {
    timedOut = true
    child.kill()
  }, 45000)
  child.stderr.on('data', (b) => {
    log = (log + b).slice(-1600)
  })
  child.stdin.on('error', (e) => {
    log += e.message
  })
  const send = (obj) => child.stdin.write(JSON.stringify({ jsonrpc: '2.0', ...obj }) + '\n')
  async function request(method, params) {
    const id = next++
    send({ id, method, params })
    for (;;) {
      const { done, value } = await replies.next()
      if (done)
        throw Error((timedOut ? 'MCP timeout' : 'MCP stopped') + ' during ' + method + ' ' + log)
      const r = JSON.parse(value)
      if (r.id === undefined) continue
      if (r.id !== id) throw Error('Unexpected MCP response id')
      if (r.error) throw Error(method + ': ' + r.error.message)
      return r.result
    }
  }
  try {
    await request('initialize', {
      protocolVersion: '2025-11-25',
      capabilities: {},
      clientInfo: { name: 'benchmark-reader', version: '1.0.0' },
    })
    send({ method: 'notifications/initialized' })
    return await fn(async (name, args = {}) => {
      const r = await request('tools/call', { name, arguments: args })
      if (r.isError) throw Error(name + ': ' + r.content[0].text)
      return r.structuredContent ?? JSON.parse(r.content[0].text)
    })
  } finally {
    child.stdin.end()
    const timer = setTimeout(() => child.kill(), 2500)
    try {
      await closed
    } finally {
      clearTimeout(timer)
      clearTimeout(watchdog)
      lines.close()
    }
  }
}
