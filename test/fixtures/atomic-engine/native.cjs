// Protocol fixture for strata-poly. It exits when the owner's stdin closes.
const fs = require('node:fs')
const lines = require('node:readline').createInterface({ input: process.stdin })
const args = process.argv.slice(2)
if (!args.includes('--serve')) process.exit(2)
const context = args.includes('--ds41-draft') && !args.includes('--max-context') ? process.env.FIXTURE_R2_CONTEXT :
  args.includes('--context-cap') ? process.env.FIXTURE_NANO_CONTEXT : args[args.indexOf('--max-context') + 1]
if (!process.env.FIXTURE_WAIT) console.log('READY '+context+' stop')
let pending
lines.on('line', line => {
  if (process.env.FIXTURE_LOG) fs.appendFileSync(process.env.FIXTURE_LOG, line+'\n')
  if (line === 'QUIT') return process.exit(0)
  if (line === 'STOP') {
    if (pending) { console.log('DONE 0 '+pending+' 0 0 cancel 0 0 0');pending=undefined }
    return
  }
  const match = /^GEN (\d+) (?:[\w]+=[\w.-]+ )*([\d,]+)$/.exec(line)
  if (!match) return console.log('ERR invalid fixture command')
  const count = match[2].split(',').length
  if (process.env.FIXTURE_HANG) {pending=count;return}
  if (process.env.FIXTURE_CRASH) return process.exit(7)
  const output = (process.env.FIXTURE_TOKENS ?? '65,66').split(',')
  for (const id of output) console.log('T '+id)
  console.log('DONE '+output.length+' '+count+' 0 0 stop 0 0 0')
})
