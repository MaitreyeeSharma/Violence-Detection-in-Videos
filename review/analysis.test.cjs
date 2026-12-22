const assert=require('node:assert/strict')
const analyze=require('./analysis.js')
const sample=[
  {
    "label": 1,
    "score": 0.83
  },
  {
    "label": 0,
    "score": 0.57
  },
  {
    "label": 1,
    "score": 0.45
  },
  {
    "label": 0,
    "score": 0.12
  }
]
assert.ok(analyze(sample).flat().includes('100.0%'))
assert.throws(()=>analyze([]))
assert.throws(()=>analyze([{}]))
assert.throws(()=>analyze(Array(501).fill(sample[0])))
assert.equal(analyze([{label:0,score:0}])[0][3],'—')
