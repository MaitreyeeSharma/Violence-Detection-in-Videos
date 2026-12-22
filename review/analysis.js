function check(ok,message='Check the field names, types and values against the example.'){
 if(!ok)throw new Error(message)
}
const valid=(...values)=>values.every(v=>typeof v==='string'&&v.trim())
const num=Number.isFinite
const key=s=>s.trim().toLowerCase()
const pct=(a,b)=>b?(100*a/b).toFixed(1)+'%':'—'

function analyze(rows){
 check(Array.isArray(rows)&&rows.length>0&&rows.length<=500&&rows.every(r=>r&&typeof r==='object'&&!Array.isArray(r)),'Supply 1–500 JSON records.')
 for(const r of rows)check([0,1].includes(r.label)&&num(r.score)&&r.score>=0&&r.score<=1)
return [.3,.5,.7,.9].map(t=>{
 let tp=0,fp=0,fn=0
 for(const r of rows)if(r.score>=t)r.label?tp++:fp++
 else if(r.label)fn++
 return [t,fp,fn,pct(tp,tp+fp),pct(tp,tp+fn)]
})
}
if(typeof module!=='undefined')module.exports=analyze
