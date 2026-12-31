const $=s=>document.querySelector(s)
const editor=$('#source'), dialog=$('#work')
let tab='python', result={},origin
function select(key){
 tab=key
 for(const k of ['python','cad','report'])$('#'+k+'Tab').setAttribute('aria-pressed',k===key)
 editor.hidden=key!=='python'
 $('#readout').hidden=!editor.hidden
 $('#readout').textContent=JSON.stringify(result[key],null,2)
}
for(const k of ['python','cad','report'])$('#'+k+'Tab').onclick=()=>select(k)
$('#closeWork').onclick=()=>dialog.close()
$('#studio').onclick=()=>dialog.showModal()
$('#taper').onclick=()=>{
 select('python')
 editor.value=`a = radians(30)/2
leg = capsule(1.2, .32, .11, name="Taper", at=[0,.32+.6*cos(2*a),0],
              quat=[0,0,-sin(a),cos(a)], color="#7046fa")
cad = document("Tilted capsule", body("Leg",leg))`
 origin=null
}
$('#download').onclick=()=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([editor.hidden?$('#readout').textContent:editor.value]))
 a.download=tab==='python'?'design.py':tab+'.json'
 a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
export function display(extras){
 const meta=extras.jamit||{}
 origin=meta.model
 result={cad:extras.khrCad.document,report:meta.assembly}
 editor.value=meta.source||''
 $('#origin').textContent=(origin||'Local')+(meta.edited?' · edited':'')+' '+Object.entries(meta.settings||{}).map(([k,v])=>k+' '+v).join(' · ')
 const issues=meta.assembly?.findings.filter(f=>f.kind!=='face_contact').length
 $('#reportTab').textContent='Assembly'+(issues?' · '+issues:'')+(meta.assembly?.complete===false?' · partial':'')
 $('#problem').textContent=''
 select('python')
}
export function showError(error){
 if(error.source){
  origin=error.model
  editor.value=error.source
  $('#origin').textContent=origin+' · failed output · CAD and assembly refer to previous build'
  select('python')
  if(!dialog.open)dialog.showModal()
 }
 $('#problem').textContent=error.message
}
export function connect(run){
 $('#compile').onclick=()=>run(editor.value,origin,true)
}
