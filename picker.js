import picks from './models.json'
const $=s=>document.querySelector(s)
const dialog=$('#picker')
let current='',rows=[],loaded=false
const short=id=>id.split('/').pop()
function choose(id){
 current=id
 $('#activeModel').textContent=id?(picks[short(id)]||short(id))+' · Fireworks · Paid usage':'Local library · Free'
 for(const b of document.querySelectorAll('[data-pick]'))b.setAttribute('aria-pressed',String(b.dataset.pick===short(id)))
 $('#model').title=id||'Local library · no API calls'
 $('form button').firstChild.textContent=id?'Generate ':'Make '
 $('#prompt').placeholder=id?'Describe a new 3D object…':'Search local objects…'
 if(dialog.open)dialog.close()
}
function render(){
 const list=$('#choices'),q=$('#filter').value.trim().toLowerCase()
 list.replaceChildren()
 const groups=new Map()
 for(const {id,chat} of rows){
  const label=picks[short(id)]||short(id)
  if(![id,label].join(' ').toLowerCase().includes(q))continue
  const group=chat?(picks[short(id)]?'Suggested':'Other chat models'):'Chat support unverified'
  if(!groups.has(group))groups.set(group,[])
  groups.get(group).push({id,label})
 }
 for(const title of ['Suggested','Other chat models','Chat support unverified']){
  if(!groups.has(title))continue
  const heading=document.createElement('h4');heading.textContent=title;list.append(heading)
  const items=groups.get(title)
  if(title==='Suggested')items.sort((a,b)=>Object.values(picks).indexOf(a.label)-Object.values(picks).indexOf(b.label))
  for(const {id,label} of items){
   const b=document.createElement('button')
   b.textContent=label+(current===id?' ✓':'')
   const sub=document.createElement('small');sub.textContent=id;b.append(sub)
   b.onclick=()=>choose(id);list.append(b)
  }
 }
 if(!list.childElementCount)list.textContent=loaded?'No match. Enter a full model ID below.':''
}
$('#model').onclick=async()=>{
 dialog.showModal();$('#filter').value='';render()
 if(!loaded){
  $('#note').textContent='Checking Fireworks…'
  try{
   const result=await fetch('/models').then(r=>r.json())
   if(!Array.isArray(result))throw Error(result.error)
   rows=result;loaded=true
   $('#note').textContent='Fireworks sends your prompt to the selected model. Usage may incur charges.'
  }catch(e){$('#note').textContent=e.message||'Could not load models.'}
  render()
 }
}
$('#filter').oninput=render
$('#local').onclick=()=>choose('')
$('#cancel').onclick=()=>dialog.close()
$('#custom').onsubmit=e=>{e.preventDefault();choose($('#customID').value.trim())}
export const model=()=>current

for(const b of document.querySelectorAll('[data-pick]')){
 b.onclick=()=>choose(b.dataset.pick.startsWith('shibugaki')?'accounts/admin-uydt6cyfnk6s/models/'+b.dataset.pick:b.dataset.pick?'accounts/fireworks/models/'+b.dataset.pick:'')
}
if(!window.embeddedGLB && new URLSearchParams(window.location.search).get('models')!=='0')$('#model').onclick()

$('#activeModel').onclick=$('#model').onclick
$('#prefs').onclick=()=>$('#options').showModal()
$('#apply').onclick=()=>$('#options').close()
export function settings(){
 const max=$('#budget'), effort=$('#effort').value.trim()
 if(!max.validity.valid)throw Error('Choose a positive whole token budget.')
 return {...(max.value?{max_tokens:Number(max.value)}:{}),...(effort?{reasoning_effort:effort}:{})}
}
