import {clearance} from './clearance.js'
import {model as selected,settings} from './picker.js'
import {pile} from './pile.js'
import {bind,move} from './motion.js'
import * as T from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {makePortal} from './portal.js'
import {display,connect,showError} from './workbench.js'
import {createElement,Layers,Truck,DoorOpen,Armchair,Download,Dices,Plus,Minus,Scan,Box,ArrowUp,Sparkles,Circle,Archive} from 'lucide'
const icons={Layers,Truck,DoorOpen,Armchair,Download,Dices,Plus,Minus,Scan,Box,ArrowUp,Sparkles,Circle,Archive}
const $=s=>document.querySelector(s)
for(let el of document.querySelectorAll('[data-icon]')) el.prepend(createElement(icons[el.dataset.icon]))
const renderer=new T.WebGLRenderer({antialias:true,alpha:true}),canvas=renderer.domElement
$('main').append(canvas)
renderer.setPixelRatio(Math.min(devicePixelRatio,2))
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFShadowMap
const scene=new T.Scene(),camera=new T.OrthographicCamera(-3,3,3,-3,.01,100)
const controls=new OrbitControls(camera,canvas)
controls.enablePan=false
controls.enableDamping=true
controls.maxZoom=5;controls.minZoom=.45
const root=new T.Group()
renderer.localClippingEnabled=true
const ground=new T.Plane(new T.Vector3(0,1,0),0)
scene.add(root,new T.HemisphereLight(0xfffaff,0xe7d7ff,1.83))
const key=new T.DirectionalLight(0xfff4df,2.25)
key.position.set(-4,8,5);key.castShadow=true;key.shadow.mapSize.set(2048,2048)
key.shadow.normalBias=.008;key.shadow.bias=-.0002;key.shadow.radius=5
scene.add(key)
const rim=new T.DirectionalLight(0xffeeff,1.6)
rim.position.set(3,4,-4);scene.add(rim)
const floor=new T.Mesh(new T.PlaneGeometry(20,20),new T.ShadowMaterial({opacity:.16,color:0x443577}))
floor.rotation.x=-Math.PI/2;floor.receiveShadow=true;scene.add(floor)
let joints=[],name='',request=0,blobUrl
function resize(){
 const w=innerWidth,h=innerHeight
 renderer.setSize(w,h)
 const unit=Math.max(3.65/Math.max(h-(w<=1060?385:325),170),5.6/w)
 camera.left=-w*unit/2;camera.right=-camera.left
 camera.top=(h*.5-(w<=1060?16:46))*unit;camera.bottom=camera.top-h*unit
 camera.updateProjectionMatrix()
}
function reset(){
 camera.position.set(name.includes('pickup')?8:-5,3.6,10)
 camera.zoom=1;controls.target.set(0,0,0);controls.update();resize()
}
onresize=resize;reset()
$('#reset').onclick=reset
for(let [id,f] of [['plus',1.2],['minus',1/1.2]]) $('#'+id).onclick=()=>{
 camera.zoom=T.MathUtils.clamp(camera.zoom*f,.45,5);camera.updateProjectionMatrix()
}
const portal=makePortal(scene)
let simulation,piling=false,stack=[],arrived=0,busy=false
connect(run)
if(window.embeddedGLB)$('#studio').hidden=true
$('#pile').onclick=()=>{
 simulation?.dispose();simulation=null
 piling=!piling
 $('#pile').setAttribute('aria-pressed',piling)
 if(!piling&&stack.length>1){
  const last=stack.pop()
  clearStack()
  stack=[last];root.add(last.model)
 }
 arrange();reset()
}
function discard(item){
 simulation?.remove(item)
 root.remove(item.model)
 item.model.traverse(o=>{o.geometry?.dispose();o.material?.dispose()})
}
function clearStack(){
 stack.forEach(discard);stack=[]
}
function arrange(){
 if(!piling){
 root.scale.setScalar(1);root.position.setScalar(0)
 let y=0
 stack.forEach(({model,sz,center},i)=>{
   const s=Math.min(4.1/Math.max(sz.x,sz.z),2.85/sz.y)
   stack[i].drop=0;model.scale.setScalar(s)
   model.rotation.y=i%2?.33:0
   model.position.copy(center).multiplyScalar(-s).applyQuaternion(model.quaternion)
   model.position.y+=y+s*sz.y/2
   y+=s*sz.y
 })
 const factor=Math.min(1,3.15/y)
 root.scale.setScalar(factor);root.position.y=-factor*y/2
 floor.position.y=root.position.y-.004
 }
 joints=stack.flatMap(item=>item.joints)
 $('#info').textContent=(stack.length>1?stack.length+' objects · ':'')+(joints.length?joints.length+' joints · Click a moving part':'Drag to orbit · Scroll to zoom')
 if(piling){
  root.position.y=-1.32;root.scale.setScalar(.78)
  floor.position.y=-1.325
  if(!simulation){
   simulation=pile(root)
   for(const item of stack)simulation.insert(item)
  }else simulation.insert(stack.at(-1))
  $('#info').textContent='Pile mode · '+stack.length+' creations'
 }
 $('#save').title='Export newest object'
 updateLabel()
}
function updateLabel(){
 let open=joints.some(j=>j.want)
 $('#doors').hidden=!joints.length
 $('#doors').lastChild.textContent=(open?'Close':'Open')+(name.includes('Double door')?' doors':' moving parts')
}
$('#doors').onclick=()=>{
 let want=!joints.some(j=>j.want)
 joints.forEach(j=>j.want=want);updateLabel()
}
function locate(){
 const rays=new T.Raycaster()
 return e=>{
 rays.setFromCamera(new T.Vector2(2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight),camera)
 let obj=rays.intersectObject(root)[0]?.object
 while(obj){const j=joints.find(j=>j.pivot===obj);if(j)return j;obj=obj.parent}
 }
}
const hit=locate()
let down
canvas.onpointerdown=e=>down=[e.clientX,e.clientY]
canvas.onpointermove=e=>canvas.style.cursor=hit(e)?'pointer':'grab'
canvas.onpointerup=e=>{
 if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>5)return
 const j=hit(e);if(j){j.want=!j.want;updateLabel()}
}
function mount(g){
 const json=g.parser.json,model=g.scene
 name=model.userData.khrCad.document.name
 if(!piling)clearStack()

 const nodes=[]
 model.traverse(o=>{
  const index=g.parser.associations.get(o)?.nodes
  if(index!=null)nodes[index]=o
  if(o.isMesh){
   o.castShadow=o.receiveShadow=true
   o.material.clippingPlanes=[ground]
  }
 })
 joints=bind(g,nodes)
 if(joints.length&&model.userData.jamit)model.userData.jamit.assembly.motion=clearance(model,joints)
 const bounds=new T.Box3().setFromObject(model),sz=bounds.getSize(new T.Vector3())
 root.add(model)
 stack.push({model,sz,center:bounds.getCenter(new T.Vector3()),joints})
 arrange();arrived=performance.now()
 $('#title').textContent=name.replace(/^(veh|prop|inst)_/,'').replaceAll('_',' ')

 updateLabel();reset()
}
$('#status').onclick=()=>$('#status').textContent=''
async function run(q,model=selected(),edit=false){
 if($('form button').disabled||!q.trim())return
 const triggers=document.querySelectorAll('footer form button,nav button,#random,#compile,#pile')
 triggers.forEach(b=>b.disabled=true)
 const id=++request
 busy=true;$('#status').textContent='Making…'
 try{
 const response=edit?await fetch('/compile',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source:q,model})}):model?await fetch('/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model,prompt:q,...settings()})}):await fetch(window.embeddedGLB||'/make?q='+encodeURIComponent(q))
 if(!response.ok){const error=await response.json();throw Object.assign(Error(error.error),error)}
 const data=await response.arrayBuffer()
 const g=await new GLTFLoader().parseAsync(data,'')
 if(id!==request)return
 mount(g)
 display(g.scene.userData)
 if(edit)$('#work').close()
 if(blobUrl)URL.revokeObjectURL(blobUrl)
 $('#save').href=blobUrl=URL.createObjectURL(new Blob([data],{type:'model/gltf-binary'}))
 $('#save').download=name+'.glb'
 $('#status').textContent=''
 }catch(e){showError(e);$('#status').textContent=e.message}finally{triggers.forEach(b=>b.disabled=false);if(id===request)busy=false}
}
$('form').onsubmit=e=>{e.preventDefault();run($('input').value)}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>run($('input').value=b.textContent))
$('#random').onclick=()=>run(selected()?'Design a surprising colorful toy with moving parts':'surprise')
run('cabinet','')
renderer.setAnimationLoop(()=>{
 for(const j of joints){
  move(j,j.value+((j.want?j.amount:0)-j.value)*.125)
 }
 simulation?.tick()
 const glow=busy?1:Math.max(0,1-(performance.now()-arrived)/1300)
 ground.constant=-floor.position.y
 portal.update(performance.now(),floor.position.y+.002,.76+.24*glow)
 if(stack.length&&!piling){
  const last=stack.at(-1)
  const dt=Math.min(1,(performance.now()-arrived)/550)
  last.model.position.y-=last.drop||0
  last.drop=-last.sz.y*last.model.scale.y*(1-dt)**3
  last.model.position.y+=last.drop
 }
 controls.update();renderer.render(scene,camera)
})
