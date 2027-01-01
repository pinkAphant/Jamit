/** Compile CAD records and re-read their GLB payloads. Input never executes as JS. */
import fs from 'node:fs'
import path from 'node:path'
import {createHash} from 'node:crypto'
import {createInterface} from 'node:readline'
import {isDeepStrictEqual} from 'node:util'
import {fileURLToPath} from 'node:url'
import {compileCadDocument} from '../../khr3/packages/cad/dist/index.js'
import {validateKhrGlb} from '../../khr3/packages/core/dist/glb.js'
import {disposeSceneResources} from '../../khr3/packages/core/dist/bundle.js'
const root=fileURLToPath(new URL('../exports/catalog/',import.meta.url))
const [source='trace',output='checked']=process.argv.slice(2)
fs.mkdirSync(path.join(root,'glb'),{recursive:true})
const result=fs.openSync(path.join(root,output+'.jsonl'),'w')
const digest=b=>createHash('sha256').update(b).digest('hex')

// If an inner contour shares an edge with the outside, it is a notch, not a hole.
function repair(profile){
 if(!profile||profile.kind!=='perforated'||profile.holes.length!==1)return false
 const outline=profile.outline,h=profile.holes[0]
 const area=a=>Math.abs(a.reduce((v,[x,y],i)=>{const [u,w]=a[(i+1)%a.length];return v+x*w-y*u},0)/2)
 for(let i=0;i<outline.length;i++){
  const [x,y]=outline[i], [u,v]=outline[(i+1)%outline.length]
  const dx=u-x,dy=v-y,len=dx*dx+dy*dy
  const t=h.map(([a,b])=>Math.abs((a-x)*dy-(b-y)*dx)<1e-11?((a-x)*dx+(b-y)*dy)/len:-1)
  for(let j=0;j<h.length;j++){
   const k=(j+1)%h.length
   if(!(t[j]>0&&t[j]<1&&t[k]>0&&t[k]<1))continue
   let arc=h.slice(k).concat(h.slice(0,k))
   if(t[j]<t[k])arc.reverse()
   const joined=[...outline.slice(0,i+1),...arc,...outline.slice(i+1)]
   if(Math.abs(area(joined)-(area(outline)-area(h)))>1e-10)continue
   profile.kind='polygon';profile.outline=joined;delete profile.holes;return true
  }
 }
 return false
}
let count=0,fail=0
for await(const line of createInterface({input:fs.createReadStream(path.join(root,source+'.jsonl'))})){
 const {id,sha,document,approximations}=JSON.parse(line)
 if(!document)continue
 const row={id,sha,approximations,repairs:[]}
 let compiled
 try{
  try{compiled=compileCadDocument(document)}catch(e){
   if(!String(e).includes('Invalid outline'))throw e
   for(const b of document.bodies)for(const s of b.solids)if(repair(s.profile))row.repairs.push('notch:'+s.name)
   if(!row.repairs.length)throw e
   compiled=compileCadDocument(document)
  }
  const bytes=Buffer.from(await compiled.toGlb())
  const validation=validateKhrGlb(new Uint8Array(bytes))
  if(!validation.valid)throw Error(JSON.stringify(validation.issues).slice(0,280))
  const gltf=JSON.parse(bytes.subarray(20,20+bytes.readUInt32LE(12)))
  const record=gltf.scenes[gltf.scene??0].extras.khrCad
  if(!isDeepStrictEqual(record.document,JSON.parse(JSON.stringify(document))))throw Error('CAD round trip mismatch')
  if(!gltf.meshes?.length)throw Error('No geometry')
  row.bodies=document.bodies.length
  row.joints=document.bodies.filter(b=>b.joint).length
  row.glb=digest(bytes)+'.glb'
  row.size=bytes.length
  if(!fs.existsSync(path.join(root,'glb',row.glb)))fs.writeFileSync(path.join(root,'glb',row.glb),bytes)
 }catch(e){row.error=String(e).slice(0,300);fail++}
 finally{if(compiled)disposeSceneResources(compiled.scene)}
 fs.writeSync(result,JSON.stringify(row)+'\n')
 if(++count%500===0)console.log(count,fail)
}
fs.closeSync(result)
console.log({count,fail})
