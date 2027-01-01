import {catalog,stations,dimensions,exportAssetGlb,validateKhrGlb} from './engine.mjs'
import fs from 'node:fs'
fs.mkdirSync('models',{recursive:true})
const results=[], errors=[]
for (const [i,x] of catalog.entries()){
 const domain=Object.keys(stations).find(k=>stations[k].archetypes.includes(x.key))||'cad'
 const fields=x.kind==='cad'?x.document.params||[]:dimensions(x)
 const recipes=[{archetype:x.key}]
 if(x.group==='chassis')for(const engineHp of [190,320])recipes.push({archetype:x.key,parameters:{engineHp}}); for(const d of fields.slice(0,2)){
 const v=d.stock??d.default
 if(!Number.isFinite(v)||!Number.isFinite(d.max)||!Number.isFinite(d.min))continue
 let val=Number((v+(d.max-v||d.min-v)*0.25).toFixed(5))
 if(d.id.endsWith('Mm'))val=Math.round(val); if(v!==val) recipes.push({archetype:x.key,parameters:{[d.id]:val}})
 }
 for(const [j,r] of recipes.entries()){
 try{
 const bytes=await exportAssetGlb(r)
 const result=validateKhrGlb(bytes)
 if(!result.valid)throw Error(JSON.stringify(result.issues).slice(0,300))
 const buf=Buffer.from(bytes),g=JSON.parse(buf.subarray(20,20+buf.readUInt32LE(12)))
 const file='models/'+i+'-'+j+'.glb'
 fs.writeFileSync(file,buf)
 results.push({domain,group:x.group,kind:x.kind,recipe:r,file,meshes:g.meshes?.length,bodies:g.nodes.filter(n=>n.extensions?.KHR_physics_rigid_bodies?.motion).length,colliders:g.nodes.filter(n=>n.extensions?.KHR_physics_rigid_bodies?.collider).length})
 }catch(e){errors.push({r,error:e.message.slice(0,300)})}
 }
 if(i%25===0)console.log(i,results.length,errors.length)
}
fs.writeFileSync('catalog.json',JSON.stringify({keys:catalog.map(x=>x.key),results,errors},null,2))
console.log(results.length,errors.length)
