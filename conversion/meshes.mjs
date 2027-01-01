import fs from 'node:fs'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {createHash} from 'node:crypto'
import {validateKhrGlb} from '../../khr3/packages/core/dist/glb.js'
const root=fileURLToPath(new URL('../exports/catalog/',import.meta.url))
const out=fs.openSync(path.join(root,'meshes.jsonl'),'w')
for(const dir of ['native','../../../AI/kolmo_swarm/rust_c12_glbs','../../../AI/kolmo-lab/models','../../../CubicWave/out_sand3d','../../../CubicWave/renders/wishlist_run/glb','../../../CubicWave/renders/wishlist_retry/glb','../../../CubicWave/out_sand3d_hf']){
 const folder=path.resolve(root,dir)
 if(!fs.existsSync(folder))continue
 for(const file of fs.readdirSync(folder).filter(f=>f.endsWith('.glb'))){
  const row={dir,key:file.slice(0,-4)}
  try{
   const bytes=fs.readFileSync(path.join(folder,file))
   const v=validateKhrGlb(new Uint8Array(bytes))
   if(!v.valid)throw Error(JSON.stringify(v.issues).slice(0,220))
   const g=JSON.parse(bytes.subarray(20,20+bytes.readUInt32LE(12)))
   if(!g.meshes?.some(m=>m.primitives.some(p=>g.accessors[p.attributes.POSITION]?.count>0)))throw Error('No geometry')
   row.glb=createHash('sha256').update(bytes).digest('hex')+'.glb'
   row.size=bytes.length
   const dst=path.join(root,'glb',row.glb)
   if(!fs.existsSync(dst))fs.writeFileSync(dst,bytes)
  }catch(e){row.error=String(e).slice(0,250);delete row.glb}
  fs.writeSync(out,JSON.stringify(row)+'\n')
 }
}
fs.closeSync(out)
