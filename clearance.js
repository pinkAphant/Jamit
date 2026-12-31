import {OBB} from 'three/addons/math/OBB.js'
import {move} from './motion.js'

// Evaluate the exported hierarchy at authored scale before viewer normalization.
export function clearance(model,joints){
 const meshes=[]
 model.traverse(o=>{
  if(!o.isMesh)return
  o.geometry.computeBoundingBox()
  meshes.push(o)
 })
 const bounds=o=>{
  const b=new OBB().fromBox3(o.geometry.boundingBox)
  const center=b.center.clone().applyMatrix4(o.matrixWorld)
  b.applyMatrix4(o.matrixWorld)
  b.center.copy(center)
  b.halfSize.subScalar(.00005).max({x:0,y:0,z:0})
  return b
 }
 const result=[]
 const end=performance.now()+250
 for(const j of joints){
  const moving=new Set()
  j.pivot.traverse(o=>{if(o.isMesh)moving.add(o)})
  model.updateMatrixWorld(true)
  const fixed=meshes.filter(o=>!moving.has(o)).map(o=>[o,bounds(o)])
  const hits=new Map()
  const row={part:j.pivot.name,unit:j.angular?'rad':'m',samples:0,possibleIntersections:[]}
  result.push(row)
  try{
   for(let i=0;i<=32;i++){
    const value=j.closed+(j.amount-j.closed)*i/32
    move(j,value)
    j.pivot.updateMatrixWorld(true)
    for(const o of moving){
     if(performance.now()>end)return {partial:true,result}
     const a=bounds(o)
     for(const [target,b] of fixed){
      if(!a.intersectsOBB(b))continue
      const key=o.id+'-'+target.id
      if(!hits.has(key)){
       const hit={parts:[o.name,target.name],first:value}
       hits.set(key,hit)
       row.possibleIntersections.push(hit)
      }
      hits.get(key).last=value
     }
    }
    row.samples++
   }
  }finally{
   move(j,j.closed)
   model.updateMatrixWorld(true)
  }
 }
 return {method:'Oriented bounds, one joint at a time from closed to preview limit. Curved parts may overreport.',result}
}
