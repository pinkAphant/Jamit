import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {Vector3} from 'three'
import {bind,move} from './motion.js'
import assert from 'node:assert/strict'
for(const [prompt,count] of [['cabinet',2],['make a blue pickup truck',4],['makke me red baln',0],['pink sofa',0]]){
 const response=await fetch('http://127.0.0.1:8766/make?q='+encodeURIComponent(prompt))
 assert(response.ok)
 const g=await new GLTFLoader().parseAsync(await response.arrayBuffer(),'')
 let nodes=[]
 g.scene.traverse(o=>{let i=g.parser.associations.get(o)?.nodes;if(i!=null)nodes[i]=o})
 const joints=bind(g,nodes)
 assert.equal(joints.length,count)
 for(const j of joints){
  const obj=j.pivot.children[0].children[0]
  const pos=()=>obj.localToWorld(new Vector3().fromBufferAttribute(obj.geometry.attributes.position,0))
  const start=pos()
  move(j,j.amount)
  assert(start.distanceTo(pos())>.001)
  if(prompt==='cabinet')assert(obj.getWorldPosition(new Vector3()).z>1.2)
  move(j,0)
  assert(start.distanceTo(pos())<1e-6)
 }
 console.log(prompt,g.scene.userData.khrCad.document.name,count,'passed')
}
