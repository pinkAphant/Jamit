import './engine.mjs'
import fs from 'node:fs'
const {C12LayoutSchema}=await import('../../Kolmo/src/authoring/index.ts')
const {WorldRecipeSchema}=await import('../../Kolmo/src/worldRecipe.ts')
const {createWorldEdits}=await import('../../Kolmo/src/worldEdits.ts')
const c=await import('@khr3/c12')
let rows=[]
function add(task,group,prompt,target){rows.push({task,group,prompt,target})}
for(let w=1;w<=5;w++)for(let l=1;l<=5;l++)for(let yaw of [0,3,6,9]){
 const index=c.createPlacementIndex(),modules=[]
 for(let x=0;x<w;x++)for(let z=0;z<l;z++){
  const pose=c.latticePose(x*12,z*12,yaw),id='f'+x+'_'+z,kind='FoundationSquare'
  if(!c.placePiece(index,{id,kind,pose}).ok)throw Error(id)
  modules.push({instanceId:id,kind,position:[x*3,0,z*3],yawStep:yaw})
 }
 add('c12',w+'x'+l,'Lay a '+w+' by '+l+' rectangle of 3 m square foundations from the origin in positive X and Z. Set each yaw to '+yaw*30+' degrees.',C12LayoutSchema.parse({schema:'kolmo.c12-layout',schemaVersion:1,modules}))
}
for(let yaw=0;yaw<12;yaw++){
 const index=c.createPlacementIndex(),modules=[],kind='FoundationTriangle'
 let pose=c.latticePose(0,0,yaw)
 for(let i=0;i<6;i++){
  const id='t'+i
  if(!c.placePiece(index,{id,kind,pose}).ok)throw Error(id)
  modules.push({instanceId:id,kind,position:[pose.pos.x,pose.pos.y,pose.pos.z].map(c.toFloat),yawStep:pose.yaw})
  const edge=c.worldSockets(kind,pose).filter(s=>s.kind==='edge')[1]
  const next=c.previewPlacement(index,kind,edge,2)
  if(i===5){if(next.ok)throw Error('ring failed to close')}else if(!next.ok)throw Error(next.reason)
  pose=next.pose
 }
 add('c12','ring','Snap six triangular foundations into a ring from the origin. Start yaw '+yaw*30+' degrees. Join edge 1 to edge 2.',C12LayoutSchema.parse({schema:'kolmo.c12-layout',schemaVersion:1,modules}))
}
for(let i=0;i<128;i++){
 const s={seed:300+i,layout:i%2?'coastal':'highway',islandDiameterM:1800+100*(i%23),coastAxis:i%3?'x':'z',coastWidthM:12+i%55,channelM:300+10*(i%54),zoning:i%4?['wild','town','suburb']:['village','wild','wild']}
 add('world',String(i),'Author a '+s.layout+' world with seed '+s.seed+', '+s.islandDiameterM+' m island, '+s.channelM+' m channel, coast axis '+s.coastAxis+', width '+s.coastWidthM+' m. Zone sequence '+s.zoning.join(', ')+'.',WorldRecipeSchema.parse(s))
 const stroke={mode:'add',radius:2+i%19,value:(i%2?1:-1)*(1+i%7),x:i-64,z:32-i}
 const world=createWorldEdits('lab')
 world.sculpt(stroke)
 const tile={id:'sample',position:[stroke.x,0,stroke.z],size:[16,16],segments:2,heights:new Float32Array(9)}
 if(world.heights(tile)[4]!==stroke.value)throw Error('center')
 world.undoTerrain();if(world.heights(tile)[4]!==0)throw Error('undo')
 world.redoTerrain();if(world.heights(tile)[4]!==stroke.value)throw Error('redo')
 add('sculpt',String(i),'Apply a terrain brush at x='+stroke.x+' z='+stroke.z+' with a '+stroke.radius+' m radius. Change center height by '+stroke.value+' m.',stroke)
}
fs.writeFileSync('authoring.json',JSON.stringify(rows))
console.log(rows.length)
