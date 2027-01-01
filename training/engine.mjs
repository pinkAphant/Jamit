import {registerHooks} from 'node:module'
import ts from '../../Kolmo/node_modules/typescript/lib/typescript.js'
import fs from 'node:fs'
registerHooks({
 resolve(s,c,n){
 if(s==='three'||s.startsWith('three/'))return n(s,{...c,parentURL:'file:///D:/Kolmo/src/index.ts'})
 if(s.startsWith('@khr3/')){
 const [,pkg,...rest]=s.split('/'),root='D:/khr3/packages/'+pkg+'/'
 const ex=JSON.parse(fs.readFileSync(root+'package.json')).exports[rest.length?'./'+rest.join('/'):'.']
 if(ex)return n('file:///'+root+(ex.import||ex.default||ex),c)
 }
 return n(s,c)},
 load(u,c,n){
 if(u.endsWith('.json'))return n(u,{...c,importAttributes:{type:'json'}})
 if(u.startsWith('file:///D:/Kolmo/src/')&&u.endsWith('.ts'))return {shortCircuit:true,format:'module',source:ts.transpileModule(fs.readFileSync(new URL(u),'utf8'),{compilerOptions:{target:99,module:99}}).outputText}
 return n(u,c)}
})
export const {ARCHETYPE_CATALOG:catalog}=await import('../../Kolmo/src/archetypes.ts')
export const {WORKSTATIONS:stations}=await import('../../Kolmo/src/workstation.ts')
export const {dimensions}=await import('../../Kolmo/src/workshopDimensions.ts')
export const {compileAssetRecipe,exportAssetGlb}=await import('../../Kolmo/src/assetRecipe.ts')
export const {validateKhrGlb}=await import('@khr3/core/glb')
