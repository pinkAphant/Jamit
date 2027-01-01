import fs from 'node:fs'
import {createInterface} from 'node:readline'
import {isDeepStrictEqual} from 'node:util'
import {compileCadDocument} from '../../khr3/packages/cad/dist/index.js'
import {validateKhrGlb} from '../../khr3/packages/core/dist/glb.js'
import {disposeSceneResources} from '../../khr3/packages/core/dist/bundle.js'

for await (const line of createInterface({input:process.stdin})) {
  let compiled
  const result = {compiled:false, glb:false}
  try {
    const {doc,file} = JSON.parse(line)
    const original = structuredClone(doc)
    compiled = compileCadDocument(doc)
    result.compiled = true
    const bytes = Buffer.from(await compiled.toGlb())
    const check = validateKhrGlb(new Uint8Array(bytes))
    if (!check.valid) throw Error(JSON.stringify(check.issues).slice(0,300))
    const gltf = JSON.parse(bytes.subarray(20,20+bytes.readUInt32LE(12)))
    const record = gltf.scenes[gltf.scene??0].extras.khrCad
    if (!isDeepStrictEqual(original,record.document)) throw Error('Unequal GLB CAD round trip')
    if (!gltf.meshes?.length) throw Error('No meshes')
    fs.writeFileSync(file,bytes)
    result.glb = true
  } catch (err) { result.error = String(err).slice(0,300) }
  finally { if (compiled) disposeSceneResources(compiled.scene) }
  console.log(JSON.stringify(result))
}
