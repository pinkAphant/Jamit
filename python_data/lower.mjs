import fs from 'node:fs'
import {lowerKolmoRecipe,parseKolmoRecipe} from '../../khr3-dataset/src/kolmo_v1.mjs'
for(const split of ['train','valid']){
 const stream=fs.createWriteStream(split+'.input.jsonl')
 for(const line of fs.readFileSync('../../khr3-dataset/data_kolmo_v1/'+split+'.jsonl','utf8').trim().split('\n')){
 const {id,baseAssetId,source,domain,messages,completionFormat}=JSON.parse(line)
 const s=messages.at(-1).content.trim().replace(/^```[^\n]*\n/,'').replace(/```$/,'').trim()
 let record={id,baseAssetId,source,domain,completionFormat,prompt:messages.at(-2).content}
 try{record.document=completionFormat==='khr-cad-json'?JSON.parse(s):lowerKolmoRecipe(parseKolmoRecipe(s))}
 catch(e){record.error=e.message}
 stream.write(JSON.stringify(record)+'\n')
 }
 stream.end()
}
