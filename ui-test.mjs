import {JSDOM} from 'jsdom'
import fs from 'node:fs'
import {build} from 'esbuild'
import assert from 'node:assert/strict'
const {window}=new JSDOM(fs.readFileSync('index.html','utf8'),{url:'http://127.0.0.1:8766/'})
const {document}=window
const $=s=>document.querySelector(s)
Object.assign($("#picker"),{showModal(){this.open=true},close(){this.open=false}})
const network=globalThis.fetch
let sent
Object.assign(globalThis,{window,document,innerWidth:1200,innerHeight:850,devicePixelRatio:1,onresize:null,
 fetch:(url,options)=>{
 if(url==='/models')return Promise.resolve(Response.json([{id:'accounts/fireworks/models/glm-5p3-flash',chat:true}]))
 if(url==='/generate'){
 sent=JSON.parse(options.body)
 return network(new URL('/make?q=cabinet',window.location))
 }
 return network(new URL(url,window.location),options)
 }})
const code=fs.readFileSync('viewer.js','utf8').replace('new T.WebGLRenderer({antialias:true,alpha:true})',`({domElement:document.createElement('canvas'),shadowMap:{},setSize(){},setPixelRatio(){},setAnimationLoop(f){globalThis.frame=f},render(){}})`)
const out=await build({stdin:{contents:code,resolveDir:process.cwd()},write:false,bundle:true})
eval(out.outputFiles[0].text)
async function ready(){
 for(let i=0;i<500&&$('footer form button').disabled;i++)await new Promise(r=>setTimeout(r,15))
 assert.equal($('#status').textContent,'')
 globalThis.frame()
}
await ready()
assert.equal($('#picker').open,true)
$('#cancel').click()
assert.match($('#title').textContent,/cabinet/)
$('#doors').click()
$('#pile').click()
for(let i=0;i<30;i++)globalThis.frame()
assert.match($('#info').textContent,/1 creations/)
$('nav button').click()
await ready()
assert.match($('#info').textContent,/2 creations/)
$('#pile').click();globalThis.frame()
await $('#model').onclick()
assert($('#choices button'))
$('#choices button').click()
$('#prompt').value='wooden toy chest'
$('footer form button').click()
await ready()
assert(sent.model.includes('glm-5p3-flash'))
assert.equal(sent.prompt,'wooden toy chest')
console.log('Picker, simulated submission, pile and local model load passed')
