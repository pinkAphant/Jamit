import * as C from 'cannon-es'
import * as T from 'three'

export function pile(root) {
 const world = new C.World({gravity: new C.Vec3(0, -12, 0), allowSleep: true})
 const actors = new Map()
 world.defaultContactMaterial.friction = .55
 world.defaultContactMaterial.restitution = .12

 function add(x, y, z, shape, mass = 0) {
  const body = new C.Body({mass, shape, position: new C.Vec3(x, y, z), angularDamping: .5})
  world.addBody(body)
  return body
 }

 add(0, -.1, 0, new C.Box(new C.Vec3(5, .1, 5)))
 for (const direction of [-1, 1]) {
  add(direction * 2.5, 2, 0, new C.Box(new C.Vec3(.1, 5, 3)))
  add(0, 2, direction * 1.7, new C.Box(new C.Vec3(3, 5, .1)))
 }

 function remove(item) {
  const actor = actors.get(item)
  if (!actor) return
  world.removeBody(actor.body)
  root.add(item.model)
  root.remove(actor.holder)
  actors.delete(item)
 }

 let last = performance.now()
 return {
  insert(item) {
   const {model, sz, center} = item
   const scale = 1.6 / Math.max(...sz.toArray())
   const size = sz.clone().multiplyScalar(scale)
   const shape = new C.Box(new C.Vec3(...size.toArray().map(value => Math.max(.015, value / 2))))
   const holder = new T.Group()
   root.add(holder)
   holder.add(model)
   model.scale.setScalar(scale)
   model.rotation.set(0, 0, 0)
   model.position.copy(center).multiplyScalar(-scale)
   const x = [0, -.9, .9][actors.size % 3]
   const z = actors.size % 2 ? -.45 : .45
   const body = add(x, 2.3 + size.y / 2, z, shape, 1)
   body.angularVelocity.set(.18, .4, -.25)
   holder.position.copy(body.position)
   actors.set(item, {body, holder})
   return holder.getWorldPosition(new T.Vector3())
  },
  remove,
  tick() {
   const now = performance.now()
   world.step(1 / 60, Math.min((now - last) / 1000, .06), 4)
   last = now
   for (const {holder, body} of actors.values()) {
    holder.position.copy(body.position)
    holder.quaternion.copy(body.quaternion)
   }
  },
  dispose() {
   for (const item of actors.keys()) remove(item)
  },
 }
}
