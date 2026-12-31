import * as T from 'three'

export function bind(g, nodes) {
 const key = 'KHR_physics_rigid_bodies'
 const json = g.parser.json
 const definitions = json.extensions?.[key]?.physicsJoints || []
 const links = []
 json.nodes.forEach((node, i) => {
  const link = node.extensions?.[key]?.joint
  const definition = definitions[link?.joint]
  if (!definition || !nodes[i] || !nodes[link.connectedNode]?.parent) return
  links.push({pivot: nodes[i], part: nodes[link.connectedNode].parent, definition})
 })
 const joints = []
 for (const {pivot, part, definition} of links) {
  pivot.attach(part)
  const limits = definition.limits || []
  const limit = limits.find(l => l.max > l.min)
  const lockedAngular = limits.flatMap(l => l.angularAxes || [])
  const lockedLinear = limits.flatMap(l => l.linearAxes || [])
  if (!limit && lockedAngular.length === 3 && lockedLinear.length === 3) continue
  const angular = limit ? !!limit.angularAxes : lockedAngular.length < 3
  const index = limit ? (limit.angularAxes || limit.linearAxes)[0] :
   [0, 1, 2].find(i => !(angular ? lockedAngular : lockedLinear).includes(i))
  if (index == null) continue
  const closed = limit ? T.MathUtils.clamp(0, limit.min, limit.max) : 0
  const amount = limit ? (Math.abs(limit.min - closed) > Math.abs(limit.max - closed) ? limit.min : limit.max) :
   (angular ? Math.PI / 5 : .15)
  const joint = {
   pivot, axis: new T.Vector3().setComponent(index, 1), rotation: pivot.quaternion.clone(),
   position: pivot.position.clone(), angular, amount, closed, value: closed, want: false,
  }
  move(joint, closed)
  joints.push(joint)
 }
 return joints
}

export function move(joint, value) {
 joint.value = value
 const {pivot, rotation, position, axis} = joint
 if (joint.angular) pivot.quaternion.copy(rotation).multiply(new T.Quaternion().setFromAxisAngle(axis, value))
 else pivot.position.copy(position).addScaledVector(axis.clone().applyQuaternion(rotation), value)
}
