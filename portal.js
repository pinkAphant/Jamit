import * as T from 'three'

export function makePortal(scene) {
 const group = new T.Group()
 const material = new T.ShaderMaterial({
  side: T.DoubleSide,
  uniforms: {time: {value: 0}, strength: {value: 0}},
  vertexShader: `
   varying vec2 p;
   void main() {
    p = position.xy;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
   }`,
  fragmentShader: `
   varying vec2 p;
   uniform float time;
   uniform float strength;
   void main() {
    float r = length(p) / 1.55;
    float a = atan(p.y, p.x);
    float ring = pow(.5 + .5 * sin(37. * r - 7. * time + 1.7 * sin(3. * a + time)), 5.);
    float edge = exp(-560. * (r - .9) * (r - .9));
    vec3 color = mix(vec3(.075, .025, .26), vec3(.69, .23, .97), ring * .74 + edge * .20);
    color += edge * vec3(.46, .33, .52);
    gl_FragColor = vec4(color * (.78 + .22 * strength), 1.);
   }`,
 })
 const surface = new T.Mesh(new T.CircleGeometry(1.55, 96), material)
 surface.rotation.x = -Math.PI / 2
 group.add(surface)

 const geometry = new T.BufferGeometry()
 const points = new Float32Array(48 * 3)
 geometry.setAttribute('position', new T.BufferAttribute(points, 3))
 const sparks = new T.Points(geometry, new T.PointsMaterial({
  color: 0xe1a2ff, size: .046, transparent: true, depthWrite: false,
 }))
 sparks.frustumCulled = false
 group.add(sparks)
 const light = new T.PointLight(0xb95bff, 0, 3)
 light.position.y = .15
 group.add(light)
 group.visible = false
 scene.add(group)
 return {
  update(now, y, strength, x = 0, z = 0) {
   group.visible = strength > 0
   if (!group.visible) return
   group.position.set(x, y, z)
   const t = now / 1000
   material.uniforms.time.value = t
   material.uniforms.strength.value = strength
   surface.scale.setScalar(.14 + .86 * strength)
   light.intensity = strength * 3.2
   sparks.material.opacity = strength * .82
   for (let i = 0; i < points.length / 3; i++) {
    const age = (t * .72 + i * .618) % 1
    const angle = i * 2.4 + age * 1.8
    const radius = strength * (1.32 - .5 * age)
    points.set([radius * Math.cos(angle), .04 + .83 * age * strength, radius * Math.sin(angle)], i * 3)
   }
   geometry.attributes.position.needsUpdate = true
  },
 }
}
