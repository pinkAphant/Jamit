"""Native OpenGL viewport for the Qt desktop application."""
from dataclasses import dataclass, field
import math

import moderngl
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from desktop_scene import Scene


@dataclass
class Creation:
    scene: Scene
    buffers: list = field(default_factory=list)

    def placement(self):
        size = self.scene.high - self.scene.low
        scale = 3.6 / max(float(size.max()), 1e-6)
        center = (self.scene.low + self.scene.high) * .5
        center[1] = self.scene.low[1]
        transform = np.eye(4) * scale
        transform[3, 3] = 1
        transform[:3, 3] = -center * scale
        return transform, size[1] * scale


class Viewport(QOpenGLWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 360)
        self.creations = []
        self.piling = False
        self.retired = []
        self.drag = None
        self.reset()
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self.animate)

    def reset(self):
        self.yaw, self.pitch, self.zoom = -.52, .34, 1.
        self.update()

    def set_pile(self, enabled):
        self.piling = enabled
        if not enabled:
            self.retired.extend(self.creations[:-1])
            self.creations = self.creations[-1:]
        self.update()

    def add(self, scene):
        if not self.piling:
            self.retired.extend(self.creations)
            self.creations.clear()
            self.timer.stop()
        self.creations.append(Creation(scene))
        self.update()

    def placements(self):
        height = 0.
        for item in self.creations:
            transform, size = item.placement()
            transform[1, 3] += height
            yield item, transform
            height += size

    def toggle_joints(self):
        joints = [joint for item in self.creations for joint in item.scene.joints.values()]
        opened = not any(joint.active for joint in joints)
        for joint in joints:
            joint.active = opened
        self.timer.start()

    def animate(self):
        moving = False
        for item in self.creations:
            for joint in item.scene.joints.values():
                target = joint.opened if joint.active else joint.closed
                delta = target - joint.value
                if abs(delta) > 1e-5:
                    joint.value += delta * .18
                    moving = True
                else:
                    joint.value = target
        if not moving:
            self.timer.stop()
        self.update()

    def initializeGL(self):
        self.ctx = moderngl.create_context(require=330)
        self.program = self.ctx.program(
            vertex_shader="""#version 330
                uniform mat4 view_projection, model;
                in vec3 position;
                in vec3 normal;
                out vec3 surface_normal;
                void main() {
                    surface_normal = mat3(model) * normal;
                    gl_Position = view_projection * model * vec4(position, 1.0);
                }""",
            fragment_shader="""#version 330
                uniform vec4 color;
                in vec3 surface_normal;
                out vec4 fragment;
                void main() {
                    vec3 n = normalize(surface_normal);
                    float light = 0.43 + 0.57 * max(0.0, dot(n, normalize(vec3(-3, 5, 4))));
                    fragment = vec4(pow(max(color.rgb * light, vec3(0)), vec3(1.0/2.2)), color.a);
                }""",
        )
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.background = self.ctx.program(
            vertex_shader="""#version 330
                void main() {
                    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
                    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
                }""",
            fragment_shader="""#version 330
                uniform vec2 size;
                uniform float pixel_ratio;
                uniform vec3 shadow;
                out vec4 fragment;
                void main() {
                    vec2 p = gl_FragCoord.xy / pixel_ratio;
                    vec2 uv = p / size;
                    float edge = smoothstep(0.04, 0.75, length(uv - vec2(.48, .58)));
                    vec3 paper = mix(vec3(1.,.996,.98), vec3(.945,.933,.984), edge);
                    vec2 cell = mod(p - size * .5 + 11., 22.) - 11.;
                    float dotAlpha = 1. - smoothstep(.55, 1.35, length(cell));
                    paper = mix(paper, vec3(.77,.75,.84), .43 * dotAlpha);
                    if (shadow.z > 0.) {
                        vec2 d = (p - shadow.xy) / (shadow.z * vec2(1., .21));
                        paper *= 1. - .16 * exp(-2.4 * dot(d,d));
                    }
                    fragment = vec4(paper, 1.);
                }""",
        )
        self.paper = self.ctx.vertex_array(self.background, [])

    def draw_background(self, projection):
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.background['size'].value = (self.width(), self.height())
        self.background['pixel_ratio'].value = self.devicePixelRatioF()
        foot = projection @ [0, 0, 0, 1]
        radius = 0.
        if self.creations and self.pitch > 0:
            item = self.creations[0]
            span = item.scene.high - item.scene.low
            radius = max(span[0], span[2]) * item.placement()[0][0, 0] * self.height() * projection[1, 1] * .32
        self.background['shadow'].value = ((1 + foot[0]) * self.width() / 2,
                                           (1 + foot[1]) * self.height() / 2, radius)
        self.paper.render(vertices=3)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def buffer(self, vertices):
        buffer = self.ctx.buffer(vertices.tobytes())
        return buffer, self.ctx.vertex_array(self.program, [(buffer, '3f 3f', 'position', 'normal')])

    def view_projection(self):
        height = sum(item.placement()[1] for item in self.creations)
        direction = np.array([math.sin(self.yaw) * math.cos(self.pitch), math.sin(self.pitch),
                              math.cos(self.yaw) * math.cos(self.pitch)])
        right = np.cross([0, 1, 0], direction)
        right /= np.linalg.norm(right)
        view = np.eye(4)
        view[:3, :3] = [right, np.cross(direction, right), direction]
        view[:3, 3] = -view[:3, :3] @ ([0, height * .5, 0] + 15 * direction)
        aspect = max(self.width(), 1) / max(self.height(), 1)
        available = max(160, self.height() - 166)
        half = max(2.55 / aspect, max(2.32, height * .65) * self.height() / available) / self.zoom
        projection = np.diag([1 / (aspect * half), 1 / half, -1 / 40., 1.])
        projection[1, 3] = 74 / self.height()
        return projection @ view

    def draw(self, drawable, transform, color):
        self.program['model'].write(transform.T.astype('f4').tobytes())
        self.program['color'].value = color
        drawable[1].render(moderngl.TRIANGLES)

    def paintGL(self):
        # Qt renders into its own framebuffer, which can change on resize.
        target = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
        target.use()
        target.clear()
        projection = self.view_projection()
        self.draw_background(projection)
        self.program['view_projection'].write(projection.T.astype('f4').tobytes())
        for item in self.retired:
            for buffer, vao in item.buffers:
                vao.release()
                buffer.release()
        self.retired.clear()
        transparent = []
        for item, placement in self.placements():
            if not item.buffers:
                item.buffers = [self.buffer(mesh.vertices) for mesh in item.scene.meshes]
            transforms = item.scene.transforms()
            for mesh, drawable in zip(item.scene.meshes, item.buffers):
                args = drawable, placement @ transforms[mesh.body], mesh.color
                if mesh.color[3] < 1:
                    transparent.append(args)
                else:
                    self.draw(*args)
        self.ctx.depth_mask = False
        for args in transparent:
            self.draw(*args)
        self.ctx.depth_mask = True

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag = self.start = event.position()

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            delta = event.position() - self.drag
            self.yaw -= delta.x() * .009
            self.pitch = min(1.48, max(-1.48, self.pitch + delta.y() * .009))
            self.drag = event.position()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.drag is not None and event.button() == Qt.MouseButton.LeftButton:
            if (event.position() - self.start).manhattanLength() < 5:
                self.pick(event.position())
            self.drag = None

    def wheelEvent(self, event):
        self.zoom_by(1.15 ** (event.angleDelta().y() / 120))

    def zoom_by(self, factor):
        self.zoom = min(5, max(.25, self.zoom * factor))
        self.update()

    def pick(self, point):
        x, y = 2 * point.x() / self.width() - 1, 1 - 2 * point.y() / self.height()
        inverse = np.linalg.inv(self.view_projection())
        start, end = (inverse @ [x, y, z, 1] for z in (-1, 1))
        nearest, selected = float('inf'), None
        for item, placement in self.placements():
            transforms = item.scene.transforms()
            for mesh in item.scene.meshes:
                local = np.linalg.inv(placement @ transforms[mesh.body])
                origin = (local @ start)[:3]
                ray = (local @ (end - start))[:3]
                ray = np.where(abs(ray) < 1e-12, 1e-12, ray)
                first = (mesh.low - origin) / ray
                last = (mesh.high - origin) / ray
                enter, leave = np.minimum(first, last).max(), np.maximum(first, last).min()
                if 0 <= enter <= leave and enter < nearest:
                    nearest, selected = enter, item.scene.joints.get(mesh.body)
        if selected:
            selected.active = not selected.active
            self.timer.start()
