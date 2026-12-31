"""Native OpenGL viewport for the Qt desktop application."""
from dataclasses import dataclass, field
import math
import time

import moderngl
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from desktop_scene import Scene


@dataclass
class Creation:
    scene: Scene
    added: float = field(default_factory=time.monotonic)
    buffers: list = field(default_factory=list)

    def placement(self, height, piling):
        size = self.scene.high - self.scene.low
        scale = (1.7 if piling else 3.6) / max(float(size.max()), 1e-6)
        center = (self.scene.low + self.scene.high) * .5
        center[1] = self.scene.low[1]
        transform = np.eye(4) * scale
        transform[3, 3] = 1
        transform[:3, 3] = -center * scale
        elapsed = min(1, (time.monotonic() - self.added) / .6)
        transform[1, 3] += height + (1 - elapsed**2) * .9
        return transform, height + size[1] * scale


class Viewport(QOpenGLWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 360)
        self.creations = []
        self.retired = []
        self.piling = False
        self.drag = None
        self.reset()
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self.animate)
        self.timer.start()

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
        self.creations.append(Creation(scene))
        self.update()

    def toggle_joints(self):
        joints = [joint for item in self.creations for joint in item.scene.joints.values()]
        opened = not any(joint.active for joint in joints)
        for joint in joints:
            joint.active = opened

    def animate(self):
        for item in self.creations:
            for joint in item.scene.joints.values():
                target = joint.opened if joint.active else joint.closed
                joint.value += (target - joint.value) * .18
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
        self.floor = self.upload([(-12, -.004, -12), (12, -.004, -12), (12, -.004, 12),
                                  (-12, -.004, -12), (12, -.004, 12), (-12, -.004, 12)])
        self.rings = []
        angles = np.linspace(0, math.tau, 97)
        for i in range(14):
            inner, outer = i * .10, (i + 1) * .10
            vertices = []
            for a, b in zip(angles[:-1], angles[1:]):
                def point(radius, angle):
                    return radius * math.cos(angle), 0., radius * math.sin(angle)
                p, q, r, s = point(inner, a), point(outer, a), point(outer, b), point(inner, b)
                vertices.extend((p, q, r, p, r, s))
            self.rings.append(self.upload(vertices))

    def upload(self, points):
        vertices = np.column_stack((points, np.tile((0, 1, 0), (len(points), 1))))
        return self.buffer(vertices.astype('f4'))

    def buffer(self, vertices):
        buffer = self.ctx.buffer(vertices.tobytes())
        return buffer, self.ctx.vertex_array(self.program, [(buffer, '3f 3f', 'position', 'normal')])

    def view_projection(self):
        height = 0.
        for item in self.creations:
            _, height = item.placement(height, self.piling)
        direction = np.array([math.sin(self.yaw) * math.cos(self.pitch), math.sin(self.pitch),
                              math.cos(self.yaw) * math.cos(self.pitch)])
        right = np.cross([0, 1, 0], direction)
        right /= np.linalg.norm(right)
        view = np.eye(4)
        view[:3, :3] = [right, np.cross(direction, right), direction]
        view[:3, 3] = -view[:3, :3] @ ([0, height * .5, 0] + 15 * direction)
        aspect = max(self.width(), 1) / max(self.height(), 1)
        half = max(2.55 / min(1, aspect), height * .65) / self.zoom
        projection = np.diag([1 / (aspect * half), 1 / half, -1 / 40., 1.])
        return projection @ view

    def draw(self, drawable, transform, color):
        self.program['model'].write(transform.T.astype('f4').tobytes())
        self.program['color'].value = color
        drawable[1].render(moderngl.TRIANGLES)

    def paintGL(self):
        # Qt renders into its own framebuffer, which can change on resize.
        target = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
        target.use()
        target.clear(.91, .90, .95, 1.)
        self.program['view_projection'].write(self.view_projection().T.astype('f4').tobytes())
        self.draw(self.floor, np.eye(4), (.77, .73, .85, 1.))
        now = time.monotonic()
        for index, ring in enumerate(self.rings):
            glow = .5 + .5 * math.sin(index * 1.6 - now * 5)
            self.draw(ring, np.eye(4), (.10 + .25 * glow, .02 + .08 * glow, .36 + .36 * glow, 1.))
        for item in self.retired:
            for buffer, vao in item.buffers:
                vao.release()
                buffer.release()
        self.retired.clear()
        height = 0.
        transparent = []
        for item in self.creations:
            if not item.buffers:
                item.buffers = [self.buffer(mesh.vertices) for mesh in item.scene.meshes]
            placement, height = item.placement(height, self.piling)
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
        self.zoom = min(5, max(.25, self.zoom * 1.15 ** (event.angleDelta().y() / 120)))
        self.update()

    def pick(self, point):
        x, y = 2 * point.x() / self.width() - 1, 1 - 2 * point.y() / self.height()
        inverse = np.linalg.inv(self.view_projection())
        start, end = (inverse @ [x, y, z, 1] for z in (-1, 1))
        height, nearest, selected = 0., float('inf'), None
        for item in self.creations:
            placement, height = item.placement(height, self.piling)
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
