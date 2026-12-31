"""Read Jamit's render meshes and joint frames from KHR3 GLB exports."""
from dataclasses import dataclass
import math

import numpy as np

from assembly import chunks, matrix, COMPONENTS


@dataclass
class Mesh:
    body: int
    vertices: np.ndarray
    color: tuple
    low: np.ndarray
    high: np.ndarray


@dataclass
class Joint:
    body: int
    parent: int | None
    frame: np.ndarray
    axis: int
    angular: bool
    closed: float
    opened: float
    value: float
    active: bool = False

    def transform(self):
        local = np.eye(4)
        if self.angular:
            first, second = (self.axis + 1) % 3, (self.axis + 2) % 3
            c, s = math.cos(self.value), math.sin(self.value)
            local[first, first] = local[second, second] = c
            local[first, second], local[second, first] = -s, s
        else:
            local[self.axis, 3] = self.value
        return self.frame @ local @ np.linalg.inv(self.frame)


class Scene:
    def __init__(self, data):
        self.data = data
        asset, binary = chunks(data)
        scene = asset['scenes'][asset.get('scene', 0)]
        self.extras = scene['extras']
        self.document = self.extras['khrCad']['document']
        body_specs = {body['id']: body for body in self.document['bodies']}
        self.meshes = []
        self.joints = {}
        nodes = asset['nodes']
        frames, owners, body_nodes = {}, {}, {}

        def read(index, width):
            accessor = asset['accessors'][index]
            view = asset['bufferViews'][accessor['bufferView']]
            dtype = np.dtype(COMPONENTS[accessor['componentType']])
            return np.ndarray(
                (accessor['count'], width), dtype, buffer=binary,
                offset=8 + view.get('byteOffset', 0) + accessor.get('byteOffset', 0),
                strides=(view.get('byteStride', width * dtype.itemsize), dtype.itemsize),
            )

        def visit(index, parent, owner=None):
            node = nodes[index]
            if node.get('extras', {}).get('khrColliderOnly'):
                return
            frame = parent @ matrix(node)
            name = node.get('name')
            if name in body_specs and owner is None:
                owner = index
                body_nodes[name] = index
            frames[index], owners[index] = frame, owner
            if 'mesh' in node:
                for primitive in asset['meshes'][node['mesh']]['primitives']:
                    attributes = primitive['attributes']
                    points = read(attributes['POSITION'], 3) @ frame[:3, :3].T + frame[:3, 3]
                    indices = (read(primitive['indices'], 1).ravel() if 'indices' in primitive
                               else np.arange(len(points)))
                    if 'NORMAL' in attributes:
                        normals = read(attributes['NORMAL'], 3) @ np.linalg.pinv(frame[:3, :3])
                        normals = normals[indices]
                    else:
                        triangles = points[indices].reshape(-1, 3, 3)
                        normals = np.repeat(np.cross(triangles[:, 1] - triangles[:, 0],
                                                     triangles[:, 2] - triangles[:, 0]), 3, axis=0)
                    vertices = np.column_stack((points[indices], normals)).astype('f4')
                    material = asset['materials'][primitive['material']] if 'material' in primitive else {}
                    color = material.get('pbrMetallicRoughness', {}).get('baseColorFactor', [.7, .7, .7, 1])
                    self.meshes.append(Mesh(owner, vertices, tuple(color), points.min(0), points.max(0)))
            for child in node.get('children', ()):
                visit(child, frame, owner)

        for index in scene['nodes']:
            visit(index, np.eye(4))
        if not self.meshes:
            raise ValueError('The build contains no visible meshes.')
        self.low = np.min([mesh.low for mesh in self.meshes], axis=0)
        self.high = np.max([mesh.high for mesh in self.meshes], axis=0)

        key = 'KHR_physics_rigid_bodies'
        definitions = asset.get('extensions', {}).get(key, {}).get('physicsJoints', ())
        for index, frame in frames.items():
            link = nodes[index].get('extensions', {}).get(key, {}).get('joint')
            if not link:
                continue
            body = owners.get(link['connectedNode'])
            if body is None:
                # The connected node can be an anchor beneath a collision-only node.
                body = next((candidate for name, candidate in body_nodes.items()
                             if link['connectedNode'] in nodes[candidate].get('children', ())), None)
            if body is None:
                continue
            spec = body_specs[nodes[body]['name']].get('joint', {})
            if spec.get('kind') == 'fixed':
                continue
            limits = definitions[link['joint']].get('limits', ())
            limit = next((item for item in limits if item['max'] > item['min']), None)
            angular = spec.get('kind') != 'prismatic'
            axis_key = 'angularAxes' if angular else 'linearAxes'
            if limit:
                axis = limit[axis_key][0]
                closed = min(max(0, limit['min']), limit['max'])
                opened = max((limit['min'], limit['max']), key=lambda x: abs(x - closed))
            else:
                locked = {axis for item in limits for axis in item.get(axis_key, ())}
                axis = next((axis for axis in range(3) if axis not in locked), 0)
                closed, opened = 0, math.pi / 5 if angular else .15
            self.joints[body] = Joint(body, body_nodes.get(spec.get('parent')), frame, axis,
                                      angular, closed, opened, closed)
        self.parents = {index: body_nodes.get(body_specs[name].get('joint', {}).get('parent'))
                        for name, index in body_nodes.items()}

    def transforms(self):
        result = {None: np.eye(4)}

        def transform(body):
            if body not in result:
                parent = transform(self.parents.get(body))
                joint = self.joints.get(body)
                result[body] = parent @ joint.transform() if joint else parent
            return result[body]

        for body in self.parents:
            transform(body)
        return result
