"""Inspect exported KHR3 geometry in world-space meters."""
from dataclasses import dataclass
from itertools import combinations
import json
import struct
import time

import numpy as np

TOLERANCE = 0.0001
AXES = 'xyz'
COMPONENTS = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}


def chunks(data):
    size = struct.unpack_from('<I', data, 12)[0]
    return json.loads(data[20:20 + size]), data[20 + size:]


def with_metadata(data, metadata):
    asset, tail = chunks(data)
    asset['scenes'][asset.get('scene', 0)].setdefault('extras', {})['jamit'] = metadata
    payload = json.dumps(asset, ensure_ascii=False, separators=(',', ':')).encode()
    payload += b' ' * (-len(payload) % 4)
    return struct.pack('<4sIII4s', b'glTF', 2, 20 + len(payload) + len(tail), len(payload), b'JSON') + payload + tail


def matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix']).reshape(4, 4).T
    x, y, z, w = node.get('rotation', [0, 0, 0, 1])
    result = np.eye(4)
    result[:3, :3] = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ]) * node.get('scale', [1, 1, 1])
    result[:3, 3] = node.get('translation', [0, 0, 0])
    return result


@dataclass
class Part:
    body: str
    name: str
    triangles: np.ndarray
    low: np.ndarray
    high: np.ndarray
    box_axes: np.ndarray | None

    @property
    def aligned_box(self):
        return self.box_axes is not None and np.allclose(np.max(abs(self.box_axes), axis=0), 1, atol=1e-8)


def parts_from_glb(data):
    asset, binary = chunks(data)
    scene = asset['scenes'][asset.get('scene', 0)]
    doc = scene['extras']['khrCad']['document']
    body_ids = {body['id'] for body in doc['bodies']}
    parts = []

    def read(index, width):
        accessor = asset['accessors'][index]
        view = asset['bufferViews'][accessor['bufferView']]
        dtype = np.dtype(COMPONENTS[accessor['componentType']])
        return np.ndarray((accessor['count'], width), dtype=dtype, buffer=binary,
                          offset=8 + view.get('byteOffset', 0) + accessor.get('byteOffset', 0),
                          strides=(view.get('byteStride', width*dtype.itemsize), dtype.itemsize))

    def visit(index, parent, body):
        node = asset['nodes'][index]
        name = node.get('name', f'Node {index}')
        body = name if name in body_ids else body
        if node.get('extras', {}).get('khrColliderOnly'):
            return
        transform = parent @ matrix(node)
        for i, prim in enumerate(asset['meshes'][node['mesh']]['primitives'] if 'mesh' in node else ()):
            points = read(prim['attributes']['POSITION'], 3)
            points = points @ transform[:3, :3].T + transform[:3, 3]
            indices = read(prim['indices'], 1).ravel() if 'indices' in prim else np.arange(len(points))
            shape = prim.get('extras', {}).get('cadPrimitive', {}).get('shape', {})
            axes = None
            if shape.get('type') == 'box' and not shape.get('borderRadius'):
                basis = transform[:3, :3]
                axes = (basis / np.linalg.norm(basis, axis=0)).T
            label = name if i == 0 else f'{name} [{i}]'
            parts.append(Part(body, label, points[indices.reshape(-1, 3)], points.min(axis=0),
                              points.max(axis=0), axes))
        for child in node.get('children', ()):
            visit(child, transform, body)

    for index in scene['nodes']:
        visit(index, np.eye(4), '<scene>')
    return doc, parts


def box_pair(a, b, span, tolerance):
    for axis in range(3):
        plane = [i for i in range(3) if i != axis]
        if min(span[plane]) <= tolerance:
            continue
        area = float(np.prod(span[plane]))
        if abs(a.low[axis] - b.high[axis]) <= tolerance or abs(a.high[axis] - b.low[axis]) <= tolerance:
            yield dict(kind='face_contact', axis=AXES[axis], areaM2=area)
        for side in ('low', 'high'):
            if abs(getattr(a, side)[axis] - getattr(b, side)[axis]) <= tolerance:
                yield dict(kind='duplicate_exterior', axis=AXES[axis], areaM2=area,
                           dimensionsM=span[plane].tolist(), side=side)
    if min(span) > tolerance:
        axis = int(np.argmin(span))
        yield dict(kind='penetration', axis=AXES[axis], depthM=float(span[axis]), dimensionsM=span.tolist())


def rotated_box_depth(a, b):
    # Face normals and all edge cross products are the separating axes of two OBBs.
    crosses = np.cross(a.box_axes[:, None], b.box_axes).reshape(-1, 3)
    axes = np.vstack((a.box_axes, b.box_axes, crosses))
    length = np.linalg.norm(axes, axis=1)
    axes = axes[length > 1e-9] / length[length > 1e-9, None]
    ap = a.triangles.reshape(-1, 3) @ axes.T
    bp = b.triangles.reshape(-1, 3) @ axes.T
    separation = np.minimum(ap.max(axis=0) - bp.min(axis=0), bp.max(axis=0) - ap.min(axis=0))
    i = int(np.argmin(separation))
    return float(separation[i]), axes[i].tolist()


def cross2(a, b):
    return a[0]*b[1] - a[1]*b[0]


def triangle_area_overlap(a, b):
    """Clip two consistently wound projected triangles."""
    polygon = list(a)
    sign = np.sign(cross2(b[1] - b[0], b[2] - b[0]))
    if not sign:
        return 0.0
    for p, q in zip(b, np.roll(b, -1, axis=0)):
        if not polygon:
            return 0.0
        previous, polygon = polygon, []
        for u, v in zip(previous, [*previous[1:], previous[0]]):
            du, dv = (sign * cross2(q - p, point - p) for point in (u, v))
            if (du >= 0) != (dv >= 0):
                polygon.append(u + (v - u) * du / (du - dv))
            if dv >= 0:
                polygon.append(v)
    return abs(sum(cross2(u, v) for u, v in zip(polygon, [*polygon[1:], *polygon[:1]]))) / 2


def normals(triangles):
    vectors = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(vectors, axis=1)
    return vectors / np.maximum(lengths[:, None], 1e-30)


def coplanar_faces(a, b, tolerance, deadline):
    """Accumulate matching mesh face areas by facing, using triangle bounds first."""
    an, bn = normals(a), normals(b)
    b_low, b_high = b.min(axis=1), b.max(axis=1)
    # Sorted plane-normal bins are unnecessary for the low-poly export budget.
    areas = {}
    for i in range(0, len(a), 32):
        if time.monotonic() > deadline:
            raise TimeoutError
        batch = a[i:i+32]
        lo, hi = batch.min(axis=1), batch.max(axis=1)
        aa, bb = np.nonzero(np.all(hi[:, None] + tolerance >= b_low, axis=2) &
                            np.all(b_high + tolerance >= lo[:, None], axis=2))
        for u, v in zip(aa, bb):
            u += i
            normal = an[u]
            dot = normal @ bn[v]
            if abs(dot) < 1 - 1e-8 or max(abs((b[v] - a[u, 0]) @ normal)) > tolerance:
                continue
            axis = int(np.argmax(abs(normal)))
            plane = [j for j in range(3) if j != axis]
            area = triangle_area_overlap(a[u][:, plane], b[v][:, plane]) / abs(normal[axis])
            if area > tolerance*tolerance:
                kind = 'duplicate_exterior' if dot > 0 else 'face_contact'
                key = (kind, AXES[axis])
                areas[key] = areas.get(key, 0) + area
    return [dict(kind=kind, axis=axis, areaM2=float(area), method='mesh_coplanar_area')
            for (kind, axis), area in areas.items()]


def sampled_depth(source, target, low, high, tolerance, deadline):
    """Ray parity at exported vertices, edge midpoints and face centroids."""
    triangles = source.triangles
    points = np.vstack((triangles.reshape(-1, 3), triangles.mean(axis=1),
                        ((triangles + np.roll(triangles, 1, axis=1)) / 2).reshape(-1, 3)))
    points = points[np.all((points > low + tolerance) & (points < high - tolerance), axis=1)]
    points = np.unique(np.round(points, 8), axis=0)
    if len(points) > 256:
        points = points[np.linspace(0, len(points)-1, 256, dtype=int)]
    best = 0.0
    best_axis = 0
    origin, second, third = target.triangles.transpose(1, 0, 2)
    edge1, edge2 = second - origin, third - origin
    for axis in range(3):
        direction = np.eye(3)[axis]
        h = np.cross(direction, edge2)
        det = np.einsum('ij,ij->i', edge1, h)
        valid = abs(det) > 1e-12
        inv = 1 / det[valid]
        for point in points:
            if time.monotonic() > deadline:
                raise TimeoutError
            relative = point - origin[valid]
            u = np.einsum('ij,ij->i', relative, h[valid]) * inv
            q = np.cross(relative, edge1[valid])
            v = q[:, axis] * inv
            distances = np.einsum('ij,ij->i', edge2[valid], q) * inv
            hits = np.sort(distances[(u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9)])
            if len(hits) < 2 or min(abs(hits)) <= tolerance:
                continue
            hits = hits[np.r_[True, np.diff(hits) > tolerance]]
            behind, ahead = hits[hits < 0], hits[hits > 0]
            if len(ahead) % 2 and len(behind) % 2:
                depth = min(-behind[-1], ahead[0])
                if depth > best:
                    best, best_axis = float(depth), axis
    return best, best_axis


def inspect(data, tolerance=TOLERANCE, seconds=5):
    doc, parts = parts_from_glb(data)
    annotations = doc.get('extras', {}).get('jamitEmbeddedPairs', [])
    allowed = {}
    for entry in annotations if isinstance(annotations, list) else ():
        if (isinstance(entry, dict) and isinstance(entry.get('parts'), list)
                and len(entry['parts']) == 2 and all(isinstance(p, str) for p in entry['parts'])
                and isinstance(entry.get('reason'), str) and entry['reason'].strip()):
            allowed[frozenset(entry['parts'])] = entry['reason']
    report = dict(units='m', toleranceM=tolerance, parts=len(parts), complete=True, findings=[])
    deadline = time.monotonic() + seconds
    try:
        for a, b in combinations(parts, 2):
            if time.monotonic() > deadline:
                raise TimeoutError
            low, high = np.maximum(a.low, b.low), np.minimum(a.high, b.high)
            span = high - low
            if min(span) < -tolerance:
                continue
            if a.aligned_box and b.aligned_box:
                findings = box_pair(a, b, span, tolerance)
            else:
                findings = coplanar_faces(a.triangles, b.triangles, tolerance, deadline)
                if min(span) > tolerance and a.box_axes is not None and b.box_axes is not None:
                    depth, axis = rotated_box_depth(a, b)
                    if depth > tolerance:
                        findings.append(dict(kind='penetration', depthM=depth, axis=axis, method='box_sat'))
                elif min(span) > tolerance:
                    depth, axis = max(sampled_depth(a, b, b.low, b.high, tolerance, deadline),
                                      sampled_depth(b, a, a.low, a.high, tolerance, deadline))
                    if depth > tolerance:
                        findings.append(dict(kind='sampled_penetration', depthM=depth, axis=AXES[axis],
                                             method='mesh_ray_parity'))
            for finding in findings:
                labels = [f'{p.body}/{p.name}' for p in (a, b)]
                if finding['kind'] in ('penetration', 'sampled_penetration') and frozenset(labels) in allowed:
                    finding['embeddedReason'] = allowed[frozenset(labels)]
                report['findings'].append({**finding, 'bodies': [a.body, b.body], 'solids': [a.name, b.name]})
                if len(report['findings']) >= 350:
                    raise TimeoutError
    except TimeoutError:
        report.update(complete=False, note='Inspection reached its time or finding limit.')
    if parts:
        report['boundsM'] = [np.min([part.low for part in parts], axis=0).tolist(),
                             np.max([part.high for part in parts], axis=0).tolist()]
    return report
