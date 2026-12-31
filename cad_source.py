"""Interpret a bounded subset of Python as data and KHR3 constructor calls."""
import ast
import json
import math
import operator
import re

from khr3 import body, box, capsule, document, param, solid

MAX_SOURCE = 4_000_000
MAX_LITERAL_SOURCE = 16_000_000
CONSTRUCTORS = {fn.__name__: fn for fn in (body, box, capsule, document, param, solid)}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
NUMBERS = (int, float)


class SourceError(ValueError):
    pass


def bounded_range(*values):
    sequence = range(*values)
    if len(sequence) > 256:
        raise SourceError('range is limited to 256 elements')
    return list(sequence)


FUNCTIONS = {**CONSTRUCTORS, 'range': bounded_range, 'sin': math.sin, 'cos': math.cos,
             'sqrt': math.sqrt, 'radians': math.radians, 'abs': abs, 'min': min, 'max': max}


class Author:
    def __init__(self):
        self.names = {'pi': math.pi, 'tau': math.tau}
        self.remaining = 30_000

    def step(self, node):
        self.remaining -= 1
        if self.remaining < 0:
            raise SourceError(f'Line {node.lineno}: Python exceeded its operation budget')

    def assign(self, node, value):
        if not isinstance(node, ast.Name) or node.id.startswith('_') or node.id in FUNCTIONS:
            raise SourceError('Use a plain variable name for assignment')
        self.names[node.id] = value

    def arguments(self, nodes):
        args = []
        for node in nodes:
            if isinstance(node, ast.Starred):
                value = self.expression(node.value)
                if not isinstance(value, (tuple, list)):
                    raise SourceError('Only lists and tuples can be unpacked')
                args.extend(value)
            else:
                args.append(self.expression(node))
            if len(args) > 512:
                raise SourceError('Too many arguments')
        return args

    def expression(self, node):
        self.step(node)
        match node:
            case ast.Constant(value=value) if type(value) in (*NUMBERS, bool, str, type(None)):
                if isinstance(value, str) and len(value) > 2000:
                    raise SourceError('String is too long')
                return self.number(value)
            case ast.Name(id=name) if name in self.names:
                return self.names[name]
            case ast.List(elts=items) | ast.Tuple(elts=items):
                return self.arguments(items)
            case ast.Dict(keys=keys, values=values):
                return {self.expression(key): self.expression(value) for key, value in zip(keys, values)}
            case ast.UnaryOp(op=ast.USub() | ast.UAdd(), operand=operand):
                value = self.expression(operand)
                if type(value) in NUMBERS:
                    return self.number(-value if isinstance(node.op, ast.USub) else value)
            case ast.BinOp(left=left, op=op, right=right) if type(op) in BINARY:
                a, b = self.expression(left), self.expression(right)
                if type(a) in NUMBERS and type(b) in NUMBERS:
                    return self.number(BINARY[type(op)](a, b))
            case ast.Subscript(value=value, slice=index):
                sequence = self.expression(value)
                key = self.expression(index)
                if type(sequence) in (list, dict):
                    return sequence[key]
            case ast.ListComp(elt=element, generators=[generator]) if not generator.ifs and not generator.is_async:
                old_names = self.names.copy()
                try:
                    items = []
                    for value in self.sequence(generator.iter):
                        self.assign(generator.target, value)
                        items.append(self.expression(element))
                    return items
                finally:
                    self.names = old_names
            case ast.Call(func=ast.Name(id=name), args=args, keywords=keywords) if name in FUNCTIONS:
                if any(item.arg is None for item in keywords):
                    raise SourceError('Keyword unpacking is unavailable')
                options = {item.arg: self.expression(item.value) for item in keywords}
                return self.number(FUNCTIONS[name](*self.arguments(args), **options))
        raise SourceError(f'Line {node.lineno}: unsupported expression {type(node).__name__}')

    @staticmethod
    def number(value):
        if type(value) in NUMBERS and (abs(value) > 1e9 or not math.isfinite(value)):
            raise SourceError('Number is outside supported bounds')
        return value

    def sequence(self, node):
        values = self.expression(node)
        if type(values) is not list or len(values) > 256:
            raise SourceError('Loop over a list or range of up to 256 items')
        return values[:]

    def statements(self, statements):
        for node in statements:
            self.step(node)
            match node:
                case ast.Assign(targets=[target], value=value):
                    self.assign(target, self.expression(value))
                case ast.For(target=target, iter=items, body=block, orelse=[]):
                    for value in self.sequence(items):
                        self.assign(target, value)
                        self.statements(block)
                case ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr='append'),
                                             args=[item], keywords=[])):
                    values = self.names.get(name)
                    if type(values) is not list or len(values) >= 512:
                        raise SourceError('append requires a list with fewer than 512 items')
                    values.append(self.expression(item))
                case _:
                    raise SourceError(f'Line {node.lineno}: unsupported statement {type(node).__name__}')


def unwrap(reply):
    """Accept raw Python or a single fenced Python response."""
    if not isinstance(reply, str) or len(reply) > MAX_SOURCE:
        raise SourceError('Python source is missing or too long')
    text = reply.strip()
    match = re.fullmatch(r'```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```', text, re.S)
    return match[1] if match else text


def interpret(source):
    if not isinstance(source, str) or len(source) > MAX_SOURCE:
        raise SourceError('Python source is missing or too long')
    author = Author()
    try:
        tree = ast.parse(source, mode='exec')
        author.statements(tree.body)
        return author.names.get('cad')
    except SourceError:
        raise
    except (SyntaxError, ArithmeticError, TypeError, ValueError, LookupError, RecursionError) as error:
        raise SourceError(f'Invalid Python CAD source: {error}') from None


def normalize(doc):
    """Bound data before serialization and defer native geometry checks to KHR3."""
    remaining = 1_000_000

    def check(value, depth=0):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 28:
            raise SourceError('CAD data is too large or deeply nested')
        if isinstance(value, dict):
            for key, item in value.items():
                if type(key) is not str or key in ('__proto__', 'prototype', 'constructor'):
                    raise SourceError('Invalid CAD field name')
                check(item, depth + 1)
        elif isinstance(value, list):
            for item in value:
                check(item, depth + 1)

    check(doc)
    if not isinstance(doc, dict) or not isinstance(doc.get('name'), str) or not doc['name'].strip():
        raise SourceError('Assign cad = document("Name", *bodies) at the end')
    if doc.get('units', 'm') not in ('m', 'cm', 'mm', 'in', 'ft'):
        raise SourceError('Unknown length unit')
    bodies = doc.get('bodies')
    if not isinstance(bodies, list) or not bodies:
        raise SourceError('Add a CAD body')
    by_id = {}
    expanded = 0
    for entry in bodies:
        if not isinstance(entry, dict) or not isinstance(entry.get('id'), str) or not entry['id'].strip():
            raise SourceError('Each body needs a nonempty ID')
        name = entry['id']
        if name in by_id:
            raise SourceError(f'Duplicate body ID {name}')
        by_id[name] = entry
        parts = entry.get('solids')
        if not isinstance(parts, list) or not parts:
            raise SourceError(f'Body {name} needs at least one solid')
        expanded += sum(validate_solid(part) for part in parts)
    if expanded > 10000:
        raise SourceError('Expansion exceeds the 10,000 solid worker budget')
    for name, entry in by_id.items():
        seen = {name}
        while 'joint' in entry:
            joint = entry['joint']
            if not isinstance(joint, dict) or joint.get('kind') not in ('revolute', 'prismatic', 'fixed', 'spherical'):
                raise SourceError(f'Invalid joint on body {entry["id"]}')
            parent = joint.get('parent')
            if not isinstance(parent, str) or parent not in by_id or parent in seen:
                raise SourceError(f'Missing, unknown or cyclic joint parent on body {entry["id"]}')
            seen.add(parent)
            entry = by_id[parent]
    return json.loads(json.dumps(doc, allow_nan=False))


SOLID_FIELDS = {
    'box': 'size | borderRadius collider',
    'sphere': 'radius | segments capSegments collider',
    'cylinder': 'height radiusBottom | radiusTop segments borderRadius collider',
    'capsule': 'height radiusBottom | radiusTop segments capSegments collider',
    'hollowBox': 'size thickness open | density',
    'profile': 'depth profile | density deform',
    'panel': 'surface tag thickness | density',
    'loft': 'rings | density deform colliderMode',
    'revolve': 'profile | segments angleDeg density deform colliderMode',
    'sweep': 'section path | frame twistDeg closed density deform colliderMode',
    'repeat': 'mode count solid | step start rotateStepDeg radius axis at startAngleDeg sweepAngleDeg alignToAngle angleDeg',
    'mirror': 'axis solid | keepOriginal',
}


def validate_solid(part):
    kind = part.get('kind') if isinstance(part, dict) else None
    if not isinstance(kind, str) or kind not in SOLID_FIELDS:
        raise SourceError(f'Unknown solid kind {kind!r}')
    required, optional = (set(group.split()) for group in SOLID_FIELDS[kind].split('|'))
    common = {'kind', 'name'} if kind in ('repeat', 'mirror') else {
        'kind', 'name', 'color', 'roughness', 'metalness', 'opacity', 'colliderMaterial'}
    if kind != 'panel' and kind not in ('repeat', 'mirror'):
        common.update(('at', 'quat'))
    missing = required - part.keys()
    unknown = part.keys() - required - optional - common
    if missing or unknown:
        raise SourceError(f'{kind} fields: missing {sorted(missing)}, unknown {sorted(unknown)}')
    if kind == 'repeat':
        count = part['count']
        if type(count) is not int or count < 1:
            raise SourceError('Repeat count must be an integer literal or Python expression resolving to a positive number')
        return count * validate_solid(part['solid'])
    if kind == 'mirror':
        return (1 if part.get('keepOriginal') is False else 2) * validate_solid(part['solid'])
    return 1
