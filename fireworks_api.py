"""Request Python KHR3 authoring from the user-selected Fireworks model."""
import json, os, re, sys
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from cad_build import build_source
from cad_source import SourceError, unwrap

BASE='https://api.fireworks.ai/inference/v1/'
class Problem(Exception):
    def __init__(self, message, *, source=None, model=None):
        super().__init__(message)
        self.source = source
        self.model = model

def call(endpoint,payload=None):
    key=os.getenv('FIREWORKS_API_KEY','')
    if not key.startswith('fw_'):
        raise Problem('Set FIREWORKS_API_KEY on the server and restart Jamit.')
    req=Request(BASE+endpoint,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},
                data=json.dumps(payload).encode() if payload else None)
    try:
        with urlopen(req,timeout=110 if payload else 10) as res:
            return json.load(res)
    except HTTPError as e:
        message={400:'Model rejected the request. Try a different chat model.',401:'Check the server API key.',402:'Check your Fireworks credits.',403:'No access to this model.',404:'Check the model or deployment ID.',429:'Rate limit reached. Try again later.'}
        raise Problem(f'Fireworks {e.code} · '+message.get(e.code,'Service unavailable. Try again later.')) from None
    except (TimeoutError,URLError,ValueError):
        raise Problem('Fireworks did not respond. Check the connection before retrying.') from None

def catalog():
    rows=call('models')['data']
    return [dict(id=r['id'],chat=bool(r.get('supports_chat'))) for r in rows
            if not re.search('embedding|reranker',r['id'],re.I)]

SYSTEM = """Author a native KHR3 0.43 CAD assembly as Python. Return only the Python
source (one Python code fence is also accepted). Keep the user's design intent,
including informal spelling, explicit part counts and colors. Use real-scale
dimensions, +Y up, front +Z, floor Y=0. Create named editable parts.
Assign the result to cad. The constructors below are already in scope.
No file or network access.

Example:
width = 0.8
depth = 0.42
wall = 0.024
case = body("Case",
    box("$width", wall, depth, name="Base", at=[0, wall/2, 0], color="#235d61"),
    box("$width", 0.25, wall, name="Back", at=[0, wall+0.125, -(depth-wall)/2], color="#235d61"),
    motion="fixed")
lid = body("Lid", box("$width", wall, depth, name="Top", at=[0, wall+0.25+wall/2, 0], color="#e7ab51"),
    motion="dynamic", joint={"parent":"Case","kind":"revolute",
    "anchor":{"worldPivot":[0,wall+0.25,-depth/2],"worldAxis":[-1,0,0]},"rangeDeg":[0,100]})
cad = document("Small chest", case, lid, units="m", params=[param("width", width, 0.5, 1.2)])

Native constructors:
document(name, *bodies, units="m", params=[...], surfaces={...}, extras={...})
body(id, *solids, at=[x,y,z], quat=[x,y,z,w], motion="fixed"/"dynamic"/"kinematic",
     density=500, joint={...}); pose is relative to the document, solids relative to body.
param(id, default, min, max, unit="m"); reference editable values with "$id"
or formulas such as "width - 2 * wall" (native string expressions). Plain
Python variables and arithmetic also work but compile as literal dimensions.
box("$width",height,depth, at=[x,y,z], name="Label", color="#rrggbb", borderRadius=...)
solid(kind, **native_fields) uses explicit keywords. Shapes are centered unless
defined by points. For normal solids use name, at, quat, color, roughness and metalness.
Kinds and core fields:
box: size. sphere: radius. cylinder and capsule: height, radiusBottom, radiusTop.
Capsule height is the distance between cap centers. hollowBox: size, thickness,
open ("+x","-x","+y","-y","+z","-z").
profile: depth, profile={"kind":"polygon","outline":[[x,y],...]}; also annulus,
arch, door, perforated, gear. panel: surface, tag, thickness (document surfaces
map names to positions, triangles, faceTags). loft: rings of equally sampled
closed sections, no repeated closing point. revolve: profile of [radius,y]
points, optional segments, angleDeg. sweep: section e.g. {"kind":"circle","radius":r},
path e.g. {"kind":"points","points":[...]} or spline with controlPoints.
repeat: solid, mode, integer count, step for linear. mirror: solid, axis.
Joints: revolute (rangeDeg) or prismatic (range in meters) with anchored limits
that include 0, fixed, and spherical. A joint dictionary names an existing
parent body. worldPivot is in document units, worldAxis is a unit vector.
An anchor may also select a named edge: {"on":{"body":id,"part":name,"edge":[face,face]},"towards":face}.
Do not create joints for stationary decor. For an outward opening cabinet
facing +Z, left rotates around -Y and right around +Y. Leave hinge clearance
over the full arc. Derive adjoining faces from shared dimensions. Put
supports directly under objects, separate adjacent pillows, and trim rear
panels between side walls. Avoid coincident same-facing outside surfaces
and unintended intersection. Keep tessellation economical. Return only Python.
"""


def generate(prompt, model, *, max_tokens=None, reasoning_effort=None):
    settings = {}
    if max_tokens is not None:
        if type(max_tokens) is not int or max_tokens < 1:
            raise Problem('Token budget must be a positive integer.')
        settings['max_tokens'] = max_tokens
    if reasoning_effort:
        if not isinstance(reasoning_effort,str) or len(reasoning_effort)>64:
            raise Problem('Invalid reasoning effort.')
        settings['reasoning_effort'] = reasoning_effort
    if not isinstance(model, str) or not re.fullmatch(r'[A-Za-z0-9_./:@-]{1,230}', model):
        raise Problem('Enter a Fireworks model or deployment ID.')
    system = SYSTEM
    if sys.platform == 'darwin':
        system += ("\nUse ordinary Python including functions, loops, conditionals, "
                   "comprehensions, math and khr3. Math functions are already in scope.")
    else:
        system += ("\nThis host uses the limited interpreter. Use assignments, for loops, "
                   "simple list comprehensions, append, literals, arithmetic and the provided "
                   "constructors. Omit imports, function definitions, conditionals and module attributes. "
                   "Use only sin, cos, sqrt, radians, abs, min, max, pi and tau for math.")
    reply = call('chat/completions', dict(
        model=model, **settings,
        messages=[dict(role='system', content=system), dict(role='user', content=prompt)],
    ))
    try:
        choice = reply['choices'][0]
        raw = choice['message']['content']
    except (IndexError, KeyError, TypeError):
        raise Problem('The model returned no Python source.', model=model) from None
    if choice.get('finish_reason') == 'length':
        raise Problem('The model reached its token limit.', source=raw if isinstance(raw, str) else None, model=model)
    try:
        source = unwrap(raw)
        return build_source(source, model=model, settings=settings)
    except SourceError as error:
        raise Problem(str(error), source=raw if isinstance(raw, str) else None, model=model) from None
