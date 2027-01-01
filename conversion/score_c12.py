"""Score strict raw generations against reference GLB dimensions and body-keyed joints."""
import json
import statistics
import subprocess
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"training"))
from views import triangles


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate field")
    return obj


def measure(process, text, path):
    record = dict(parsed=False, compiled=False, glb=False, geometry=False, joints={})
    try:
        doc = json.loads(text, object_pairs_hook=unique)
        wire = json.dumps(dict(doc=doc, file=str(path)), allow_nan=False)
        record["parsed"] = True
        bodies = doc["bodies"]
        if not bodies or len({b["id"] for b in bodies}) != len(bodies):
            raise ValueError("Missing or duplicate bodies")
        print(wire, file=process.stdin, flush=True)
        result = process.stdout.readline()
        if not result:
            raise RuntimeError("CAD worker stopped")
        record.update(json.loads(result))
        if record["glb"]:
            pts, _ = triangles(path)
            if not pts.size or not np.isfinite(pts).all():
                raise ValueError("Empty or nonfinite mesh")
            size = np.ptp(pts, axis=(0,1))*1000
            if np.count_nonzero(size) < 2:
                raise ValueError("Degenerate bounds")
            record.update(geometry=True, size_mm=size.tolist(),
                          joints={b["id"]: b["joint"] for b in bodies if b.get("joint")})
    except (ValueError, TypeError, KeyError, IndexError, RecursionError) as e:
        record["error"] = str(e)[:200]
    return record


def compare(ref, pred):
    expected, actual = ref["joints"], pred["joints"]
    correct = sum(actual.get(key) == value for key,value in expected.items())
    out = dict(expected=len(expected), predicted=len(actual), correct=correct,
               joints_exact=pred["geometry"] and actual == expected, within_1mm=False)
    if pred["geometry"]:
        delta = [round(a-b, 4) for a,b in zip(pred["size_mm"], ref["size_mm"])]
        out.update(delta_xyz_mm=delta, within_1mm=max(map(abs,delta)) <= 1)
    return out


def summary(rows, total):
    errors = [abs(x) for r in rows for x in r.get("delta_xyz_mm", [])]
    hits = sum(r["correct"] for r in rows)
    refs = sum(r["expected"] for r in rows)
    preds = sum(r["predicted"] for r in rows)
    return dict(total=total, attempted=len(rows), pending=total-len(rows),
                **{k:sum(r[k] for r in rows) for k in ("parsed","compiled","glb","geometry","within_1mm","joints_exact")},
                joint_matches=hits, reference_joints=refs, predicted_joints=preds,
                joint_recall=hits/refs if refs else None, joint_precision=hits/preds if preds else None,
                axis_mae_mm=statistics.mean(errors) if errors else None,
                strict_pass=sum(r["within_1mm"] and r["joints_exact"] for r in rows))


def score(data, root):
    report = {}
    with subprocess.Popen(["node", HERE/"paired_compile.mjs"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, encoding="utf8") as proc:
        try:
            refs = {}
            for model in ["reference","short32","glm","dense"]:
                folder = root/model
                folder.mkdir(exist_ok=True)
                rows = []
                for name,(request,doc) in data.items():
                    if model == "reference":
                        text = json.dumps(doc)
                    else:
                        path = folder/(name+".json")
                        if not path.exists():
                            continue
                        sample = json.loads(path.read_bytes())
                        if sample["request"] != request or not 0 <= sample["tokens"] <= request["max_tokens"]:
                            raise ValueError("Unmatched request or token count: "+name)
                        text = sample["output"]
                    record = measure(proc, text, folder/(name+".glb"))
                    if model == "reference":
                        if not record["geometry"]:
                            raise ValueError((name, record))
                        refs[name] = record
                    rows.append(dict(name=name, **record, **compare(refs[name], record)))
                report[model] = summary(rows, len(data))
                print(model, report[model], flush=True)
                (folder/"scores.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            (root/"summary.json").write_text(json.dumps(report,indent=2))
        finally:
            proc.stdin.close()
