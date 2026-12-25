"""Turn a run into one page of drawings. Usage: python3 draw/gallery.py runs/baseline.json runs/baseline.html"""
import html, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from briefs import all_briefs

run = json.load(open(sys.argv[1])); rows = run["rows"]


def svg(shapes, cls=""):
    out = ""
    for s in shapes or []:
        c = html.escape(s["c"], quote=True)
        out += (f'<circle cx="{s["x"]}" cy="{s["y"]}" r="{s["r"]}" fill="{c}"/>' if s["k"] == "circle" else f'<rect x="{s["x"]}" y="{s["y"]}" width="{s["w"]}" height="{s["h"]}" fill="{c}"/>')
    return f'<svg class="{cls}" viewBox="0 0 100 100">{out}</svg>'


body = ""
for b in all_briefs():
    q = [r for r in rows if r["id"] == b["id"]]
    cells = "".join(f'<figure title="{html.escape(r["error"] or ", ".join(k for k, v in r["checks"].items() if not v) or "all checks pass", quote=True)}">{svg(r["out"], "ok" if r["solved"] else "")}<figcaption>{"solved" if r["solved"] else "crashed" if r["error"] else f"{sum(r["checks"].values())} of {len(r["checks"])}"}</figcaption></figure>' for r in q)
    body += f'<section><p>{html.escape(b["text"])}</p><div><figure>{svg(b["ref"], "ref")}<figcaption>wanted</figcaption></figure>{cells}</div></section>'
Path(sys.argv[2]).write_text(f"""<!DOCTYPE html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Untrained drawings</title><style>
body{{margin:0;padding:28px 4vw;background:#f4edf3;color:#24122e;font:16px/1.45 "Familjen Grotesk",system-ui}}h1{{font-size:34px;margin:0 0 20px}}section{{margin:0 0 26px}}p{{margin:0 0 8px;max-width:80ch}}
div{{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:8px}}figure{{margin:0}}svg{{display:block;width:100%;background:#fffafd;overflow:hidden;border-radius:4px}}.ok{{outline:3px solid #a81c82}}.ref{{background:#e6d6e7}}figcaption{{font-size:13px;color:#6b5475}}
@media(max-width:700px){{div{{grid-template-columns:repeat(3,minmax(0,1fr))}}}}</style><h1>What the untrained model draws</h1>{body}""")
