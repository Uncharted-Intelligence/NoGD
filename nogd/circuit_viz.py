"""Self-contained HTML visualizer for compiled `nogd.circuit.v1` and `nogd.assoc.v1` checkpoints."""
import html
import json
from pathlib import Path

from .audit import check_efficiency


def render_html(checkpoint_dir, output_path):
    """Render an interactive, zero-dependency HTML report for a circuit or associative memory."""
    cp = Path(checkpoint_dir).resolve()
    cfg = json.loads((cp / "config.json").read_text())
    schema = cfg.get("schema")
    if schema not in ("nogd.circuit.v1", "nogd.assoc.v1"):
        raise ValueError("circuit-viz supports nogd.circuit.v1 and nogd.assoc.v1, got: " + str(schema))
    eff = check_efficiency(cp)
    title = html.escape("%s — %s" % (schema, cp.name))

    if schema == "nogd.circuit.v1":
        body = _render_circuit(cfg, eff)
    else:
        body = _render_assoc(cfg, eff)

    doc = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;margin:24px;line-height:1.5}}
h1,h2{{color:#f8fafc}} .meta{{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0 24px}}
.card{{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:12px 16px}}
.layer{{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:14px;margin:12px 0}}
.badge{{display:inline-block;padding:2px 8px;border-radius:4px;font-size:12px;font-weight:600;margin-right:6px;background:#334155;color:#93c5fd}}
.badge.reglu,.badge.bilinear{{background:#4c1d95;color:#ddd6fe}}
.badge.lookup{{background:#065f46;color:#a7f3d0}}
.badge.halt{{background:#991b1b;color:#fecaca}}
table{{width:100%;border-collapse:collapse;margin-top:8px}} th,td{{text-align:left;padding:6px 10px;border-bottom:1px solid #334155}}
</style></head><body><h1>{title}</h1>{body}</body></html>
""".format(title=title, body=body)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    return {"schema": schema, "checkpoint": str(cp), "output": str(out.resolve()), "efficiency": eff}


def _render_circuit(cfg, eff):
    parts = ['<div class="meta">']
    for k, v in [
        ("Inputs", ", ".join(cfg.get("inputs", [])) or "none"),
        ("Memory", ", ".join(cfg.get("memory", [])) or "none"),
        ("Outputs", ", ".join(cfg.get("outputs", []))),
        ("Halt Unit", cfg.get("halt") or "none"),
        ("Compacted", "%s (slots=%s)" % (cfg.get("compacted", False), cfg.get("slot_count", "auto"))),
        ("Storage", "sparse CSR" if eff.get("sparse") else "dense F32"),
        ("Nonzero / Total Params", "%d / %d (%.1f%% sparse)" % (eff["nonzero_parameters"], eff["total_parameters"], eff["sparsity"] * 100.0)),
    ]:
        parts.append('<div class="card"><strong>%s</strong><br>%s</div>' % (html.escape(k), html.escape(str(v))))
    layers = cfg.get("layers", [])
    parts.append("</div><h2>Layers (%d)</h2>" % len(layers))
    max_display = 200
    if len(layers) > max_display:
        shown = list(enumerate(layers[:50])) + [(None, None)] + [(len(layers) - 50 + i, l) for i, l in enumerate(layers[-50:])]
    else:
        shown = list(enumerate(layers))
    for idx, layer in shown:
        if layer is None:
            parts.append('<div class="layer"><em>… %d middle layers omitted for browser readability …</em></div>' % (len(layers) - 100))
            continue
        kind = layer.get("kind", "affine")
        slots = layer.get("slots")
        fmt_badge = ' <span class="badge">csr</span>' if layer.get("format") == "csr" else ""
        parts.append('<div class="layer"><strong>Layer %d</strong> <span class="badge %s">%s</span>%s' % (idx, html.escape(kind), html.escape(kind), fmt_badge))
        if kind == "lookup":
            parts.append(" <code>%s = lookup(query=%s, mode=%s)</code>" % (
                html.escape(layer["units"][0]), html.escape(layer["query"]), html.escape(layer["mode"])))
        else:
            parts.append("<table><tr><th>Unit</th><th>Activation</th><th>Slot</th></tr>")
            for u_i, (uname, act) in enumerate(zip(layer["units"], layer["activation"])):
                slot_str = str(slots[u_i]) if slots is not None else "-"
                halt_badge = ' <span class="badge halt">HALT</span>' if uname == cfg.get("halt") else ""
                parts.append('<tr><td><code>%s</code>%s</td><td><span class="badge %s">%s</span></td><td>%s</td></tr>' % (
                    html.escape(uname), halt_badge, html.escape(act), html.escape(act), html.escape(slot_str)))
            parts.append("</table>")
        parts.append("</div>")
    if cfg.get("feedback"):
        parts.append("<h2>Recurrent Feedback</h2><div class='layer'><table><tr><th>Memory Slot</th><th>Expression</th></tr>")
        for mname, fb in zip(cfg.get("memory", []), cfg["feedback"]):
            expr = " + ".join(" * ".join(grp) for grp in fb)
            parts.append("<tr><td><code>%s</code></td><td><code>%s</code></td></tr>" % (html.escape(mname), html.escape(expr)))
        parts.append("</table></div>")
    return "".join(parts)


def _render_assoc(cfg, eff):
    parts = ['<div class="meta">']
    for k, v in [
        ("Rows", cfg.get("rows")),
        ("Key Dim", cfg.get("key_dim")),
        ("Value Dim", cfg.get("value_dim")),
        ("Metric", cfg.get("metric")),
        ("Threshold", cfg.get("threshold")),
        ("Nonzero / Total Params", "%d / %d" % (eff["nonzero_parameters"], eff["total_parameters"])),
    ]:
        parts.append('<div class="card"><strong>%s</strong><br>%s</div>' % (html.escape(k), html.escape(str(v))))
    parts.append("</div><h2>Rows</h2><div class='layer'><table><tr><th>Index</th><th>Label</th></tr>")
    for idx, label in enumerate(cfg.get("labels", [])):
        parts.append("<tr><td>%d</td><td><code>%s</code></td></tr>" % (idx, html.escape(str(label))))
    parts.append("</table></div>")
    return "".join(parts)
