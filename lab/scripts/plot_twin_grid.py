"""Top-down map of where each grasp policy works: s4, GRAB+ step 10k (our grid eval) and the twin SmolVLA
(scripts/modal_twin_grid_eval.py --plates ours), same cells/kinds/seeds. Writes one self-contained HTML page.

    python3 scripts/plot_twin_grid.py <out.html> <twin_grid_ours.json>...
"""
import json
import sys

S4 = "runs/skill_segments/evals/s4_grid_ik.json"
GP = "runs/skill_segments/evals/sk1_grabplus_all_s4init_26k_step_10000_grid_ik.json"


def ours(path):
    out = []
    for r in json.load(open(path))["rows"]:
        if r.get("skip"):
            st = "skip"
        elif r.get("grasp_ok"):
            st = "ok"
        elif (r.get("lift_mm") or 0) > 15:
            st = "loose"
        else:
            st = "miss"
        out.append({"x": r["x"], "y": r["y"], "kind": r["kind"], "seed": r["seed"], "st": st,
                    "note": r.get("fail") or (f"lift {r.get('lift_mm')} mm, close z {r.get('close_z_mm')} mm" if st != "skip" else "")})
    return out


def twin(path):
    out = []
    stmap = {"ok": "ok", "lift_not_clamped": "loose", "touched_no_lift": "miss", "no_touch": "miss", "never_near": "never"}
    for r in json.load(open(path))["rows"]:
        st = stmap.get(r.get("stage"), "skip")
        note = r.get("skip") or r.get("error") or (
            f"{r['stage']}, lift {r['max_lift_mm']} mm, closest {r['min_dist_xy_mm']} mm, pushed {r['brick_pushed_mm']} mm, "
            f"jaw yaw err {(r.get('bottom') or {}).get('yaw_deg')}°")
        out.append({"x": r["x"], "y": r["y"], "kind": r["kind"], "seed": r["seed"], "st": st, "note": note})
    return out


PAGE = r"""<!doctype html><meta charset="utf-8"><title>Grasp map</title>
<style>
:root{--s-surface:var(--card,#fcfcfb);--s-ink:var(--foreground,#0b0b0b);--s-ink2:var(--muted-foreground,#52514e);--s-muted:#898781;
--s-grid:var(--border,#e1e0d9);--s-axis:#c3c2b7;--ok:#0ca30c;--loose:#fab219;--miss:#d03b3b;--never:#898781;--skip:var(--border,#e1e0d9);
--box:#2a78d6;--ring:var(--border,rgba(11,11,11,.10))}
body{color:var(--s-ink);font:14px/1.45 var(--font-sans,system-ui,sans-serif)}
h1{font-size:18px;margin:0 0 4px}.sub{color:var(--s-ink2);margin:0 0 14px;max-width:900px}
.row{display:flex;flex-wrap:wrap;gap:14px}.card{background:var(--s-surface);border:1px solid var(--ring);border-radius:10px;padding:10px;flex:1 1 300px;min-width:0}
.card h2{font-size:15px;margin:0}.card .score{color:var(--s-ink2);font-size:13px;margin:2px 0 6px}
.card svg{width:100%;height:auto;display:block}.legend svg{width:14px;height:14px;flex:none}.legend{display:flex;flex-wrap:wrap;gap:14px;margin:12px 0;color:var(--s-ink2);font-size:13px}
.legend span{display:inline-flex;align-items:center;gap:6px}#tip{position:fixed;pointer-events:none;background:var(--s-surface);color:var(--s-ink);
border:1px solid var(--ring);border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.15);max-width:280px}
.note{color:var(--s-ink2);font-size:13px;max-width:900px}
</style>
<h1>Where the grasp works: s4, GRAB+ and the twin SmolVLA</h1>
<p class="sub">Simulation, one upright brick per trial on a 4 cm grid (2 trials per cell: left and right half of each mark), same cells, kinds and seeds for every model.
Robot base at the bottom; up = away from the robot (x), left on the page = robot's left (+y). Dashed circles = plates (no trial under them).</p>
<div class="legend" id="legend"></div>
<div class="row" id="maps"></div>
<p class="note">s4 and GRAB+ are brought to 5.5 cm above the brick by the IK script, then grasp; success = lift &gt; 1.5 cm with both jaws on it.
The twin model drives from its home pose itself; success = lift ≥ 3 cm clamped on the side faces (Tomo's metric); "lifted, not clamped" = up ≥ 3 cm but held by the top/one jaw.
Blue dashed box = where the twin model's training bricks were (x 12.7–32.4 cm, y −6.9…+19.4 cm). No 1x4 brick in the twin's simulator (grey).</p>
<div id="tip" hidden></div>
<script>
const DATA = __DATA__;
const ST = {ok:["Grasped","var(--ok)"], loose:["Lifted, not clamped","var(--loose)"], miss:["Reached, missed / pushed","var(--miss)"],
            never:["Never reached the brick","var(--never)"], skip:["Not run","var(--skip)"]};
const legend=document.getElementById("legend");
for(const k of ["ok","loose","miss","never","skip"]){legend.insertAdjacentHTML("beforeend",
 `<span><svg width="14" height="14"><path d="${shape(k,7,7,6)}" fill="${ST[k][1]}" stroke="var(--s-surface)" stroke-width="1.5"/></svg>${ST[k][0]}</span>`)}
function shape(st,cx,cy,r){
 if(st==="ok") return `M${cx-r},${cy}a${r},${r} 0 1,0 ${2*r},0a${r},${r} 0 1,0 ${-2*r},0`;
 if(st==="loose") return `M${cx},${cy-r}L${cx+r},${cy+r*.85}L${cx-r},${cy+r*.85}Z`;
 if(st==="miss") return `M${cx-r*.85},${cy-r*.85}h${1.7*r}v${1.7*r}h${-1.7*r}Z`;
 if(st==="never") {const a=r*.8,w=r*.32;return `M${cx-a},${cy-a+w}L${cx-a+w},${cy-a}L${cx},${cy-w}L${cx+a-w},${cy-a}L${cx+a},${cy-a+w}L${cx+w},${cy}L${cx+a},${cy+a-w}L${cx+a-w},${cy+a}L${cx},${cy+w}L${cx-a+w},${cy+a}L${cx-a},${cy+a-w}L${cx-w},${cy}Z`}
 return `M${cx-r*.45},${cy}a${r*.45},${r*.45} 0 1,0 ${r*.9},0a${r*.45},${r*.45} 0 1,0 ${-r*.9},0`;
}
const W=360, X0=0.0, X1=0.44, Y0=-0.28, Y1=0.28, pad=30, sc=(W-2*pad)/(Y1-Y0), H=Math.round(2*pad+(X1-X0)*sc);
const sx=y=>pad+(Y1-y)/(Y1-Y0)*(W-2*pad), sy=x=>H-pad-(x-X0)/(X1-X0)*(H-2*pad);
const tip=document.getElementById("tip");
for(const p of DATA.panels){
 const ev=p.rows.filter(r=>r.st!=="skip"), ok=ev.filter(r=>r.st==="ok").length, lo=ev.filter(r=>r.st==="loose").length;
 let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${p.name} grasp map">`;
 for(let x=0.08;x<=0.401;x+=0.08){s+=`<line x1="${pad}" x2="${W-pad}" y1="${sy(x)}" y2="${sy(x)}" stroke="var(--s-grid)"/><text x="${pad-4}" y="${sy(x)+4}" font-size="10" fill="var(--s-muted)" text-anchor="end">${Math.round(x*100)}</text>`}
 for(let y=-0.24;y<=0.241;y+=0.08){s+=`<line y1="${pad}" y2="${H-pad}" x1="${sx(y)}" x2="${sx(y)}" stroke="var(--s-grid)"/><text x="${sx(y)}" y="${H-pad+13}" font-size="10" fill="var(--s-muted)" text-anchor="middle">${Math.round(y*100)}</text>`}
 s+=`<text x="${W/2}" y="${H-2}" font-size="10" fill="var(--s-muted)" text-anchor="middle">y (cm, + = robot's left)</text><text x="9" y="${pad-12}" font-size="10" fill="var(--s-muted)">x cm</text>`;
 for(const r of [0.14,0.40]) s+=`<path d="M${sx(r)},${sy(0)}A${r*sc},${r*sc} 0 0,1 ${sx(-r)},${sy(0)}" fill="none" stroke="var(--s-axis)" stroke-dasharray="2 3"/>`;
 s+=`<rect x="${sx(0)-9}" y="${sy(0.0)-4}" width="18" height="10" rx="3" fill="var(--s-axis)"/>`;
 for(const pl of DATA.plates) s+=`<ellipse cx="${sx(pl[1])}" cy="${sy(pl[0])}" rx="${0.09*sc}" ry="${0.09*sc}" fill="none" stroke="var(--s-muted)" stroke-dasharray="${p.noplates?'1 4':'4 3'}" opacity="${p.noplates?0.6:1}"/>`;
 if(p.box) s+=`<rect x="${sx(0.194)}" y="${sy(0.324)}" width="${sx(-0.069)-sx(0.194)}" height="${sy(0.127)-sy(0.324)}" fill="none" stroke="var(--box)" stroke-width="1.5" stroke-dasharray="6 3"/>`;
 const seen={};
 for(const r of p.rows){const key=r.x+","+r.y; const i=seen[key]=(seen[key]||0)+1; const cx=sx(r.y)+(i===1?-6:6), cy=sy(r.x);
  s+=`<path d="${shape(r.st,cx,cy,5.5)}" fill="${ST[r.st][1]}" stroke="var(--s-surface)" stroke-width="1.5"/>`;
  s+=`<rect x="${cx-7}" y="${cy-9}" width="14" height="18" fill="transparent" data-t="${encodeURIComponent(`<b>${r.kind}</b> at x ${Math.round(r.x*100)}, y ${Math.round(r.y*100)} cm<br>${ST[r.st][0]}${r.note?'<br>'+r.note:''}`)}"/>`}
 s+="</svg>";
 document.getElementById("maps").insertAdjacentHTML("beforeend",`<div class="card"><h2>${p.name}</h2><div class="score">${ok}/${ev.length} grasped${lo?`, ${lo} more lifted but not clamped`:''}</div>${s}</div>`);
}
document.addEventListener("mousemove",e=>{const t=e.target.dataset&&e.target.dataset.t; if(!t){tip.hidden=true;return}
 tip.innerHTML=decodeURIComponent(t); tip.hidden=false; tip.style.left=Math.min(e.clientX+12,innerWidth-290)+"px"; tip.style.top=(e.clientY+12)+"px"});
</script>
"""


def main(out, *paths):
    """paths: twin grid JSONs, or 'Panel name=our grid JSON' (a '_noplates' file draws its plates as removed).
    Without any 'name=path' argument the s4 and GRAB+ 10k panels come first."""
    data = {"plates": [(.236, -.246), (.40, -.029), (.246, .219)], "panels": []}
    if not any("=" in p for p in paths):
        data["panels"] += [{"name": "s4 (Peter, current demo)", "rows": ours(S4)},
                           {"name": "GRAB+ step 10k (ours)", "rows": ours(GP)}]
    for tp in paths:
        if "=" in tp:
            name, path = tp.split("=", 1)
            data["panels"].append({"name": name, "rows": ours(path), "noplates": "_noplates" in path})
        else:
            step = json.load(open(tp))["step"]
            data["panels"].append({"name": f"Twin SmolVLA {step} (Tomo)", "rows": twin(tp), "box": True})
    open(out, "w").write(PAGE.replace("__DATA__", json.dumps(data)))
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
