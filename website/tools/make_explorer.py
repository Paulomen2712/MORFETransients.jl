"""make_explorer.py: one page with many stored runs of one reduced model; sliders and buttons choose the run. Nothing is computed in the page but
the running error. Viewer code adapted from MORFE.jl's website (MIT licence).

  explore(out, title, meta, knobs, runs, note="", xlabel="time (s)", period=None, reference="full model", absent="no stored full-model run")
     knobs    [{"label": "size of the motion", "options": ["0.5", "1"], "kind": "slider" or "buttons", "start": 1, "unit": "times the record"}]
     runs     {(0, 1): {"t": times (uniform), "loads": [(name, label, y)], "outputs": [(name, label, {model: y})], "errors": {name: {model: error}}, "text": "..."}}
              one entry per combination of options that was run; the buttons of the others are switched off
     errors   over every step of the run, before the samples kept here were chosen
The line "One build: the same reduced model serves every load on this figure." stands under every explorer of a reduced model."""
import json
import numpy as np
from make_history import LOADS, heading, rank, style_of
from thin import pack, render

ONE_BUILD = "One build: the same reduced model serves every load on this figure."

CSS = """
.knobs{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:12px;color:var(--ink2);align-items:center}.knob{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.knob input{width:min(230px,38vw);accent-color:var(--purple)}.knob output{font:12px var(--mono);color:var(--ink);min-width:5.5em}.knob .set{display:flex;gap:4px;flex-wrap:wrap}
.knob button{padding:3px 8px}.knob button:disabled{opacity:.3;cursor:default}.knob select{font:inherit;color:var(--ink);background:var(--stage);border:1px solid var(--hair);border-radius:5px;padding:3px 6px;max-width:60vw}
.read{display:flex;gap:3px 22px;flex-wrap:wrap;font-size:12.5px;color:var(--ink2);margin-top:7px;align-items:baseline;min-height:1.6em}.read b{font:600 13.5px var(--mono);color:var(--ink)}
.read i{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:6px}.read .why{color:var(--ink3)}
"""

JS = r"""
const K=@@KNOBS@@,R=@@RUNS@@,SHELL=DATA,REF=@@REF@@,PERIOD=@@PERIOD@@,ABSENT=@@ABSENT@@,at=K.map(k=>k.start),cache={};let fixed=true;
const el=(t,p,x)=>{const e=document.createElement(t);if(x!=null)e.textContent=x;p&&p.append(e);return e},box=document.querySelector('.knobs'),read=document.querySelector('.read');
const say=v=>v<.0995?(100*v).toPrecision(2)+' %':(100*v).toFixed(0)+' %',key=a=>a.join(),has=a=>key(a) in R;
function run(a){const k=key(a);if(!cache[k]){const r=R[k];cache[k]={...r,time:Float64Array.from({length:r.n},(_,i)=>r.t0+i*r.dt),loads:r.loads.map(V.unpack),outputs:r.outputs.map(o=>Object.fromEntries(Object.entries(o).map(([m,y])=>[m,V.unpack(y)])))}}return cache[k]}
const show=[];K.forEach((k,j)=>{const b=el('div',box);b.className='knob';el('span',b,k.label);
  if(k.kind==='slider'){const s=el('input',b);s.type='range';s.min=0;s.max=k.options.length-1;s.step=1;s.setAttribute('aria-label',k.label);const o=el('output',b);s.oninput=()=>choose(j,+s.value);show.push(()=>{s.value=at[j];o.textContent=k.options[at[j]]+(k.unit?' '+k.unit:'')})}
  else if(k.kind==='select'){const s=el('select',b);s.setAttribute('aria-label',k.label);k.options.forEach((t,i)=>{el('option',s,t).value=i});s.onchange=()=>choose(j,+s.value);show.push(()=>{s.value=at[j]})}
  else{const g=el('span',b);g.className='set';const B=k.options.map((t,i)=>{const q=el('button',g,t);q.onclick=()=>choose(j,i);return q});show.push(()=>B.forEach((q,i)=>{q.classList.toggle('on',i===at[j]);q.disabled=!near(j,i)}))}});
if(K.some(k=>k.kind==='slider')){const b=el('button',el('div',box),'fixed axes');b.title='keep the axis limits of the largest run, or fit them to each run';b.classList.add('on');b.parentNode.className='knob';b.onclick=()=>{fixed=!fixed;b.classList.toggle('on',fixed);update()}}
// the closest stored run with option i of knob j: first with the other knobs as they are, then with any
function near(j,i){const a=at.slice();a[j]=i;if(has(a))return a;let best=null,d=1e9;for(const k in R){const c=k.split(',').map(Number);if(c[j]!==i)continue;const e=c.reduce((s,v,q)=>s+Math.abs(v-at[q]),0);if(e<d){d=e;best=c}}return best}
function choose(j,i){const a=near(j,i);if(a){a.forEach((v,q)=>at[q]=v);update()}}
function largest(){const j=K.findIndex(k=>k.kind==='slider'),m=[];K[j].options.forEach((_,i)=>{const a=at.slice();a[j]=i;if(!has(a))return;const r=run(a),y=[...r.loads.map(v=>[v]),...r.outputs.map(o=>o[REF]?[o[REF]]:Object.values(o))];y.forEach((v,q)=>{m[q]=m[q]||[0,0];for(const u of v)for(const x of u){if(x<m[q][0])m[q][0]=x;if(x>m[q][1])m[q][1]=x}})});return m}
function update(){show.forEach(f=>f());const r=run(at),d=structuredClone(SHELL),c=(name,y)=>({name,x:r.time,y}),nl=@@NL@@,span=fixed&&K.some(k=>k.kind==='slider')?largest():null,lim=q=>{const[a,b]=q,e=.06*(b-a||1);return[a<0?a-e:0,b+e]};
  const P=d.panels.filter(p=>p.load!=null);for(const p of P){p.curves=p.load.map(i=>c(p.names[p.load.indexOf(i)],r.loads[i]));if(span){const q=p.load.map(i=>span[i]);p.ylim=lim([Math.min(...q.map(v=>v[0])),Math.max(...q.map(v=>v[1]))])}}
  d.panels.filter(p=>p.output!=null).forEach(p=>{p.curves=Object.entries(r.outputs[p.output]).map(([m,y])=>c(m,y));if(r.outputs[p.output][REF])p.cap=REF;if(span)p.ylim=lim(span[nl+p.output])});
  const E=d.panels.find(p=>p.error);if(E){const o=r.outputs[0];E.curves=o[REF]?Object.keys(o).filter(m=>m!==REF).map(m=>({...c(m,createViewer.runningError(r.time,o[REF],o[m],PERIOD)),legend:false})):[];if(!E.curves.length)E.texts=[{fx:.5,fy:.5,text:ABSENT+': no error to show',align:'center',color:'ink3'}]}
  for(const p of d.panels)p.xlim=[r.time[0],r.time[r.n-1]];V.setData(d);
  read.innerHTML='';const many=r.errors&&Object.keys(r.errors).length>1;for(const[o,e]of Object.entries(r.errors||{}))for(const[m,v]of Object.entries(e)){const s=el('span',read),i=el('i',s);i.style.background=@@COLOURS@@[m]||'#8a8a96';s.append(m+(many?', '+o:'')+' ');el('b',s,say(v))}
  if(!r.errors)el('span',read,ABSENT).className='why';else el('span',read,'relative error over the whole record').className='why';if(r.text)el('span',read,r.text).className='why'}
update();
"""

COLOURS = {"reduced model": "#a56bc6", "identified model": "#a56bc6", "load projected": "#4063d8"}


def explore(out, title, meta, knobs, runs, note="", xlabel="time (s)", period=None, reference="full model", absent="no stored full-model run", styles=None, line=ONE_BUILD, limit_kb=500):
    first = next(iter(runs.values())); panels, look, packed = [], {}, {}
    for k, r in runs.items():
        t = np.asarray(r["t"], float); dt = (t[-1] - t[0]) / (len(t) - 1); assert np.abs(t - (t[0] + dt * np.arange(len(t)))).max() < .02 * dt, (k, "times are not uniform")
        e = r.get("errors")
        packed[",".join(map(str, k))] = {"t0": float(f"{t[0]:.9g}"), "dt": float(f"{dt:.9g}"), "n": len(t), "loads": [pack(y) for _, _, y in r["loads"]],
            "outputs": [{m: pack(y) for m, y in sorted(o[2].items(), key=lambda p: rank(p[0]))} for o in r["outputs"]],
            **({"errors": {o: {m: float(f"{v:.4g}") for m, v in q.items()} for o, q in e.items()}} if e else {}), **({"text": r["text"]} if r.get("text") else {})}
    for i, (name, label, _) in enumerate(first["loads"]):
        look[name] = {"width": 1.5, **LOADS[i % len(LOADS)]}; p = next((p for p in panels if p["ylabel"] == label), None)
        if p: p["load"].append(i); p["names"].append(name)
        else: panels.append({"row": len(panels), "h": .75, "ylabel": label, "load": [i], "names": [name], "curves": []})
    models = []
    for r in runs.values():
        for o in r["outputs"]: models += [m for m in o[2] if m not in models]
    for i, (name, label, _) in enumerate(first["outputs"]): panels.append({"row": len(panels), "h": 1.2, "ylabel": heading(name, label), "output": i, "curves": []})
    if period and any(reference in o[2] for r in runs.values() for o in r["outputs"]):
        name = first["outputs"][0][0]; what = (f" of {name}" if name.startswith("sensor") else f" of the {name}") if len(first["outputs"]) > 1 else ""
        panels.append({"row": len(panels), "h": .95, "ylabel": f"relative error{what}, moving window of one period", "yscale": "log", "yformat": "percent", "decades": 4, "error": True, "curves": [], "optional": True})
    for p in panels: p.update(share="t", xlabel=xlabel)
    data = {"title": title, "meta": meta, "note": (line + " " + note).strip(), "labels": "top", "hover": "x", "xpad": 0, "arrays": [], "tabs": [], "panels": panels,
            "styles": {**{m: {**style_of(m), **(styles or {}).get(m, {})} for m in sorted(models, key=rank)}, **look}}
    for k in knobs: k.setdefault("start", 0)
    j = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    js = JS
    for a, b in (("KNOBS", knobs), ("RUNS", packed), ("REF", reference), ("PERIOD", period), ("ABSENT", absent), ("NL", len(first["loads"])), ("COLOURS", COLOURS)): js = js.replace(f"@@{a}@@", j(b))
    return render(data, out, title, controls='<div class="knobs"></div><div class="read" aria-live="polite"></div>', css=CSS, js=js, limit_kb=limit_kb)
