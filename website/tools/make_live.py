#!/usr/bin/env python3
"""make_live.py: the two masses computed in the page. The visitor changes the load; the full model, the reduced model and the load projected are
integrated again by online_model.js, whose runs agree with the package's (check_online_model.js). Viewer code adapted from MORFE.jl's website (MIT licence).

  python tools/make_live.py        writes tutorials/assets/two_masses/live.html from specs/two_masses/online_model.json"""
import json
from pathlib import Path
import numpy as np
from thin import HERE, render

MODEL = HERE / "specs/two_masses/online_model.json"
OUT = HERE.parent / "tutorials/assets/two_masses/live.html"
N = 1900                                                                     # steps: nineteen units of time, about three master periods

CONTROLS = """
<div class="knobs">
 <label>pulse amplitude <input type="range" id="A" min="0" max="1" step="0.01" value="0.2"><output></output></label>
 <label>pulse duration <input type="range" id="D" min="0.4" max="8" step="0.1" value="2"><output></output></label>
 <label>onset time <input type="range" id="S" min="0" max="10" step="0.1" value="0"><output></output></label>
 <label>stiffness change <input type="range" id="B" min="-0.6" max="0.6" step="0.02" value="0"><output></output></label>
 <label>impact impulse <input type="range" id="H" min="-0.4" max="0.4" step="0.02" value="0.2"><output></output></label>
 <span class="act"><button id="hit" title="then click on the figure at the time of the impact">apply an impact</button><button id="again">reset</button></span>
</div>
<div class="read" aria-live="polite"><span><i style="background:#a56bc6"></i>reduced model <b id="eR"></b></span><span><i style="background:#4063d8"></i>load projected <b id="eP"></b></span><span id="say"></span></div>"""

CSS = """
.knobs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px 18px;font-size:12px;color:var(--ink2)}
.knobs label{display:grid;grid-template-columns:11.2em 1fr 3.2em;align-items:center;gap:6px}.knobs input{width:100%;min-width:0;accent-color:var(--purple)}
.knobs output{font:12px var(--mono);color:var(--ink);text-align:right}.act{display:flex;gap:6px;justify-content:flex-end}
.read{display:flex;gap:4px 22px;flex-wrap:wrap;font-size:12.5px;color:var(--ink2);margin-top:6px;align-items:baseline}.read b{font:600 14px var(--mono);color:var(--ink)}
.read i{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:6px}#say{color:var(--ink3)}
@media(max-width:900px){.knobs label{grid-template-columns:1fr 2.7em;gap:0 3px}.knobs input{grid-row:2;grid-column:1/3}.act{align-items:center}}
@media(max-width:560px){.knobs{grid-template-columns:repeat(2,minmax(0,1fr));gap:2px 10px;font-size:11px}.knobs label{grid-template-columns:1fr 2.7em;gap:0 3px}.knobs input{grid-row:2;grid-column:1/3}.knobs output{font-size:10.5px}.act button{padding:3px 6px;font-size:11px}.read{font-size:11.5px;gap:2px 12px}}
"""

JS = r"""
const C0=@@MODEL@@,N=@@N@@,h=C0.h,el=id=>document.getElementById(id),run1=makeReduced(C0.reduced,h),run2=makeReduced(C0.projected,h);
const time=Float64Array.from({length:N+1},(_,k)=>k*h),first={A:.2,D:2,S:0,B:0,H:.2};let hits=[],armed=false,due=false;
const say=v=>!isFinite(v)?'–':v<.0995?(100*v).toPrecision(2)+' %':(100*v).toFixed(0)+' %';
function compute(){due=false;const p={};for(const k in first){p[k]=+el(k).value;el(k).nextElementSibling.textContent=k==='D'||k==='S'?p[k].toFixed(1):p[k].toFixed(2).replace('-','−')}
  const f1=t=>t>p.S&&t<p.S+p.D?p.A*Math.sin(Math.PI*(t-p.S)/p.D)**2:0,f2=t=>t>.5&&t<4.5?p.B*Math.sin(Math.PI*(t-.5)/4)**2:0;
  const load=[f1,f2].map(f=>Float64Array.from({length:2*N+1},(_,k)=>f(k*h/2))),H=hits.map(x=>({...x})).sort((a,b)=>a.step-b.step);
  const F=runFull(C0,h,f1,f2,N,H),r=run1(load,N,H,30),q=run2(load,N,H,30),E=createViewer.relativeError;
  for(const y of [r,q])if(y.stop>=0)for(const o of y.obs)o.fill(NaN,y.stop);
  const all=(y)=>y.stop>=0?Infinity:Math.hypot(...[0,1].map(i=>E(F[i],y.obs[i])*norm(F[i])))/Math.hypot(norm(F[0]),norm(F[1]));
  const quiet=norm(F[0])===0;el('eR').textContent=quiet?'–':say(all(r));el('eP').textContent=quiet?'–':say(all(q));
  el('say').textContent=quiet?'No load is applied: raise the pulse amplitude or apply an impact.':r.stop>=0?`This load is beyond the range of the reduced model, which diverges at t = ${(r.stop*h).toFixed(1)}.`:'relative error over the whole record, both masses';
  const c=(name,y)=>({name,x:time,y}),d=structuredClone(SHELL);d.panels[0].curves=[c('force on mass 1',every(load[0])),c('change of the ground stiffness',every(load[1]))];
  d.panels[0].vlines=H.map(x=>({x:x.step*h,label:'impact '+x.size.toFixed(2).replace('-','−'),color:'green'}));
  for(const i of [0,1])d.panels[1+i].curves=[c('full model',F[i]),c('load projected',q.obs[i]),c('reduced model',r.obs[i])];
  if(quiet)d.panels[3].curves=[];else d.panels[3].curves=[['load projected',q],['reduced model',r]].map(([n,y])=>({...c(n,createViewer.runningError(time,F[0],y.obs[0],C0.T1)),legend:false}));
  V.setData(d)}
const every=a=>Float64Array.from({length:N+1},(_,k)=>a[2*k]),norm=a=>{let s=0;for(const v of a)s+=v*v;return Math.sqrt(s)},SHELL=DATA;
const later=()=>{if(!due){due=true;requestAnimationFrame(compute)}};
for(const k in first)if(k!=='H')el(k).addEventListener('input',later);
el('H').addEventListener('input',()=>{const v=+el('H').value;el('H').nextElementSibling.textContent=v.toFixed(2).replace('-','−');if(hits.length){hits[hits.length-1].size=v;later()}});
const arm=on=>{armed=on;el('hit').classList.toggle('on',on);el('hit').textContent=on?'click its time on the figure':'apply an impact'};
el('hit').onclick=()=>arm(!armed);el('again').onclick=()=>{for(const k in first)el(k).value=first[k];hits=[];arm(false);compute()};
V.onClick=x=>{if(!armed)return;const step=Math.max(0,Math.min(N-1,Math.round(x/h)));hits=hits.filter(q=>q.step!==step);hits.push({step,size:+el('H').value,load:0});arm(false);later()};
compute();
"""


def build(out=OUT):
    t = np.arange(N + 1) * 0.01; zero = [0.0, 0.0]; two = [0.0, float(t[-1])]
    c = lambda *names: [{"name": n, "x": two, "y": zero} for n in names]
    models = ["full model", "load projected", "reduced model"]
    data = {"title": "Two masses, computed as you change the load", "meta": "computed in your browser", "labels": "top", "hover": "x", "xpad": 0, "arrays": [],
            "note": "One reduced model, built once, serves every load. It is accurate for short pulses and for impacts; a pulse that is both strong and long takes it beyond its range of validity.",
            "styles": {"full model": {"color": "ink", "width": 3.2}, "load projected": {"color": "blue", "width": 1.5}, "reduced model": {"color": "purple+12", "width": 1.5},
                       "force on mass 1": {"color": "green", "width": 1.6}, "change of the ground stiffness": {"color": "green+45", "width": 1.6, "dash": "dashed"}},
            "tabs": [], "panels": [
                {"row": 0, "h": .75, "ylabel": "load", "curves": c("force on mass 1", "change of the ground stiffness")},
                {"row": 1, "h": 1.1, "ylabel": "displacement of mass 1", "curves": c(*models), "cap": "full model"},
                {"row": 2, "h": 1.1, "ylabel": "displacement of mass 2", "curves": c(*models), "cap": "full model"},
                {"row": 3, "h": .9, "ylabel": "relative error of mass 1, moving window of one master period", "yscale": "log", "yformat": "percent", "decades": 4, "ylim": [1e-5, 3], "curves": [], "optional": True}]}
    for p in data["panels"]: p.update(share="t", xlabel="time", xlim=two)
    engine = (HERE / "online_model.js").read_text(encoding="utf8").replace('"use strict";', "")
    js = engine + JS.replace("@@MODEL@@", json.dumps(json.loads(MODEL.read_text()), separators=(",", ":"))).replace("@@N@@", str(N))
    return render(data, out, data["title"], controls=CONTROLS, css=CSS, js=js)


if __name__ == "__main__": build()
