"""Saves a point cloud as a standard PLY file and as a web page that shows it in 3D."""
import json
from pathlib import Path

import numpy as np

from .plots import POWER_MAP


def colours(points):
    """Light blue is low, dark blue is high. Percentiles, so that single outliers do not matter."""
    low, high = np.percentile(points[:, 2], (2, 98))
    share = np.clip((points[:, 2] - low) / max(high - low, 1e-6), 0, 1)
    return (POWER_MAP(0.25 + 0.75 * share)[:, :3] * 255).astype(int)


def save_ply(path, points, rgb):
    """Opens in CloudCompare, MeshLab or Blender. Metres, z up."""
    head = ["ply", "format ascii 1.0", "comment metres, z up", f"element vertex {len(points)}"]
    head += [f"property float {c}" for c in "xyz"] + [f"property uchar {c}" for c in ("red", "green", "blue")] + ["end_header"]
    rows = [f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}" for (x, y, z), (r, g, b) in zip(points, rgb)]
    Path(path).write_text("\n".join(head + rows) + "\n")


def save_page(path, points, rgb, track, title, outline=(), seen=None, times=None):
    """track: (n, 3) path of the phone, one row per chirp. outline: lines to compare with, pairs of 3D points.
    For the replay: seen, the time of every point, and times, the time of every row of track (s)."""
    data = {"seen": [] if seen is None else np.round(seen, 1).tolist(),
            "times": [] if times is None else np.round(times[::5], 1).tolist(), "points": np.round(points, 3).tolist(), "colours": np.asarray(rgb).tolist(),
            "track": np.round(track[::5], 3).tolist(), "outline": np.round(np.array(outline), 3).tolist()}
    text = PAGE.replace("TITLE", title).replace("DATA", json.dumps(data, separators=(",", ":")))
    Path(path).write_text(text)


def box_outline(size):
    """The twelve edges of a box from the origin."""
    corners = np.array([[x, y, z] for x in (0, size[0]) for y in (0, size[1]) for z in (0, size[2])], float)
    return [(a, b) for i, a in enumerate(corners) for b in corners[i + 1:] if np.sum(np.abs(a - b) > 1e-9) == 1]


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TITLE</title><style>
body{margin:0;font:15px system-ui,sans-serif;color:#191919;background:#fff;height:100vh;display:flex;flex-direction:column}
header{padding:12px 20px;display:flex;flex-wrap:wrap;gap:8px 24px;align-items:center;border-bottom:1px solid #e7e7e7}
h1{font-size:17px;margin:0}label{display:flex;gap:8px;align-items:center}button{font:inherit;padding:2px 12px;border:1px solid #c2c2c2;border-radius:6px;background:#fff}canvas{flex:1;min-height:0;width:100%;cursor:grab;touch-action:none}
</style></head><body><header><h1>TITLE</h1><span id="count"></span>
<label>Hide above <input id="cut" type="range" min="0" max="100" value="100"><output id="cutValue"></output></label>
<label id="replay">Scan up to <input id="time" type="range" min="0" max="1000" value="1000"><output id="timeValue"></output></label>
<label><input id="track" type="checkbox" checked>Path of the phone</label>
<span><button data-v="-0.6,0.55">3D</button> <button data-v="0,1.5708">Above</button> <button data-v="0,0">Side</button></span>
<span>Drag to turn, scroll or pinch to zoom. Dark points are high up. Grid: 1 m, below the lowest points, not the floor.</span></header><canvas id="view"></canvas>
<script>
const D=DATA, c=document.getElementById('view'), g=c.getContext('2d');
// Fit the view to the middle 98 % of the points, so that single strays do not shrink the room.
const part=(i,q)=>{const v=D.points.map(p=>p[i]).sort((a,b)=>a-b);return v[Math.floor(q*(v.length-1))]};
const ends=D.outline.flat().concat(D.track), edge=(i,q,f)=>f(part(i,q),...ends.map(p=>p[i]));
const lo=[0,1,2].map(i=>edge(i,.01,Math.min)), hi=[0,1,2].map(i=>edge(i,.99,Math.max)), highest=Math.max(hi[2],...D.points.map(p=>p[2]));
const mid=lo.map((v,i)=>(v+hi[i])/2), size=Math.hypot(...hi.map((v,i)=>v-lo[i]));
let turn=-0.6, tilt=0.55, zoom=1;
const cut=document.getElementById('cut'), track=document.getElementById('track'), time=document.getElementById('time');
if(!D.seen.length)document.getElementById('replay').style.display='none';
function project(p){const x=p[0]-mid[0],y=p[1]-mid[1],z=p[2]-mid[2],a=x*Math.cos(turn)-y*Math.sin(turn),b=x*Math.sin(turn)+y*Math.cos(turn);
 const depth=b*Math.cos(tilt)-z*Math.sin(tilt), up=b*Math.sin(tilt)+z*Math.cos(tilt), s=Math.min(c.width,c.height*1.2)/size*zoom*(2.5*size/(2.5*size+depth));
 return [c.width/2+a*s,c.height/2-up*s,depth]}
function line(a,b){const p=project(a),q=project(b);g.beginPath();g.moveTo(p[0],p[1]);g.lineTo(q[0],q[1]);g.stroke()}
function draw(){const k=devicePixelRatio;c.width=c.clientWidth*k;c.height=c.clientHeight*k;
 const top=lo[2]+(highest-lo[2])*cut.value/100;document.getElementById('cutValue').textContent=top.toFixed(1)+' m';
 const until=D.seen.length?D.times[D.times.length-1]*time.value/1000:0;document.getElementById('timeValue').textContent=Math.round(until)+' s';
 g.lineWidth=k*.6;g.strokeStyle='#e7e7e7';const x0=Math.floor(lo[0]),x1=Math.ceil(hi[0]),y0=Math.floor(lo[1]),y1=Math.ceil(hi[1]);
 for(let x=x0;x<=x1;x++)line([x,y0,lo[2]],[x,y1,lo[2]]);for(let y=y0;y<=y1;y++)line([x0,y,lo[2]],[x1,y,lo[2]]);
 g.lineWidth=k;g.strokeStyle='#c2c2c2';D.outline.forEach(e=>line(e[0],e[1]));
 const shown=D.points.map((p,i)=>[project(p),D.colours[i],p[2],D.seen.length?D.seen[i]:0]).filter(p=>p[2]<=top&&p[3]<=until).sort((a,b)=>b[0][2]-a[0][2]);
 for(const [p,f] of shown){g.fillStyle=`rgb(${f})`;g.beginPath();g.arc(p[0],p[1],2.2*k*Math.sqrt(zoom),0,7);g.fill()}
 if(track.checked){g.strokeStyle='#f47230';g.lineWidth=1.5*k;g.beginPath();D.track.filter((t,i)=>!D.seen.length||D.times[i]<=until).forEach((t,i)=>{const p=project(t);i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1])});g.stroke()}
 document.getElementById('count').textContent=shown.length+' points'}
const down=new Map();let spread=0;const apart=()=>{const [a,b]=[...down.values()];return Math.hypot(a[0]-b[0],a[1]-b[1])};
c.onpointerdown=e=>{down.set(e.pointerId,[e.clientX,e.clientY]);c.setPointerCapture(e.pointerId);if(down.size==2)spread=apart()};
c.onpointerup=c.onpointercancel=e=>down.delete(e.pointerId);
c.onpointermove=e=>{const last=down.get(e.pointerId);if(!last)return;down.set(e.pointerId,[e.clientX,e.clientY]);
 if(down.size==2){const now=apart();zoom=Math.max(.3,Math.min(12,zoom*now/spread));spread=now}
 else{turn+=(e.clientX-last[0])/150;tilt=Math.max(-1.5708,Math.min(1.5708,tilt+(e.clientY-last[1])/150))}draw()};
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{[turn,tilt]=b.dataset.v.split(',').map(Number);zoom=1;draw()});
c.onwheel=e=>{e.preventDefault();zoom=Math.max(.3,Math.min(12,zoom*Math.exp(-e.deltaY/500)));draw()};
cut.oninput=time.oninput=track.onchange=window.onresize=draw;draw();
</script></body></html>
"""
