"use strict";
const el = id => document.getElementById(id);
const defaultScene = JSON.parse(el("data").textContent);
const series = JSON.parse(el("runs").textContent);
const canvas = el("scene"), ctx = canvas.getContext("2d");
const W = 930, H = 625, rad = Math.PI / 180;
const title = {plant:"전체 계통", core:"노심", duct:"교차덕트", sg:"증기발생기 (SG)", scs:"정지냉각계통"};
const branchNames = {
  inner:"내측 연료", middle:"중간 연료", outer:"외측 연료", average:"평균 연료", hot:"고온 연료",
  fuel_gap:"연료 블록 간극", inner_gap:"내측 반사체 간극", outer_gap:"외측 반사체 간극",
  inner_rods:"내측 제어봉", outer_rods:"외측 제어봉", barrel_gap:"배럴 간극", bypass:"우회 유로",
  inner_cooling:"내측 반사체 냉각로", outer_interface:"외측 반사체 접면", outer_gap_1:"외측 반사체 간극 1", outer_gap_2:"외측 반사체 간극 2"
};
const pathNames = {
  fuel_block:"연료 컴팩트 → 블록", block_outer_reflector:"외측 연료 링 → 외측 반사체",
  outer_permanent:"외측 → 영구 반사체", permanent_barrel:"영구 반사체 → 배럴", permanent_gap_he:"영구 반사체 → 간극 헬륨",
  gap_he_barrel:"간극 헬륨 → 배럴", barrel_riser:"배럴 → 상승관 헬륨", barrel_vessel:"배럴 → 용기 측벽",
  riser_vessel:"상승관 헬륨 → 용기 측벽", side_upper_joint:"중앙 측벽 → 상부 측벽", side_lower_joint:"중앙 측벽 → 하부 측벽",
  side_panel:"용기 측벽 → RCCS 패널", head_panel:"상부 헤드 → RCCS 패널", panel_air:"RCCS 패널 → 공기"
};
const palette = {gas:"#4b818d", cold:"#457a9e", hot:"#bd6d4d", fuel:"#bd733d", block:"#d2a369",
  graphite:"#879b91", steel:"#75899a", panel:"#57a297", scs:"#9374a4", water:"#6c9fbe"};
const materialNames = {gas:"냉각재", cold:"저온측", hot:"고온측", fuel:"컴팩트", block:"블록",
  graphite:"반사체", steel:"벽·열구조", panel:"RCCS", scs:"SCS", water:"2차측"};
const sgNames = {110:"주순환기 토출 플레넘",300:"SG 입구 플레넘",310:"SG 1차측 FSH",
  320:"SG 1차측 EES",330:"SG 출구 플레넘",340:"SG 상승 환형로",350:"주순환기 입구"};
const stops = [[0,49,83,125],[200,68,137,165],[400,121,185,170],[600,235,204,118],[800,226,140,81],[1100,163,53,59]];
let scaleMin=0, scaleMax=1100;
for (const r of Object.values(series.cases)) {
  for (const row of r.cells) {
    scaleMin=Math.min(scaleMin,100*Math.floor(Math.min(...row)/1000));
    scaleMax=Math.max(scaleMax,100*Math.ceil(Math.max(...row)/1000));
  }
}
el("scaleMin").textContent=scaleMin+" °C";el("scaleMax").textContent=scaleMax+" °C";
const params = new URLSearchParams(location.search);
let scope = Object.hasOwn(title, params.get("view")) ? params.get("view") : "plant";
let mode = params.get("mode") === "points" ? "points" : "cells";
let which = Object.keys(series.cases)[0], frame = 0, route = "all", selected = "";
let model, cells, devices, parts, indexByName, mesh, sgMesh, sgLanes, sgOffsets;
let hasScs, hasDuct;
let camera, projected, visible, pending = false, dragging, timer;
const run = () => series.cases[which];
const times = () => run().times || series.times;
const isCrossDuct = k => parts[k].group === "duct" && Object.hasOwn(model.sections,k);
const canShow = k => ({scs:hasScs,duct:hasDuct,sg:sgLanes.length>0})[k] ?? true;
const meshInView = k => scope === "sg" ? sgMesh[k] : mesh[k];
function displayPosition(k, p) {
  return scope === "sg" ? [p[0]+sgOffsets.get(k),p[1],p[2]] : p;
}
const position = k => displayPosition(k,parts[k].point);
const partTitle = k => sgNames[cells[k]?.path] || parts[k].title;
const number = (v, digits=1) => v.toLocaleString("ko-KR", {maximumFractionDigits:digits});
const playbackTime = new Intl.NumberFormat("ko-KR", {minimumFractionDigits:2, maximumFractionDigits:2});
const temp = k => {
  const v = run().cells[frame][indexByName.get(k)];
  return Number.isFinite(v) ? v / 10 : null;
};
function timeLabel(seconds) {
  const unit = series.timeUnit;
  if (unit === "s" || (!unit && seconds < 3600)) return playbackTime.format(seconds) + "초";
  if (unit === "min") return playbackTime.format(seconds / 60) + "분";
  return playbackTime.format(seconds / 3600) + "시간";
}
function branchTitle(k) {
  const label = cells[model.byNode[k][0]].title;
  return k + " · " + (branchNames[label] || label);
}
function inScope(k) {
  const g = parts[k].group;
  return scope === "plant" || scope === "core" && g === "core" ||
         scope === "duct" && isCrossDuct(k) ||
         scope === "sg" && g === "sg" ||
         scope === "scs" && (g === "scs" || k === "130" || k === "230");
}
function isVisible(k) {
  if (!inScope(k) || (devices[k] && mode === "cells")) return false;
  if (scope === "sg") return route === "all" || sgLanes.find(lane=>lane.key===route)?.keys.has(k);
  const c = parts[k];
  if (route === "none") return ["steel","fuel","graphite","panel","block"].includes(c.kind);
  if (route === "joints") return k.startsWith("HS-07");
  if (route === "main") return c.group !== "scs";
  if (route === "scs") return c.group === "scs" || k === "130" || k === "230";
  if (route === "overview") return !model.branches.includes(c.path) || c.path === model.branches[0];
  return route === "all" || c.path === route || ["150","230"].includes(k);
}
function nearest(t) {
  return times().reduce((best, v, i, ts) => Math.abs(v - t) < Math.abs(ts[best] - t) ? i : best, 0);
}
function rgb(t) {
  if (t === null) return [162,171,172];
  t = (t - scaleMin) * 1100 / (scaleMax-scaleMin);
  const i = stops.findIndex(s => t <= s[0]);
  if (i === 0) return stops[0].slice(1);
  if (i < 0) return stops.at(-1).slice(1);
  const a = stops[i-1], b = stops[i], f = (t - a[0]) / (b[0] - a[0]);
  return a.slice(1).map((v, j) => Math.round(v + (b[j+1] - v) * f));
}
function shade(color, factor) {
  return "rgb(" + color.map(v => Math.min(255, Math.round(v * factor))).join(",") + ")";
}
function materialRgb(k) {
  const color = palette[parts[k].kind] || "#798589";
  return [1,3,5].map(start => parseInt(color.slice(start,start+2),16));
}

// A sector sweeps along its two model faces. Both longitudinal and radial coordinates use metres.
function meshFor(k, cell, sections, showInnerRim=false) {
  const [a,b] = cell.span, [ri,ro] = cell.radii;
  const dx = b[0]-a[0], dz = b[2]-a[2], len = Math.hypot(dx,dz);
  const ux = len ? dz/len : 1, uz = len ? -dx/len : 0;
  const faces = [];
  function point(base, radius, angle) {
    return [base[0]+radius*Math.cos(angle)*ux, base[1]+radius*Math.sin(angle),
            base[2]+radius*Math.cos(angle)*uz];
  }
  function face(vertices, light, outline=[]) {
    const y = vertices.reduce((s,p) => s+p[1],0) / vertices.length;
    faces.push({vertices, light, outline, side:Math.abs(y)<1e-9 ? 0 : Math.sign(y)});
  }
  for (const [t0,t1] of sections) {
    // Include y=0 exactly, even for intact components crossing the common cut plane.
    const breaks = [t0,...(t0<0 && t1>0 ? [0] : []),t1], angles = [t0];
    for (let j=1;j<breaks.length;j++) {
      const start=breaks[j-1], end=breaks[j], n=Math.ceil((end-start)/12);
      for (let i=1;i<=n;i++) angles.push(start+(end-start)*i/n);
    }
    for (let i=0;i<angles.length-1;i++) {
      const u = angles[i]*rad, v = angles[i+1]*rad;
      const A=point(a,ro,u), B=point(a,ro,v), C=point(b,ro,v), D=point(b,ro,u);
      const E=point(a,ri,u), F=point(a,ri,v), G=point(b,ri,v), J=point(b,ri,u);
      if (!len) {face([A,B,F,E],1,[0,1]);continue;}
      const light = .91 + .10*Math.cos((u+v)/2);
      face([A,B,C,D],light,[2,3]);
      if (ri === ro) continue;
      if (ri > 0) face([E,F,G,J],light*.92,showInnerRim ? [2,3] : []);
      const rim = isCrossDuct(k) ? [0,1] : [];
      face([D,C,G,J],1.05,rim);
      face([A,B,F,E],.9,rim);
    }
    if (!len || ri===ro) continue;
    if (ri===0 && t0===0 && t1===180) {
      face([point(a,ro,0),point(b,ro,0),point(b,ro,Math.PI),point(a,ro,Math.PI)],1,[0,1,2,3,0]);
    } else {
      for (const t of [t0,t1]) {
        const angle=t*rad;
        face([point(a,ro,angle),point(b,ro,angle),point(b,ri,angle),point(a,ri,angle)],1,[0,1,2,3,0]);
      }
    }
  }
  const middle = a.map((v,i)=>(v+b[i])/2);
  // Anchor leaders on a retained face. Node mode keeps its original point coordinates.
  function anchor(side) {
    if (!model.sections[k]) return cell.point;
    const lo=sections[0][0], hi=sections.at(-1)[1];
    let angle=lo===0 ? 0 : hi===180 ? 180 : (lo+hi)/2;
    if (lo===0 && hi===180) {
      if (isCrossDuct(k)) angle=cell.kind==="steel" ? 180 : 0;
      else angle=side*camera.cy>=0 ? 0 : 180;
    }
    const radius=isCrossDuct(k) && ri===0 ? 0 : (ri+ro)/2;
    return point(middle,radius,angle*rad);
  }
  return {faces,anchor};
}
function prepareModel() {
  const layout = series.layouts?.[run().layout];
  const next = layout?.scene || defaultScene;
  if (model === next) return;
  model=next; ({cells,devices}=model);
  parts={...cells,...devices};
  indexByName=new Map((layout?.names || series.names).map((k,i)=>[k,i]));
  hasScs=Object.values(cells).some(c=>c.group==="scs");
  hasDuct=Object.keys(cells).some(isCrossDuct);
  mesh=Object.fromEntries(Object.entries(cells).map(([k,c])=>[k,meshFor(k,c,model.sections[k] || [c.angles])]));
  sgMesh={}; sgLanes=[]; sgOffsets=new Map();
  const sgKeys=Object.keys(parts).filter(k=>parts[k].group==="sg");
  const wallLayers=[...new Set(sgKeys.filter(k=>k.startsWith("HS-13.")).map(k=>k.split(".")[2]))].sort((a,b)=>a-b);
  const groups=[
    ["sg-plenums","플레넘",k=>["110","300","330","350","100"].includes(k)],
    ["sg-primary","1차 헬륨",k=>["310","320"].includes(cells[k]?.path)],
    ["sg-tubes","전열관 벽",k=>k.startsWith("HS-12.")],
    ["sg-secondary","2차측",k=>k.startsWith("500.")],
    ["sg-riser","상승 환형로",k=>cells[k]?.path==="340"],
    ...wallLayers.map(i=>["sg-wall-"+i,"용기벽 "+i,k=>k.startsWith("HS-13.") && k.endsWith("."+i)]),
    ["sg-other","기타 SG 셀",k=>!sgOffsets.has(k)]
  ];
  let left=0;
  for (const [key,label,accepts] of groups) {
    const keys=sgKeys.filter(accepts);
    if (!keys.length) continue;
    const shapes=keys.filter(k=>cells[k]);
    const radius=Math.max(1,...shapes.map(k=>cells[k].radii[1]));
    const x=left+radius;
    sgLanes.push({key,x,label,keys:new Set(keys)}); left=x+radius+.75;
    for (const k of keys) {
      const base=cells[k]?.span[0] || devices[k].point;
      // The circulator and its inlet share an elevation.
      sgOffsets.set(k,x-base[0]+(devices[k] ? .85 : 0));
      if (cells[k]) sgMesh[k]=meshFor(k,cells[k],[[0,180]],true);
    }
  }
  if (!canShow(scope)) {scope="plant"; route="all";}
  if (!routeOptions().some(([key])=>key===route)) route="all";
  gridButtons=[];el("channels").replaceChildren();
}
function rotate([x,y,z]) {
  const {cy,sy,ce,se} = camera;
  const far = sy*x + cy*y;
  return [cy*x-sy*y, ce*z+se*far, se*z-ce*far];
}
function orient(yaw, elev) {
  Object.assign(camera,{yaw,elev,cy:Math.cos(yaw),sy:Math.sin(yaw),ce:Math.cos(elev),se:Math.sin(elev)});
  projected = null;
}
function resetCamera() {
  camera = {zoom:1};
  const angles = {plant:[-.26,.18],core:[-.16,.16],duct:[-.55,.20],sg:[0,.12],scs:[-.60,.24]};
  orient(...angles[scope]);
  const low = [Infinity,Infinity,Infinity], high = low.map(() => -Infinity);
  function include(p) {
    for (let j=0; j<3; j++) {low[j]=Math.min(low[j],p[j]); high[j]=Math.max(high[j],p[j]);}
  }
  const lane=scope==="sg" && sgLanes.find(lane=>lane.key===route);
  for (const k of lane ? lane.keys : Object.keys(parts).filter(inScope)) {
    include(position(k));
    for (const face of meshInView(k)?.faces || []) {
      for (const p of face.vertices) include(displayPosition(k,p));
    }
  }
  camera.center = low.map((v,i) => (v+high[i])/2);
  let xMax=0, yMax=0;
  for (const x of [low[0],high[0]]) for (const y of [low[1],high[1]]) for (const z of [low[2],high[2]]) {
    const q = rotate([x-camera.center[0],y-camera.center[1],z-camera.center[2]]);
    xMax=Math.max(xMax,Math.abs(q[0])); yMax=Math.max(yMax,Math.abs(q[1]));
  }
  camera.scale = Math.min((W-(scope==="sg"?112:210))/(2*xMax || 1),(H-86)/(2*yMax || 1));
  camera.top=high[2];
}
function project(p) {
  const [x,y,depth] = rotate(p.map((v,i) => v-camera.center[i]));
  const s = camera.scale*camera.zoom;
  return [W*.5+x*s,H*.49-y*s,depth];
}
function path2d(points, close=false) {
  const p = new Path2D();
  points.forEach(([x,y],i) => i ? p.lineTo(x,y) : p.moveTo(x,y));
  if (close) p.closePath();
  return p;
}
function sceneItems() {
  const items = [];
  if (mode === "cells") {
    for (const k of visible) {
      for (const f of meshInView(k).faces) {
        const q = f.vertices.map(p=>project(displayPosition(k,p)));
        items.push({k,type:"face",side:f.side,z:q.reduce((s,p) => s+p[2],0)/q.length,shape:path2d(q,true),
                    edge:f.outline.length ? path2d(f.outline.map(i => q[i])) : null,light:f.light});
      }
    }
    // A ray from the open side encounters the cut face before any retained shell.
    // Paint each half-space separately so long curved panels cannot cover that face.
    const direction = Math.sign(camera.cy);
    const solid = k => ["steel","block","fuel","graphite"].includes(cells[k].kind);
    return items.sort((a,b) => direction*(b.side-a.side) ||
      (a.side===0 && b.side===0 ? solid(a.k)-solid(b.k) : 0) || a.z-b.z);
  } else {
    function ports(k) {
      const c=parts[k];
      if (c.inletEnd==null) return [position(k),position(k)];
      const [a,b]=c.span, offset=c.point.map((v,i)=>v-(a[i]+b[i])/2);
      return [c.span[c.inletEnd],c.span[1-c.inletEnd]].map(p=>displayPosition(k,p.map((v,i)=>v+offset[i])));
    }
    const ends = new Map([...visible].map(k=>[k,ports(k)]));
    for (const [a,b,kind] of model.links) {
      if (!visible.has(a) || !visible.has(b)) continue;
      const [from,to] = kind === "neighbor" ? [position(a),position(b)] : [ends.get(a)[1],ends.get(b)[0]];
      const q = [project(from),project(to)];
      items.push({a,b,type:"link",kind,z:(q[0][2]+q[1][2])/2-.02,shape:path2d(q)});
    }
    for (const k of visible) {
      const q = project(position(k));
      if (cells[k]?.inletEnd!=null) {
        items.push({k,type:"pipe",z:q[2]-.01,shape:path2d(ends.get(k).map(project))});
      }
      items.push({k,type:"point",q,z:q[2]+.02});
    }
  }
  return items.sort((a,b) => a.z-b.z);
}
function stroke(points, color, width=1) {
  ctx.strokeStyle=color; ctx.lineWidth=width; ctx.stroke(path2d(points));
}
function scaleGrid() {
  const s = camera.scale*camera.zoom;
  const nice = [0.05,.1,.2,.5,1,2,5,10,20,50,100];
  const step = nice.find(v => v*s*camera.ce >= 55) || 100;
  ctx.font='12px Consolas, monospace'; ctx.fillStyle="#547071"; ctx.textAlign="left";
  ctx.fillText("z (m)",14,20);
  const [x,y,z] = camera.center;
  const radius = H/(s*camera.ce);
  for (let n=Math.floor((z-radius)/step); n<=(z+radius)/step; n++) {
    const py=project([x,y,n*step])[1];
    if (py<32 || py>H-30) continue;
    stroke([[45,py],[W-14,py]],"#e5ebe6");
    ctx.fillText(number(n*step,2),13,py+4);
  }
  const length = nice.find(v => v*s >= 62) || 100, x0=60, y0=H-19;
  stroke([[x0,y0-5],[x0,y0],[x0+s*length,y0],[x0+s*length,y0-5]],"#4e6767",1.5);
  ctx.fillText(number(length,2)+" m",x0,y0-8);
}
function callouts() {
  if (scope === "sg") {
    ctx.font='600 13px "Malgun Gothic",sans-serif';ctx.textAlign="center";
    ctx.fillStyle="#28484a";
    for (const {x,label,key} of sgLanes) {
      if (route!=="all" && key!==route) continue;
      const [px,py]=project([x,0,camera.top]);
      ctx.fillText(label,px,py-16);
    }
    return;
  }
  const middle = path => model.byNode[path]?.[Math.floor(model.byNode[path].length/2)];
  const total = path => number((model.byNode[path] || []).reduce((sum,k)=>sum+cells[k].length,0),3)+" m";
  const branch = model.branches.find(p => cells[model.byNode[p][0]].kind === "gas");
  const entries = scope === "plant" ? [
    ["150","150  상부 플레넘",-1,-16], [middle(branch),"노심 연료·우회 유로",-1,-10],
    [middle("400"),"400  정지냉각기 "+total("400"),-1,30], [middle("240"),"120 / 240  동축 덕트 "+total("240"),1,30],
    ["350","350  주순환기 입구",1,-23], [middle("320"),"320  증기발생기",1,20]
  ] : scope === "core" ? [
    ["150","150  상부 플레넘",-1,-16], ["RCCS.panel","RCCS 패널",1,-45],
    [middle(branch),"연료 유로",-1,4], [middle("140"),"140  상승관 "+total("140"),1,12],
    ["230","230  하부 플레넘",-1,15], ["HS-07.1","HS-07  용기 측벽",1,38]
  ] : scope === "duct" ? [
    [model.byNode["240"]?.[0],"240  고온관 (hot leg)",-1,-30],
    [model.byNode["120"]?.[0],"120  저온 환형로 (cold leg)",1,42],
    ["HS-11.2.1","HS-11  덕트 벽",1,-42]
  ] : [["230","230  하부 플레넘",-1,-25],["130","130  원자로 입구",1,4],
       [model.byNode["400"]?.[0],"400  헬륨 셸 "+total("400"),1,30],
       ["410","410  순환기",-1,30],["420","420  차단밸브",-1,2]];
  const occupied = {1:[], "-1":[]};
  for (const [k,label,side,dy] of entries) {
    if (!visible.has(k)) continue;
    const [px,py]=project(mode==="cells" ? mesh[k].anchor(side) : position(k));
    if (px<35 || px>W-24 || py<24 || py>H-24) continue;
    const tx = side<0 ? Math.min(px-18,W*.30) : Math.max(px+18,W*.71);
    let ty=Math.max(28,Math.min(H-42,py+dy));
    for (const prev of occupied[side].sort((a,b)=>a-b)) if (Math.abs(prev-ty)<22) ty=prev+22;
    occupied[side].push(ty);
    stroke([[px,py],[tx-side*10,ty],[tx,ty]],"#71837c",.9);
    ctx.font='600 13px "Malgun Gothic",sans-serif'; ctx.textAlign=side<0?"right":"left";
    ctx.strokeStyle="#fdfcf7"; ctx.lineWidth=4; ctx.lineJoin="round";
    ctx.strokeText(label,tx+side*4,ty+4); ctx.fillStyle="#28484a"; ctx.fillText(label,tx+side*4,ty+4);
  }
  ctx.textAlign="left";
}
function draw() {
  pending=false;
  const width=Math.round(canvas.clientWidth*Math.min(devicePixelRatio || 1,2));
  if (!width) return;
  const height=Math.round(width*H/W);
  if (canvas.width!==width || canvas.height!==height) {canvas.width=width; canvas.height=height;}
  ctx.setTransform(width/W,0,0,height/H,0,0); ctx.fillStyle="#fdfcf7"; ctx.fillRect(0,0,W,H);
  scaleGrid();
  projected ||= sceneItems();
  const temperature=el("paint").value==="temperature", colors={};
  for (const k of visible) colors[k]=temperature && cells[k] ? rgb(temp(k)) : materialRgb(k);
  for (const item of projected) {
    const k=item.k, active=k && k===selected;
    if (item.type==="face") {
      ctx.fillStyle=shade(colors[k],item.light); ctx.fill(item.shape);
      // Cover antialias seams within a cell and mark its axial and cut boundaries.
      ctx.strokeStyle=ctx.fillStyle; ctx.lineWidth=.48; ctx.stroke(item.shape);
      if (item.edge) {
        ctx.strokeStyle=active?"#133c43":scope==="sg"?"rgba(30,59,62,.56)":"rgba(54,66,60,.38)";
        ctx.lineWidth=active?2.1:scope==="sg"?.95:.65;ctx.stroke(item.edge);
      }
    } else if (item.type==="pipe") {
      ctx.strokeStyle=shade(colors[k],.83);ctx.lineWidth=active?3.8:2;ctx.stroke(item.shape);
    } else if (item.type==="link") {
      ctx.strokeStyle=item.kind==="neighbor"?"#b3beb7":"#526e77";
      ctx.lineWidth=item.a===selected || item.b===selected?2.5:item.kind==="neighbor"?.8:1.35;
      ctx.setLineDash(item.kind==="junction"?[3.5,3]:[]); ctx.stroke(item.shape); ctx.setLineDash([]);
    } else {
      const [x,y]=item.q, r=devices[k]?5:scope==="scs"?6:scope==="core"?3.35:3;
      ctx.beginPath(); ctx.arc(x,y,r,0,2*Math.PI);
      ctx.fillStyle=devices[k]?"#fdfcf7":shade(colors[k],1); ctx.fill();
      ctx.strokeStyle=devices[k]?"#52636b":"#455656"; ctx.lineWidth=devices[k]?1.7:.5; ctx.stroke();
    }
  }
  if (route==="joints" && mode==="cells") {
    for (const z of model.joints) {
      const r=model.vesselRadius, arc=Array.from({length:41},(_,i)=>project([r*Math.cos(Math.PI*i/40),r*Math.sin(Math.PI*i/40),z]));
      stroke(arc,"#fff4b5",4); stroke(arc,"#ac661b",1.8);
    }
  }
  if (mode==="points" && selected && visible.has(selected)) {
    const [x,y]=project(position(selected));ctx.beginPath();ctx.arc(x,y,8,0,2*Math.PI);ctx.strokeStyle="#123b42";ctx.lineWidth=2;ctx.stroke();
  }
  if (el("labels").checked) callouts();
}
function redraw() {if (!pending) {pending=true;requestAnimationFrame(draw);}}

function pair(parent,label,value) {
  const row=document.createElement("div"), b=document.createElement("b");
  row.className="pair"; b.textContent=value; row.append(label,b);parent.append(row);
}
function sparkline() {
  const ts=times(), chosen=cells[selected];
  const vs=chosen?run().cells.map(row=>row[indexByName.get(selected)]/10):run().metrics.map(row=>row[3]-273.15);
  const lo=Math.floor(Math.min(...vs)), hi=Math.max(lo+1,Math.ceil(Math.max(...vs)));
  const x=i=>6+488*(ts[i]-ts[0])/(ts.at(-1)-ts[0] || 1), y=v=>40-36*(v-lo)/(hi-lo);
  el("tracePeriod").textContent=(chosen?selected:"용기 최고온도")+" · "+lo+"–"+hi+" °C";
  const line=vs.map((v,i)=>(i?"L":"M")+x(i).toFixed(2)+" "+y(v).toFixed(2)).join(" ");
  el("trace").innerHTML='<path d="'+line+'" fill="none" stroke="#477c80" stroke-width="2.2"/><line x1="'+x(frame)+'" x2="'+x(frame)+'" y1="0" y2="43" stroke="#a3663c"/><circle cx="'+x(frame)+'" cy="'+y(vs[frame])+'" r="3.2" fill="#985330"/>';
}
function cellInfo() {
  const c=parts[selected];
  el("cellName").textContent=c ? selected+" · "+partTitle(selected) : "온도를 확인할 셀을 선택하세요.";
  el("cellTemp").textContent=cells[selected] ? number(temp(selected))+" °C" : "";
  let detail="";
  if (cells[selected]) {
    const [a,b]=c.span, z=(a[2]+b[2])/2;
    const length=c.length!=null ? " · 셀 길이 "+number(c.length,4)+" m" : "";
    detail="중심 고도 "+number(z,4)+" m"+length+" · 단면 반경 "+c.radii.map(v=>number(v,4)).join("–")+" m"+(c.detail?" · "+c.detail:"");
  } else if (c) detail="독립 온도 상태가 없는 무체적 장치 · 설치 위치 추정";
  el("cellDetail").textContent=detail;
  sparkline();
}
let gridButtons=[];
function updateGrid() {
  if (!el("flatMap").open) return;
  if (!gridButtons.length) {
    const table=el("channels"), head=table.createTHead().insertRow(), body=table.createTBody();
    for (const label of ["고도 (m)",...model.branches.map(branchTitle)]) {
      const th=document.createElement("th");th.textContent=label;head.append(th);
    }
    model.byNode[model.branches[0]].forEach((first,i)=>{
      const row=body.insertRow();row.insertCell().textContent=number(cells[first].point[2],3);
      for (const branch of model.branches) {
        const k=model.byNode[branch][i], bt=document.createElement("button");
        bt.onclick=()=>{scope="core";route=branch;selected=k;resetCamera();refreshView();canvas.scrollIntoView({block:"center"});};
        row.insertCell().append(bt);gridButtons.push([k,bt]);
      }
    });
  }
  for (const [k,bt] of gridButtons) {
    const t=temp(k), c=rgb(t);
    bt.textContent=number(t);bt.title=k+" · "+number(t)+" °C";bt.style.backgroundColor=shade(c,1);
    bt.style.color=c[0]*.21+c[1]*.72+c[2]*.07>140?"#193338":"white";
  }
}
function updateTime() {
  // 슬라이더에서 선택한 시각의 저장값을 읽는다. 화면에서는 출력을 MW로, 절대온도를 °C로 바꾸어 표시한다.
  const ts=times(), sample=run().metrics[frame], paths=run().paths?.[frame];
  el("slider").max=ts.length-1;el("slider").value=frame;
  el("slider").disabled=el("play").disabled=ts.length<2;
  const label=timeLabel(ts[frame]);
  el("time").textContent=el("time").title=label;
  el("slider").setAttribute("aria-valuetext",label);
  const status=el("status");status.replaceChildren();
  pair(status,"노심 출력",number(sample[0]/1e6,3)+" MW");pair(status,"RCCS 방열",number(sample[1]/1e6,3)+" MW");
  pair(status,"연료 중심 최고",number(sample[2]-273.15)+" °C");pair(status,"용기 최고",number(sample[3]-273.15,2)+" °C");
  if (run().scs) {
    const [power,flow,open]=run().scs[frame];
    pair(status,"SCS 방열",number(power/1e6,2)+" MW");pair(status,"SCS 유량",number(flow,2)+" kg/s");pair(status,"차단밸브 개도",number(open*100)+" %");
  }
  el("pathsBox").hidden=!paths;el("pathRows").replaceChildren();el("heatNow").replaceChildren();
  if (paths) {
    for (const [key,values] of Object.entries(paths)) {
      const row=el("pathRows").insertRow();
      for (const v of [pathNames[key]||key,number(values[0]/1000),values[2]===null?"—":number(values[2])]) row.insertCell().textContent=v;
    }
    for (const k of ["barrel_vessel","side_panel","panel_air"]) if (paths[k]) pair(el("heatNow"),pathNames[k],number(paths[k][0]/1000)+" kW");
  }
  cellInfo();updateGrid();redraw();
}
function updateCaseControls() {
  const r=run(), menu=el("peakJump");
  el("peakNav").hidden=!r.peakHours;
  if (r.peakHours) {
    const peaks=[["INL 2010 연료",42],["INL 2010 용기",84],["선택 사례 연료",r.peakHours[0]],["선택 사례 용기",r.peakHours[1]]];
    if (r.reheatHour!=null) peaks.push(["선택 사례 연료 재가열",r.reheatHour]);
    menu.replaceChildren(new Option("저장 시각으로 이동",""));
    for (const [name,h] of peaks) menu.add(new Option(name+" · "+number(h)+" h",h));
  }
  el("caseNote").hidden=!r.note;
  el("caseNote").textContent=r.note || "";
}
function showColorKey() {
  const byTemp=el("paint").value==="temperature", key=el("materialsKey");
  el("colorKey").hidden=!byTemp;
  key.hidden=byTemp;
  key.replaceChildren();
  if (byTemp) return;
  for (const kind of new Set([...visible].filter(k=>cells[k]).map(k=>cells[k].kind))) {
    const label=document.createElement("span"),chip=document.createElement("i");
    chip.style.backgroundColor=palette[kind];label.append(chip,materialNames[kind]);key.append(label);
  }
}
function routeOptions() {
  if (scope==="sg") return [["all","모두"],...sgLanes.map(({key,label})=>[key,label])];
  const options=[["all","모두"],["overview","대표 유로"],["none","구조물만"],["joints","용기 상·하단 접면"],
                 ["main","주냉각 루프"]];
  if (hasScs) options.push(["scs","정지냉각 분기"]);
  return [...options,...model.branches.map(k=>[k,branchTitle(k)])];
}
function refreshView() {
  visible=new Set(Object.keys(parts).filter(isVisible));projected=null;
  if (!visible.has(selected)) selected="";
  for (const k of Object.keys(title)) {
    el(k).disabled=!canShow(k);el(k).setAttribute("aria-pressed",String(k===scope));
  }
  for (const k of ["cells","points"]) el(k).setAttribute("aria-pressed",String(k===mode));
  el("route").replaceChildren(...routeOptions().map(([key,label])=>new Option(label,key)));
  el("route").value=route;el("viewTitle").textContent=title[scope];
  let intro="동축 교차덕트로 원자로와 증기발생기가 연결됩니다.";
  if (!model.byNode["240"] || scope==="core") intro=model.branches.length+"개 노심 유로 · "+model.byNode[model.branches[0]].length+"개 축방향 구간";
  if (scope==="duct") intro="안쪽은 240 고온관, 바깥쪽은 120 저온 환형로입니다. HS-11 벽이 두 유로를 나눕니다.";
  if (scope==="sg") intro="가려진 셀을 확인할 수 있도록 유로·전열관과 용기벽 각 층을 가로로 펼쳤습니다.";
  if (scope==="scs") {
    intro="230 하부 플레넘 → 400 냉각기 → 410 순환기 → 420 차단밸브 → 130 원자로 입구.";
    if (model.scs.tubes) intro+=" 냉각수 관 "+model.scs.tubes+"본의 전개 길이는 본당 "+number(model.scs.length_m)+" m입니다.";
    if (model.scs.water_inlet_K!=null && model.scs.water_kg_s!=null) {
      intro+=" 920 냉각수 입구 조건은 "+number(model.scs.water_inlet_K-273.15)+" °C, "+number(model.scs.water_kg_s)+" kg/s입니다.";
    }
  }
  el("intro").textContent=intro;
  const count=[...visible].filter(k=>cells[k]).length;
  el("routeHelp").textContent=mode==="cells"?"온도 셀 "+count+"개 · 축척 m":"온도 노드 "+count+"개 · 무체적 장치 "+(visible.size-count)+"개";
  showColorKey();
  const captions = {
    plant:hasDuct?"원자로·교차덕트"+(sgLanes.length?"·증기발생기":"")+"의 앞쪽을 절개했습니다. 배관 길이와 고도는 모델 치수입니다.":"원자로 중심축을 지나는 수직 절개면입니다.",
    core:"원자로 중심축을 지나는 수직 절개면입니다. 컴팩트·냉각공·우회로는 같은 높이와 반경에서 대표 부채꼴로 표시합니다.",
    duct:"덕트 중심축을 따라 앞쪽 절반을 절개했습니다. 가운데는 고온 헬륨, 위아래 띠는 같은 저온 환형로의 양쪽 단면입니다.",
    sg:"모델의 고도와 셀 치수를 사용합니다. 열 사이의 가로 간격은 보기용이며 용기벽 번호는 안쪽부터입니다.",
    scs:"각 영역은 계산 셀 하나입니다. 냉각기 길이와 고도는 모델 치수이며, 플레넘은 등가 단면입니다."
  };
  el("cap").textContent=(mode==="cells"?captions[scope]:"유색 선은 유로 셀의 길이, 회색 선은 셀 이웃입니다. 점선은 길이 미지정 접합부, 빈 점은 무체적 장치입니다."+
    (scope==="sg"?" 열 사이의 가로 간격은 보기용입니다.":""))+
    ((run().endpoints ?? series.endpoints)?" 이 결과에 저장된 초기·최종 시각을 표시합니다.":"");
  const list=el("node");list.replaceChildren(new Option("셀·장치 선택",""));
  for (const k of [...visible].sort((a,b)=>a.localeCompare(b,"en",{numeric:true}))) list.add(new Option(k+" · "+partTitle(k),k));
  list.value=selected;updateTime();
}
function stop() {
  clearInterval(timer);timer=null;el("play").textContent="▶ 재생";el("play").setAttribute("aria-pressed","false");
}
function pick(x,y) {
  if (!projected) return;
  let hit;
  if (mode==="points") {
    let best=9;
    for (const it of projected) if (it.type==="point") {
      const dist=Math.hypot(it.q[0]-x,it.q[1]-y);
      if (dist<=best) {best=dist;hit=it.k;}
    }
  } else {
    ctx.save();ctx.resetTransform();
    for (let i=projected.length-1;i>=0;i--) {
      const it=projected[i];
      if (ctx.isPointInPath(it.shape,x,y)) {hit=it.k;break;}
    }
    ctx.restore();
  }
  if (hit) {selected=hit;el("node").value=hit;cellInfo();redraw();}
}
for (const [key,r] of Object.entries(series.cases)) el("case").add(new Option(r.label || key,key));
for (const k of Object.keys(title)) el(k).onclick=()=>{scope=k;route="all";resetCamera();refreshView();};
for (const k of ["cells","points"]) el(k).onclick=()=>{mode=k;refreshView();};
el("reset").onclick=()=>{resetCamera();redraw();};
el("route").onchange=()=>{
  route=el("route").value;
  const previous=scope;
  if (route==="scs") scope="scs";
  if (model.branches.includes(route) || route==="joints" || route==="none" && scope==="scs") scope="core";
  if (route==="main") scope="plant";
  if (scope!==previous || scope==="sg") resetCamera();
  refreshView();
};
el("node").onchange=()=>{selected=el("node").value;cellInfo();redraw();};
el("case").onchange=()=>{
  stop();const t=times()[frame], previous=model;
  which=el("case").value;frame=nearest(t);prepareModel();updateCaseControls();
  if (model===previous) {updateTime();return;}
  resetCamera();refreshView();
};
el("peakJump").onchange=()=>{stop();frame=nearest(Number(el("peakJump").value)*3600);el("peakJump").selectedIndex=0;updateTime();};
el("unfold").onclick=()=>{el("flatMap").open=true;updateGrid();el("flatMap").scrollIntoView({block:"start",behavior:"smooth"});};
el("labels").onchange=redraw;
el("paint").onchange=()=>{showColorKey();redraw();};
el("slider").oninput=()=>{stop();frame=Number(el("slider").value);updateTime();};
el("flatMap").ontoggle=updateGrid;
el("play").onclick=()=>{
  if (timer) {stop();return;}
  if (frame===times().length-1) frame=0;
  el("play").textContent="Ⅱ 정지";el("play").setAttribute("aria-pressed","true");updateTime();
  timer=setInterval(()=>{frame++;updateTime();if(frame===times().length-1)stop();},240);
};
el("trace").onclick=e=>{
  const box=el("trace").getBoundingClientRect(), fraction=Math.max(0,Math.min(1,((e.clientX-box.left)*500/box.width-6)/488));
  stop();frame=nearest(times()[0]+fraction*(times().at(-1)-times()[0]));updateTime();
};
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);dragging=[e.clientX,e.clientY,camera.yaw,camera.elev];};
canvas.onpointermove=e=>{
  if (!dragging) return;
  orient(dragging[2]+(e.clientX-dragging[0])*.008,Math.max(-1.05,Math.min(1.25,dragging[3]+(dragging[1]-e.clientY)*.006)));redraw();
};
canvas.onpointerup=e=>{
  if (dragging && Math.hypot(e.clientX-dragging[0],e.clientY-dragging[1])<4) {
    const b=canvas.getBoundingClientRect();pick((e.clientX-b.left)*W/b.width,(e.clientY-b.top)*H/b.height);
  }
  dragging=null;
};
canvas.onpointercancel=()=>{dragging=null;};
canvas.addEventListener("wheel",e=>{e.preventDefault();camera.zoom=Math.min(6,Math.max(.5,camera.zoom*Math.exp(-e.deltaY*.001)));projected=null;redraw();},{passive:false});
window.addEventListener("resize",redraw);
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop();});
if (params.has("print")) document.body.classList.add("print");
prepareModel();resetCamera();updateCaseControls();refreshView();
