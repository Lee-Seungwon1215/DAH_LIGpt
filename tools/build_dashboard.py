"""Build a self-contained HTML dashboard from run_demo results.

Runs the combined + normal scenarios, collects per-tick scores / states / attacks /
actions / metrics, and writes a single standalone `results/dashboard.html` (all data +
CSS + SVG-drawing JS inlined -- opens offline in any browser, no server, no CDN).

Usage:
    python tools/build_dashboard.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import run_demo  # noqa: E402

SCENARIOS = [
    ("scenarios/combined_attack.json", "Combined attack"),
    ("scenarios/normal.json", "Normal mission"),
]


def build_data(scenario_path: str, title: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        res = run_demo.run(scenario_path, results_dir=tmp, verbose=False, explain=False)
    sim_scen = json.loads((ROOT / scenario_path).read_text())
    ticks = [{
        "t": e["t"],
        "pnt": e["scores"]["pnt_trust"],
        "c2": e["scores"]["c2_resilience"],
        "route": e["scores"]["route_integrity"],
        "sensor": e["scores"]["sensor_consistency"],
        "risk": e["scores"]["mission_risk"],
        "state": e["state"],
        "ugv": e["ugv_state"],
        "ev": e["evidence_count"],
        "trig": e["triggers"],
    } for e in res["timeline"]]
    attacks = [{"t": a["t"], "kind": a["kind"], "event": a["event"], "label": a["label"]}
               for a in res["attack_events"]]
    actions = [{"t": a["t"], "action": a["action"], "rule": a["policy_rule"],
                "from": a["state_before"], "to": a["state_after"], "fallback": a["fallback_used"]}
               for a in res["actions"]]
    return {
        "id": sim_scen["scenario_id"],
        "title": title,
        "duration": sim_scen["duration_s"],
        "tick": sim_scen["tick_s"],
        "seed": sim_scen.get("seed"),
        "ticks": ticks,
        "attacks": attacks,
        "actions": actions,
        "metrics": res["metrics"],
    }


def main() -> int:
    datasets = [build_data(path, title) for path, title in SCENARIOS]
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "scenarios": datasets,
    }
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    inner = TEMPLATE.replace("/*__DATA__*/", data_json)
    standalone = (
        "<!doctype html>\n<html lang=\"ko\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "</head>\n<body>\n"
        + inner + "\n</body>\n</html>\n"
    )
    out = ROOT / "results" / "dashboard.html"
    out.write_text(standalone, encoding="utf-8")

    # also emit body-only content for the Artifact tool (which supplies its own <head>/<body>).
    # Kept next to the build script (not in results/) so the submission folder stays clean.
    art = ROOT / "tools" / "_artifact_body.html"
    art.write_text(inner, encoding="utf-8")

    print(f"[dashboard] wrote {out}  ({out.stat().st_size // 1024} KB)")
    print(f"[dashboard] wrote {art}  (body-only, for Artifact)")
    return 0


# --------------------------------------------------------------------------- #
#  HTML body template (styles + markup + SVG-drawing JS). Data is inlined at
#  /*__DATA__*/. No external requests (CSP-safe).
# --------------------------------------------------------------------------- #
TEMPLATE = r"""
<title>UAV-UGV Mission Assurance — Console</title>
<style>
  .console {
    --plane:#0b0d11; --panel:#141821; --panel2:#1b202b; --hair:#272d3a;
    --ink:#eef1f6; --ink2:#aab2c2; --muted:#727a8c; --grid:#212736; --axis:#39414f;
    --accent:#3d8bf0;
    --s-pnt:#3987e5; --s-c2:#199e70; --s-route:#9085e9; --s-sensor:#d95926; --s-risk:#e66767;
    --st-normal:#0ca30c; --st-caution:#fab219; --st-constrained:#ec835a;
    --st-recovery:#3987e5; --st-degraded:#d03b3b; --st-auto:#d03b3b;
    --good:#2fbf4a; --warn:#fab219; --crit:#e5484d;
    --sans: system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
    --mono: ui-monospace,"SF Mono","JetBrains Mono",Menlo,Consolas,monospace;
    background:var(--plane); color:var(--ink); font-family:var(--sans);
    line-height:1.5; padding:24px; min-height:100vh;
    -webkit-font-smoothing:antialiased;
  }
  .console *{box-sizing:border-box;}
  .wrap{max-width:1120px;margin:0 auto;}
  .topbar{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:16px;
    border-bottom:1px solid var(--hair);padding-bottom:16px;margin-bottom:20px;}
  .brand h1{font-size:20px;font-weight:650;letter-spacing:-.01em;margin:0;text-wrap:balance;}
  .brand .sub{color:var(--ink2);font-size:13px;margin-top:4px;}
  .brand .mono{font-family:var(--mono);color:var(--muted);font-size:11.5px;letter-spacing:.02em;
    text-transform:uppercase;margin-top:6px;}
  .autonomy{display:inline-flex;align-items:center;gap:8px;font-family:var(--mono);font-size:12px;
    background:rgba(47,191,74,.10);color:var(--good);border:1px solid rgba(47,191,74,.35);
    border-radius:999px;padding:6px 12px;white-space:nowrap;}
  .autonomy .dot{width:7px;height:7px;border-radius:50%;background:var(--good);
    box-shadow:0 0 0 3px rgba(47,191,74,.20);}
  .tabs{display:flex;gap:6px;margin-bottom:18px;}
  .tab{font-family:var(--sans);font-size:13px;font-weight:550;color:var(--ink2);background:var(--panel);
    border:1px solid var(--hair);border-radius:8px;padding:8px 14px;cursor:pointer;transition:.12s;}
  .tab:hover{border-color:var(--axis);color:var(--ink);}
  .tab[aria-selected="true"]{background:var(--panel2);color:var(--ink);border-color:var(--accent);
    box-shadow:inset 0 0 0 1px var(--accent);}
  .tab:focus-visible{outline:2px solid var(--accent);outline-offset:2px;}
  .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:12px;margin-bottom:20px;}
  .kpi{background:var(--panel);border:1px solid var(--hair);border-radius:12px;padding:14px 16px;
    position:relative;overflow:hidden;}
  .kpi::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--accent);opacity:.9;}
  .kpi.good::before{background:var(--good);} .kpi.warn::before{background:var(--warn);}
  .kpi.crit::before{background:var(--crit);}
  .kpi .label{font-family:var(--mono);font-size:10.5px;letter-spacing:.04em;text-transform:uppercase;
    color:var(--muted);}
  .kpi .val{font-size:24px;font-weight:650;margin-top:6px;letter-spacing:-.02em;
    font-variant-numeric:tabular-nums;}
  .kpi .note{font-size:11.5px;color:var(--ink2);margin-top:2px;}
  .panel{background:var(--panel);border:1px solid var(--hair);border-radius:14px;padding:18px 18px 12px;
    margin-bottom:18px;}
  .panel h2{font-size:13px;font-weight:600;margin:0 0 2px;letter-spacing:.01em;}
  .panel .cap{font-size:12px;color:var(--ink2);margin:0 0 14px;}
  .legend{display:flex;flex-wrap:wrap;gap:14px;margin:0 0 10px;}
  .lg{display:inline-flex;align-items:center;gap:7px;font-size:12px;color:var(--ink2);
    font-variant-numeric:tabular-nums;}
  .lg .sw{width:11px;height:11px;border-radius:3px;flex:none;}
  .lg b{color:var(--ink);font-weight:600;font-family:var(--mono);}
  .chartwrap{position:relative;overflow-x:auto;}
  svg{display:block;width:100%;height:auto;min-width:640px;}
  .tip{position:absolute;pointer-events:none;opacity:0;transition:opacity .08s;z-index:5;
    background:var(--panel2);border:1px solid var(--axis);border-radius:9px;padding:9px 11px;
    font-size:12px;min-width:170px;box-shadow:0 8px 24px rgba(0,0,0,.45);}
  .tip .tt{font-family:var(--mono);font-size:11px;color:var(--muted);margin-bottom:6px;
    display:flex;justify-content:space-between;gap:12px;}
  .tip .row{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:3px 0;}
  .tip .row span{display:inline-flex;align-items:center;gap:6px;color:var(--ink2);}
  .tip .row .sw{width:9px;height:9px;border-radius:2px;}
  .tip .row b{font-family:var(--mono);color:var(--ink);font-variant-numeric:tabular-nums;}
  .tip .st{margin-top:6px;padding-top:6px;border-top:1px solid var(--hair);font-size:11.5px;color:var(--ink2);}
  table{width:100%;border-collapse:collapse;font-size:12.5px;}
  thead th{text-align:left;font-family:var(--mono);font-size:10.5px;letter-spacing:.04em;
    text-transform:uppercase;color:var(--muted);font-weight:500;padding:8px 10px;
    border-bottom:1px solid var(--hair);}
  tbody td{padding:8px 10px;border-bottom:1px solid var(--grid);vertical-align:middle;
    font-variant-numeric:tabular-nums;}
  tbody tr:last-child td{border-bottom:none;}
  td.t{font-family:var(--mono);color:var(--ink2);white-space:nowrap;}
  .chip{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;font-family:var(--mono);
    padding:3px 9px;border-radius:999px;border:1px solid transparent;white-space:nowrap;}
  .chip .d{width:6px;height:6px;border-radius:50%;}
  .chip.red{background:rgba(229,72,77,.12);color:#f2a3a3;border-color:rgba(229,72,77,.30);}
  .chip.blue{background:rgba(57,135,229,.12);color:#9cc4f5;border-color:rgba(57,135,229,.30);}
  .chip.amber{background:rgba(250,178,25,.12);color:#f2ce7e;border-color:rgba(250,178,25,.30);}
  .chip.green{background:rgba(47,191,74,.12);color:#8fe0a3;border-color:rgba(47,191,74,.30);}
  .foot{color:var(--muted);font-size:11.5px;font-family:var(--mono);border-top:1px solid var(--hair);
    padding-top:14px;margin-top:4px;display:flex;flex-wrap:wrap;gap:6px 18px;}
  .foot b{color:var(--ink2);font-weight:600;}
  @media (max-width:560px){ .console{padding:14px;} .brand h1{font-size:17px;} }
</style>

<div class="console">
  <div class="wrap">
    <div class="topbar">
      <div class="brand">
        <h1>UAV-UGV 경로정찰 임무보증 &mdash; Autonomous Console</h1>
        <div class="sub">Red Agent가 PNT/C2/mission 무결성을 공격하고, Blue Agent가 사람 개입 없이 탐지&middot;제한&middot;복구&middot;재개한다.</div>
        <div class="mono" id="scenmeta"></div>
      </div>
      <div class="autonomy"><span class="dot"></span> HUMAN INTERVENTION&nbsp;&mdash;&nbsp;DISABLED</div>
    </div>

    <div class="tabs" id="tabs" role="tablist"></div>
    <div class="kpis" id="kpis"></div>

    <div class="panel">
      <h2>Trust scores &amp; mission state over time</h2>
      <p class="cap">배경 밴드 = 상태기계 / 점선 = 공격 주입 시점 / 하단 레인 = STATE &amp; UGV. 그래프 위에 마우스를 올리면 상세.</p>
      <div class="legend" id="legend"></div>
      <div class="chartwrap">
        <svg id="chart" viewBox="0 0 1040 470" preserveAspectRatio="xMidYMid meet" role="img"
             aria-label="Trust scores over time"></svg>
        <div class="tip" id="tip"></div>
      </div>
    </div>

    <div class="panel">
      <h2>Event log &mdash; attacks &amp; autonomous responses</h2>
      <p class="cap">모든 방어 action은 authorization=AUTO_POLICY, human_intervention=false.</p>
      <div style="overflow-x:auto">
        <table><thead><tr><th>t</th><th>type</th><th>detail</th><th>state</th><th>authorization</th></tr></thead>
        <tbody id="events"></tbody></table>
      </div>
    </div>

    <div class="foot" id="foot"></div>
  </div>
</div>

<script>
const PAYLOAD = /*__DATA__*/;
const SERIES = [
  {key:"pnt",   name:"PNT Trust",         css:"--s-pnt"},
  {key:"c2",    name:"C2 Resilience",     css:"--s-c2"},
  {key:"route", name:"Route Integrity",   css:"--s-route"},
  {key:"sensor",name:"Sensor Consistency",css:"--s-sensor"},
  {key:"risk",  name:"Mission Risk",      css:"--s-risk"},
];
const STATE_COLOR = {NORMAL:"--st-normal",CAUTION:"--st-caution",CONSTRAINED:"--st-constrained",
  RECOVERY:"--st-recovery",DEGRADED:"--st-degraded",AUTO_GOVERNED_RECOVERY:"--st-auto"};
const UGV_COLOR = {WAITING:"--muted",READY_TO_MOVE:"--st-recovery",MOVING:"--st-normal",
  HOLD:"--st-degraded",REROUTING:"--st-constrained",RECOVERY:"--st-recovery",MISSION_COMPLETE:"--st-normal"};
const ACTION_CHIP = {reject_mission_update:"red",restore_verified_plan:"blue",hold_ugv:"amber",
  resume_ugv:"green",state_resync:"blue",collect_more_logs:"amber",discard_stale_messages:"amber",
  switch_degraded_mode:"amber",safe_return:"red",mission_abort:"red"};

const root = document.querySelector(".console");
const cssv = (n) => getComputedStyle(root).getPropertyValue(n).trim();
const esc = (s) => String(s).replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const hms = (t) => { t=Math.round(t); return String((t/60)|0).padStart(2,"0")+":"+String(t%60).padStart(2,"0"); };

// chart geometry (viewBox units)
const VB={w:1040,h:470}, M={l:46,r:104,t:20,b:150};
const plotW=VB.w-M.l-M.r, plotH=VB.h-M.t-M.b;
const laneStateY=M.t+plotH+44, laneUgvY=laneStateY+30, laneH=22;
let cur=0, geom=null;

function xForT(sc,t){ return M.l + (t/sc.duration)*plotW; }
function yForV(v){ return M.t + (1-v/100)*plotH; }

function segments(ticks, field){
  const segs=[]; let s=null;
  ticks.forEach((tk,i)=>{
    const v=tk[field];
    if(!s||s.v!==v){ if(s)s.t1=tk.t; s={v, t0:tk.t, t1:tk.t}; segs.push(s); }
    if(i===ticks.length-1) s.t1=tk.t;
  });
  return segs;
}

function drawChart(sc){
  const parts=[];
  // background state bands
  segments(sc.ticks,"state").forEach(s=>{
    const x0=xForT(sc,s.t0), x1=xForT(sc,s.t1);
    parts.push(`<rect x="${x0.toFixed(1)}" y="${M.t}" width="${Math.max(0,x1-x0).toFixed(1)}" height="${plotH}" fill="${cssv(STATE_COLOR[s.v]||"--muted")}" opacity="0.09"/>`);
  });
  // gridlines + y labels
  for(let v=0;v<=100;v+=20){
    const y=yForV(v);
    parts.push(`<line x1="${M.l}" y1="${y.toFixed(1)}" x2="${M.l+plotW}" y2="${y.toFixed(1)}" stroke="${cssv("--grid")}" stroke-width="1"/>`);
    parts.push(`<text x="${M.l-9}" y="${(y+3.5).toFixed(1)}" fill="${cssv("--muted")}" font-size="10.5" font-family="${cssv("--mono")}" text-anchor="end">${v}</text>`);
  }
  // x ticks
  for(let t=0;t<=sc.duration;t+=Math.max(10,Math.round(sc.duration/12/10)*10)){
    const x=xForT(sc,t);
    parts.push(`<line x1="${x.toFixed(1)}" y1="${M.t+plotH}" x2="${x.toFixed(1)}" y2="${M.t+plotH+5}" stroke="${cssv("--axis")}" stroke-width="1"/>`);
    parts.push(`<text x="${x.toFixed(1)}" y="${M.t+plotH+18}" fill="${cssv("--muted")}" font-size="10.5" font-family="${cssv("--mono")}" text-anchor="middle">${hms(t)}</text>`);
  }
  // attack guide lines + markers
  sc.attacks.forEach((a,i)=>{
    const x=xForT(sc,a.t);
    parts.push(`<line x1="${x.toFixed(1)}" y1="${M.t}" x2="${x.toFixed(1)}" y2="${M.t+plotH}" stroke="${cssv("--crit")}" stroke-width="1" stroke-dasharray="3 4" opacity="0.55"/>`);
    parts.push(`<path d="M${(x-5).toFixed(1)} ${M.t-9} L${(x+5).toFixed(1)} ${M.t-9} L${x.toFixed(1)} ${M.t-1} Z" fill="${cssv("--crit")}"/>`);
    parts.push(`<text x="${x.toFixed(1)}" y="${M.t-13}" fill="${cssv("--crit")}" font-size="9.5" font-family="${cssv("--mono")}" text-anchor="middle">${esc(a.kind)}</text>`);
  });
  // series polylines + end markers
  const last=sc.ticks[sc.ticks.length-1];
  const ends=[];
  SERIES.forEach(se=>{
    const col=cssv(se.css);
    const pts=sc.ticks.map(tk=>`${xForT(sc,tk.t).toFixed(1)},${yForV(tk[se.key]).toFixed(1)}`).join(" ");
    parts.push(`<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`);
    const ly=yForV(last[se.key]);
    parts.push(`<circle cx="${xForT(sc,last.t).toFixed(1)}" cy="${ly.toFixed(1)}" r="2.6" fill="${col}"/>`);
    ends.push({col, y:ly, val:last[se.key]});
  });
  // de-collide end labels: sort by y, enforce a minimum vertical gap
  ends.sort((a,b)=>a.y-b.y);
  const GAP=12.5;
  for(let i=1;i<ends.length;i++){ if(ends[i].y-ends[i-1].y<GAP) ends[i].y=ends[i-1].y+GAP; }
  ends.forEach(e=>{
    parts.push(`<text x="${(M.l+plotW+8).toFixed(1)}" y="${(e.y+3.5).toFixed(1)}" fill="${e.col}" font-size="10.5" font-weight="600" font-family="${cssv("--mono")}" font-variant-numeric="tabular-nums">${e.val.toFixed(0)}</text>`);
  });
  // lanes: STATE + UGV
  parts.push(laneRow(sc,"state",laneStateY,STATE_COLOR,"STATE"));
  parts.push(laneRow(sc,"ugv",laneUgvY,UGV_COLOR,"UGV"));
  // crosshair placeholder
  parts.push(`<line id="xhair" x1="0" y1="${M.t}" x2="0" y2="${M.t+plotH}" stroke="${cssv("--ink2")}" stroke-width="1" opacity="0"/>`);
  parts.push(`<rect id="hit" x="${M.l}" y="${M.t}" width="${plotW}" height="${plotH}" fill="transparent"/>`);
  document.getElementById("chart").innerHTML=parts.join("");
  geom={sc};
  attachHover();
}

function laneRow(sc,field,y,cmap,label){
  const out=[`<text x="${M.l-9}" y="${(y+laneH/2+3.5).toFixed(1)}" fill="${cssv("--muted")}" font-size="9.5" font-family="${cssv("--mono")}" text-anchor="end">${label}</text>`];
  segments(sc.ticks,field).forEach(s=>{
    const x0=xForT(sc,s.t0), x1=xForT(sc,s.t1), w=Math.max(0,x1-x0);
    out.push(`<rect x="${x0.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${laneH}" rx="3" fill="${cssv(cmap[s.v]||"--muted")}" opacity="0.85"/>`);
    if(w>58) out.push(`<text x="${(x0+w/2).toFixed(1)}" y="${(y+laneH/2+3.5).toFixed(1)}" fill="#0b0d11" font-size="9.5" font-weight="600" font-family="${cssv("--mono")}" text-anchor="middle">${esc(s.v)}</text>`);
  });
  return out.join("");
}

function attachHover(){
  const svg=document.getElementById("chart"), tip=document.getElementById("tip"),
        xhair=document.getElementById("xhair"), hit=document.getElementById("hit");
  const sc=geom.sc;
  function move(ev){
    const r=svg.getBoundingClientRect();
    const px=(ev.clientX-r.left)/r.width*VB.w;
    const t=Math.round(((px-M.l)/plotW)*sc.duration/sc.tick)*sc.tick;
    const tk=sc.ticks.find(k=>k.t===t)||sc.ticks[Math.max(0,Math.min(sc.ticks.length-1,Math.round(t/sc.tick)))];
    if(!tk){return;}
    const x=xForT(sc,tk.t);
    xhair.setAttribute("x1",x); xhair.setAttribute("x2",x); xhair.setAttribute("opacity","0.5");
    let rows=SERIES.map(se=>`<div class="row"><span><i class="sw" style="background:${cssv(se.css)}"></i>${se.name}</span><b>${tk[se.key].toFixed(1)}</b></div>`).join("");
    const trig = tk.trig&&tk.trig.length?tk.trig.join(", "):"&mdash;";
    tip.innerHTML=`<div class="tt"><span>t=${hms(tk.t)}</span><span>${esc(tk.state)}</span></div>${rows}<div class="st">UGV ${esc(tk.ugv)} &middot; evidence ${tk.ev} &middot; ${trig}</div>`;
    const leftPx=(x/VB.w)*r.width;
    tip.style.opacity="1";
    const tw=tip.offsetWidth;
    tip.style.left=Math.min(Math.max(0,leftPx+12),r.width-tw)+"px";
    tip.style.top="18px";
  }
  hit.addEventListener("mousemove",move);
  hit.addEventListener("mouseleave",()=>{tip.style.opacity="0";xhair.setAttribute("opacity","0");});
}

function renderKpis(sc){
  const m=sc.metrics;
  const peak=Math.max(...sc.ticks.map(t=>t.risk));
  const total=m.detected_attack_events+m.missed_attack_events;
  const tiles=[
    {cls:total?"":"good",label:"Attacks detected",val:total?`${m.detected_attack_events}/${total}`:"0",
     note:total?`false positives ${m.false_positive_count}`:"no attacks injected"},
    {cls:"good",label:"Human intervention",val:m.human_intervention_count,
     note:"manual approvals "+m.manual_approval_count},
    {cls:m.ugv_hold_count?"warn":"good",label:"UGV holds",val:m.ugv_hold_count,
     note:m.ugv_resumed?"auto-resumed":"never held"},
    {cls:m.recovery_success?"good":"",label:"Recovery",
     val:m.recovery_success?`${m.recovery_time_s.toFixed(0)}s`:"n/a",
     note:m.recovery_success?"RECOVERY → NORMAL":"not required"},
    {cls:peak>=45?"crit":"good",label:"Peak mission risk",val:peak.toFixed(0),
     note:"0 safe – 100 critical"},
    {cls:"",label:"Mean time to detect",val:`${m.mean_time_to_detect_s.toFixed(1)}s`,
     note:`respond ${m.mean_time_to_respond_s.toFixed(1)}s`},
  ];
  document.getElementById("kpis").innerHTML=tiles.map(k=>
    `<div class="kpi ${k.cls}"><div class="label">${k.label}</div><div class="val">${k.val}</div><div class="note">${esc(k.note)}</div></div>`).join("");
}

function renderLegend(sc){
  const last=sc.ticks[sc.ticks.length-1];
  document.getElementById("legend").innerHTML=SERIES.map(se=>{
    const mn=Math.min(...sc.ticks.map(t=>t[se.key]));
    const ext=se.key==="risk"?`max ${Math.max(...sc.ticks.map(t=>t.risk)).toFixed(0)}`:`min ${mn.toFixed(0)}`;
    return `<span class="lg"><i class="sw" style="background:${cssv(se.css)}"></i>${se.name} <b>${ext}</b></span>`;
  }).join("");
}

function renderEvents(sc){
  const rows=[];
  sc.attacks.forEach(a=>rows.push({t:a.t,kind:"attack",detail:`${a.event} (${a.kind})`,state:"",auth:"mock inject"}));
  sc.actions.forEach(a=>rows.push({t:a.t,kind:"action",detail:a.action,rule:a.rule,state:`${a.from}→${a.to}`,auth:"AUTO_POLICY",action:a.action,fallback:a.fallback}));
  rows.sort((x,y)=>x.t-y.t||(x.kind==="attack"?-1:1));
  document.getElementById("events").innerHTML=rows.map(r=>{
    let chip;
    if(r.kind==="attack") chip=`<span class="chip red"><span class="d" style="background:var(--crit)"></span>${esc(r.detail)}</span>`;
    else{ const c=ACTION_CHIP[r.action]||"blue";
      chip=`<span class="chip ${c}">${esc(r.detail)}</span>`+(r.rule?` <span style="color:var(--muted);font-family:var(--mono);font-size:11px">${esc(r.rule)}</span>`:""); }
    return `<tr><td class="t">${hms(r.t)}</td><td>${r.kind==="attack"?'<span class="chip amber">RED</span>':'<span class="chip blue">BLUE</span>'}</td><td>${chip}</td><td class="t">${esc(r.state||"")}</td><td class="t">${esc(r.auth)}</td></tr>`;
  }).join("") || `<tr><td colspan="5" style="color:var(--muted);text-align:center;padding:18px">No attacks &mdash; nominal mission.</td></tr>`;
}

function renderFoot(sc){
  const m=sc.metrics;
  document.getElementById("foot").innerHTML=
    `<span><b>scenario</b> ${esc(sc.id)}</span>`+
    `<span><b>seed</b> ${sc.seed}</span>`+
    `<span><b>evidence chain</b> ${m.evidence_log_complete?"verified ✓":"FAIL"}</span>`+
    `<span><b>mission completed</b> ${m.mission_completed}</span>`+
    `<span><b>generated</b> ${esc(PAYLOAD.generated_at)}</span>`+
    `<span style="flex:1;min-width:200px;text-align:right">no real RF/GPS/network attack &mdash; mock state mutation only</span>`;
}

function render(i){
  cur=i;
  const sc=PAYLOAD.scenarios[i];
  document.getElementById("scenmeta").textContent=`SEED ${sc.seed} · ${sc.duration}s · tick ${sc.tick}s · ${sc.ticks.length} ticks`;
  document.querySelectorAll(".tab").forEach((b,j)=>b.setAttribute("aria-selected",j===i?"true":"false"));
  renderKpis(sc); renderLegend(sc); drawChart(sc); renderEvents(sc); renderFoot(sc);
}

document.getElementById("tabs").innerHTML=PAYLOAD.scenarios.map((s,i)=>
  `<button class="tab" role="tab" aria-selected="false">${esc(s.title)}</button>`).join("");
document.querySelectorAll(".tab").forEach((b,i)=>b.addEventListener("click",()=>render(i)));
window.addEventListener("resize",()=>{const t=document.getElementById("tip");if(t)t.style.opacity="0";});
render(0);
</script>
"""


if __name__ == "__main__":
    raise SystemExit(main())
