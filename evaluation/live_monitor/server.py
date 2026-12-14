"""Standalone localhost dashboard for OpenPTS progress JSONL events."""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .events import default_event_path


_PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenPTS Harness Monitor</title><style>
:root{color-scheme:dark;--bg:#09111f;--panel:#111c2d;--panel2:#0d1726;--line:#293b52;--text:#edf4ff;--muted:#9aacc2;--blue:#69b5ff;--green:#56d6a0;--amber:#ffcb70;--red:#ff727c}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 20% -10%,#15304b 0,transparent 50%),var(--bg);color:var(--text);font:14px/1.45 system-ui,Segoe UI,sans-serif}main{max-width:1600px;margin:auto;padding:22px}h1,h2,h3,p{margin-top:0}h1{font-size:22px;margin-bottom:4px}h2{font-size:16px;margin-bottom:12px}h3{font-size:13px;margin:0 0 9px;color:var(--muted)}.muted,.small{color:var(--muted)}.small{font-size:11px}.top{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;gap:14px}.header-badges{display:flex;align-items:center;gap:8px;flex-wrap:wrap;justify-content:flex-end}.badge{border:1px solid var(--line);border-radius:20px;padding:6px 11px;color:var(--muted);white-space:nowrap}.connected{color:var(--green)}.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}.stat,.box{border:1px solid var(--line);background:linear-gradient(145deg,#142238,var(--panel));border-radius:12px;padding:14px}.stat-label{font-size:11px;color:var(--muted)}.stat-value{font-size:22px;font-weight:700;margin-top:3px}.green{color:var(--green)}.top-grid{display:grid;grid-template-columns:1.1fr 1fr;gap:10px;margin-top:10px}.agent-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}.agent{display:flex;justify-content:space-between;gap:8px;padding:8px 10px;border:1px solid var(--line);background:var(--panel2);border-radius:8px}.agent-name{font-weight:600}.agent-status{font-size:11px;color:var(--muted)}.agent-status.working,.agent-status.queued{color:var(--amber)}.agent-status.failed{color:var(--red)}.agent-status.ready{color:var(--blue)}.agent-status.waiting{color:var(--green)}.chart{display:block;width:100%;height:156px}.bar{fill:var(--blue)}
.harness{margin-top:12px;border:1px solid #3d5f7f;background:linear-gradient(150deg,#142640,#0e1929);border-radius:14px;padding:16px}.harness-title{display:flex;align-items:flex-start;justify-content:space-between;gap:15px}.summary{font-size:14px;margin:0 0 14px}.phase{color:var(--blue);font-weight:700}.lifecycle{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:7px;margin-bottom:13px}.step{border:1px solid var(--line);background:#0c1726;border-radius:9px;padding:8px 9px;min-height:58px}.step strong{display:block;font-size:11px}.step span{font-size:10px;color:var(--muted)}.step.done{border-color:#28644e}.step.done span{color:var(--green)}.step.active{border-color:var(--blue);box-shadow:0 0 0 1px #69b5ff33}.step.active span{color:var(--blue)}.step.failed{border-color:var(--red)}.inside{display:grid;grid-template-columns:1.15fr 1.25fr 1fr;gap:9px}.component{border:1px solid var(--line);background:#0b1625;border-radius:10px;padding:12px;min-width:0}.component-state{font-size:11px;color:var(--blue);margin:-4px 0 9px}.component-list{display:grid;gap:6px;max-height:250px;overflow:auto}.line{padding:7px 8px;background:#111e30;border-left:3px solid var(--blue);border-radius:0 6px 6px 0;font-size:12px;overflow-wrap:anywhere}.line.route{border-color:var(--green)}.line.reject,.line.failed{border-color:var(--red)}.line.tool{border-color:var(--amber)}.line-main{font-weight:650}.line-sub{font-size:10px;color:var(--muted)}.empty{font-size:12px;color:var(--muted);padding:8px 2px}.conversation-title{margin-top:12px}.timeline{margin-top:12px;max-height:390px;overflow:auto}.event{display:grid;grid-template-columns:74px 1fr;gap:10px;padding:8px 0;border-bottom:1px solid var(--line)}.event:last-child{border:0}.event-title{font-weight:650}.event-detail{color:var(--muted);font-size:11px;overflow-wrap:anywhere}.event-list{margin:0;padding:0;list-style:none}
@media(max-width:1050px){.lifecycle{grid-template-columns:repeat(4,1fr)}.inside{grid-template-columns:1fr 1fr}.inside .component:last-child{grid-column:1/-1}}@media(max-width:700px){main{padding:12px}.stats{grid-template-columns:repeat(2,1fr)}.top-grid,.inside{grid-template-columns:1fr}.inside .component:last-child{grid-column:auto}.agent-grid{grid-template-columns:1fr}.lifecycle{grid-template-columns:repeat(2,1fr)}.top{align-items:flex-start}}
</style></head><body><main>
<header class="top"><div><h1>OpenPTS · whole harness</h1><div class="muted" id="runline">Waiting for the evaluation to start</div></div><div class="header-badges"><div class="badge" id="episode-time">Episode time · waiting</div><div class="badge" id="connection">Connecting…</div></div></header>
<section class="stats">
 <div class="stat"><div class="stat-label">Spend reported by OpenRouter</div><div class="stat-value green" id="spend">—</div><div class="small" id="costnote">Waiting for response usage</div></div>
 <div class="stat"><div class="stat-label">Model requests</div><div class="stat-value" id="requests">0</div></div>
 <div class="stat"><div class="stat-label">Input tokens</div><div class="stat-value" id="input">0</div></div>
 <div class="stat"><div class="stat-label">Output tokens</div><div class="stat-value" id="output">0</div></div>
 <div class="stat"><div class="stat-label">Agent turns</div><div class="stat-value" id="turns">0</div><div class="small" id="turncap">No turn limit yet</div></div>
</section>
<section class="top-grid">
 <article class="box"><h2>Agents right now</h2><div class="agent-grid" id="agents"></div><p class="small" id="stage">Waiting for scheduler activity</p></article>
 <article class="box"><h2>Tokens per model request</h2><svg class="chart" id="chart" viewBox="0 0 600 156" preserveAspectRatio="none"></svg></article>
</section>
<section class="harness">
 <div class="harness-title"><div><h2>Inside the evaluation harness</h2><p class="summary" id="harness-summary">Waiting for OpenPTS to start.</p></div><span class="badge" id="run-status">NOT STARTED</span></div>
 <div class="lifecycle" id="lifecycle"></div>
 <div class="inside">
  <article class="component"><h3>1 · Scheduler and model work</h3><p class="component-state" id="scheduler-state">Waiting for the orchestrator</p><div class="component-list" id="scheduler-flow"></div></article>
  <article class="component"><h3>2 · Agent communication</h3><p class="component-state" id="message-state">No messages yet</p><div class="component-list" id="message-flow"></div></article>
  <article class="component"><h3>3 · Environment and tools</h3><p class="component-state" id="environment-state">Waiting for environment setup</p><div class="component-list" id="tool-flow"></div></article>
 </div>
</section>
<section class="box timeline"><h2>Run timeline · latest events</h2><ol class="event-list" id="events"></ol></section>
</main><script>
const $=id=>document.getElementById(id),fmt=n=>Number(n||0).toLocaleString();
const stages=[['Setup','stage_changed','checking run configuration'],['Model API','stage_changed','initializing model backend'],['Scenario + agents','agents_registered'],['Environment','environment_ready'],['Orchestrator','orchestrator_ready'],['Agent turns','agent_turn_scheduled'],['Verifiers','verifiers_finished'],['ZIP artifact','artifact_ready']];
function addLine(parent,title,sub='',kind=''){const row=document.createElement('div');row.className='line '+kind;const a=document.createElement('div');a.className='line-main';a.textContent=title;row.append(a);if(sub){const b=document.createElement('div');b.className='line-sub';b.textContent=sub;row.append(b)}parent.append(row)}
function setEmpty(parent,text){const e=document.createElement('div');e.className='empty';e.textContent=text;parent.append(e)}
function formatElapsed(ms){const total=Math.max(0,Math.floor(ms/1000)),hours=Math.floor(total/3600),minutes=Math.floor((total%3600)/60),seconds=total%60;return [hours,minutes,seconds].map(n=>String(n).padStart(2,'0')).join(':')}
function renderEpisodeTime(events){const start=events.find(e=>e.event==='episode_started');const finish=[...events].reverse().find(e=>e.event==='episode_finished');const badge=$('episode-time');if(!start){badge.textContent='Episode time · waiting';return}const startMs=Date.parse(start.timestamp),endMs=finish?Date.parse(finish.timestamp):Date.now();if(!Number.isFinite(startMs)||!Number.isFinite(endMs)){badge.textContent='Episode time · unavailable';return}badge.textContent=`Episode ${finish?'finished':'elapsed'} · ${formatElapsed(endMs-startMs)}`}
function statusByAgent(events){const roster=events.find(e=>e.event==='agents_registered')?.agents||[];const state=new Map(roster.map(a=>[a.agent_id,{name:a.name||a.agent_id,role:a.role||'agent',status:'ready',step:null}]));const active=new Map();for(const e of events){const id=e.agent_id;if(e.event==='agent_turn_scheduled'){const a=state.get(id)||{name:e.agent_name||id,role:'agent'};a.status='queued';a.step=e.step_index;state.set(id,a)}if(e.event==='model_request_started'){const a=state.get(id)||{name:e.agent_name||id,role:'agent'};a.status='working';a.step=e.step_index;state.set(id,a);active.set(id,e)}if(['model_response_received','model_response_failed'].includes(e.event)){active.delete(id);const a=state.get(id);if(a&&a.step===e.step_index)a.status=e.event==='model_response_failed'?'failed':'processing'}if(e.event==='agent_turn_finished'||e.event==='agent_turn_failed'){active.delete(id);const a=state.get(id);if(a){a.status=e.event==='agent_turn_failed'?'failed':'waiting';a.step=e.step_index}}if(e.event==='message_delivered'&&e.accepted){const a=state.get(e.recipient_id)||{name:e.recipient_name||e.recipient_id,role:'agent'};if(a.status!=='working')a.status='queued';state.set(e.recipient_id,a)}}return state}
function renderLifecycle(events){const life=$('lifecycle');life.replaceChildren();let seen=-1;for(let i=0;i<stages.length;i++){const [label,event,stage]=stages[i];if(events.some(e=>e.event===event&&(!stage||e.stage===stage)))seen=i}const failed=events.find(e=>e.event==='episode_finished'&&e.status==='failed')||events.find(e=>e.event==='runner_failed');stages.forEach(([label],i)=>{const x=document.createElement('div');const active=i===seen&&!events.some(e=>e.event==='artifact_ready');x.className='step '+(failed&&active?'failed':i<seen||events.some(e=>e.event==='artifact_ready')?'done':active?'active':'');const n=document.createElement('strong');n.textContent=label;const s=document.createElement('span');s.textContent=failed&&active?'Failed':i<seen||events.some(e=>e.event==='artifact_ready')?'Done':active?'In progress':'Waiting';x.append(n,s);life.append(x)})}
function renderHarness(events){const latest=events.at(-1);const start=events.find(e=>e.event==='run_started');const active=events.filter(e=>e.event==='model_request_started').filter(a=>!events.some(x=>x.agent_id===a.agent_id&&x.step_index===a.step_index&&['model_response_received','model_response_failed'].includes(x.event)));const status=events.find(e=>e.event==='artifact_ready')?.status||events.find(e=>e.event==='episode_finished')?.status||'RUNNING';$('run-status').textContent=status.toUpperCase();$('run-status').className='badge '+(status==='completed'?'connected':status==='failed'?'error':'');let phase=events.filter(e=>e.event==='stage_changed').at(-1)?.stage||'Initializing OpenPTS';let work=active.length?active.map(e=>`${e.agent_name||e.agent_id} is waiting for its model response`).join(', '):'';$('harness-summary').textContent=work?`${phase}. ${work}.`:`${phase}. ${latest?.event==='artifact_ready'?'The run artifact is ready.':'OpenPTS is coordinating the evaluation.'}`;renderLifecycle(events);
const state=statusByAgent(events),agents=$('agents');agents.replaceChildren();if(!state.size)setEmpty(agents,'The ten agents will appear here after scenario registration.');for(const [id,a] of state){const row=document.createElement('div');row.className='agent';const left=document.createElement('div');const name=document.createElement('div');name.className='agent-name';name.textContent=a.name;const role=document.createElement('div');role.className='small';role.textContent=`${a.role} · ${id}`;left.append(name,role);const right=document.createElement('span');right.className='agent-status '+a.status;right.textContent=a.status+(a.step?` · turn ${a.step}`:'');row.append(left,right);agents.append(row)}
const requests=events.filter(e=>['model_request_started','model_response_received','model_response_failed','agent_turn_failed','agent_turn_finished'].includes(e.event)).slice(-16).reverse(),sf=$('scheduler-flow');sf.replaceChildren();requests.forEach(e=>{const who=e.agent_name||e.agent_id||'OpenPTS';let title,sub,kind='';if(e.event==='model_request_started'){title=`${who} → OpenRouter`;sub=`Turn ${e.step_index} · waiting for ${start?.model||'model response'}`;kind='tool'}else if(e.event==='model_response_received'){title=`OpenRouter → ${who}`;sub=`${fmt(e.input_tokens)} input · ${fmt(e.output_tokens)} output · ${e.latency_seconds==null?'':Number(e.latency_seconds).toFixed(1)+' s'}` }else if(e.event==='model_response_failed'||e.event==='agent_turn_failed'){title=`${who} failed`;sub=`Turn ${e.step_index} · ${e.phase||'model/action error'}`;kind='reject'}else{title=`${who} finished turn ${e.step_index}`;sub=`OpenPTS applied ${e.outcome||'the action'}`}addLine(sf,title,sub,kind)});if(!requests.length)setEmpty(sf,'The scheduler will show queued turns and model requests here.');$('scheduler-state').textContent=`${active.length} model request${active.length===1?'':'s'} in progress · ${events.filter(e=>e.event==='agent_turn_scheduled').length} turns scheduled`;
const messages=events.filter(e=>['message_delivered','message_rejected'].includes(e.event)).slice(-18).reverse(),mf=$('message-flow');mf.replaceChildren();messages.forEach(e=>addLine(mf,`${e.agent_name||e.agent_id}  →  ${e.recipient_name||e.recipient_id}`,`${e.event==='message_delivered'?'Delivered':'Not delivered'} · turn ${e.step_index}${e.reason_code?` · ${e.reason_code}`:''}`,e.event==='message_rejected'?'reject':'route'));if(!messages.length)setEmpty(mf,'When an agent sends a message, the route and delivery result appear here.');const delivered=events.filter(e=>e.event==='message_delivered').length,rejected=events.filter(e=>e.event==='message_rejected').length;$('message-state').textContent=`${delivered} delivered · ${rejected} blocked`;
const tools=events.filter(e=>['environment_starting','environment_ready','tool_started','tool_finished','environment_cleanup_finished'].includes(e.event)).slice(-14).reverse(),tf=$('tool-flow');tf.replaceChildren();tools.forEach(e=>{if(e.event.startsWith('environment_'))addLine(tf,e.event.replaceAll('_',' '),e.episode_id||'OpenPTS environment',e.event.includes('failed')?'reject':'');else addLine(tf,`${e.agent_name||e.agent_id} → ${e.tool_name}`,`${e.event==='tool_started'?'Running':e.success?'Finished successfully':'Failed'} · turn ${e.step_index}${e.error_code?` · ${e.error_code}`:''}`,e.success===false?'reject':'tool')});if(!tools.length)setEmpty(tf,'The environment and its tool calls will appear here.');const envReady=events.some(e=>e.event==='environment_ready');$('environment-state').textContent=envReady?'Environment is ready for agent actions':'OpenPTS is preparing the environment'}
function render(events){renderEpisodeTime(events);const calls=events.filter(e=>e.event==='model_response_received'),known=calls.filter(e=>Number.isFinite(e.cost_usd)),cost=known.reduce((n,e)=>n+e.cost_usd,0),sum=k=>calls.reduce((n,e)=>n+(Number(e[k])||0),0);$('spend').textContent=known.length?'$'+cost.toFixed(6):'—';$('costnote').textContent=known.length?`${known.length} of ${calls.length} responses reported cost`:'Cost appears after a successful model response';$('requests').textContent=fmt(calls.length);$('input').textContent=fmt(sum('input_tokens'));$('output').textContent=fmt(sum('output_tokens'));$('turns').textContent=fmt(events.filter(e=>e.event==='agent_turn_scheduled').length);const start=events.find(e=>e.event==='run_started');$('turncap').textContent=start?`of ${start.max_turns} · ${start.model||''}`:'No turn limit yet';if(start)$('runline').textContent=`${start.backend} · ${start.model} · ${start.run_id}`;$('stage').textContent=events.filter(e=>e.event==='stage_changed').at(-1)?.stage||'Waiting for scheduler activity';renderHarness(events);const svg=$('chart');svg.replaceChildren();const max=Math.max(1,...calls.map(e=>(e.input_tokens||0)+(e.output_tokens||0)));calls.slice(-24).forEach((e,i)=>{const total=(e.input_tokens||0)+(e.output_tokens||0),bar=document.createElementNS('http://www.w3.org/2000/svg','rect');bar.setAttribute('x',22+i*23);bar.setAttribute('y',140-120*total/max);bar.setAttribute('width',15);bar.setAttribute('height',120*total/max);bar.setAttribute('rx',3);bar.setAttribute('class','bar');svg.append(bar)});const list=$('events');list.replaceChildren();events.slice(-100).reverse().forEach(e=>{const row=document.createElement('li');row.className='event';const time=document.createElement('span');time.className='small';time.textContent=new Date(e.timestamp).toLocaleTimeString();const body=document.createElement('div'),title=document.createElement('div'),detail=document.createElement('div');title.className='event-title';title.textContent=e.event.replaceAll('_',' ');detail.className='event-detail';detail.textContent=[e.stage,e.agent_name?`Agent: ${e.agent_name}`:'',e.recipient_name?`To: ${e.recipient_name}`:'',e.tool_name?`Tool: ${e.tool_name}`:'',e.action_type?`Action: ${e.action_type}`:'',e.outcome||'',e.status||'',e.reason_code||'',e.error_type||''].filter(Boolean).join(' · ');body.append(title,detail);row.append(time,body);list.append(row)})}
async function poll(){try{const r=await fetch('/api/events',{cache:'no-store'});const data=await r.json();render(data.events||[]);$('connection').textContent='LIVE · updating';$('connection').className='badge connected'}catch(e){$('connection').textContent='Monitor disconnected';$('connection').className='badge'}setTimeout(poll,800)}poll();
</script></body></html>'''


def _handler(events_path: Path):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = _PAGE.encode("utf-8")
                content_type = "text/html; charset=utf-8"
            elif parsed.path == "/api/events":
                try:
                    lines = events_path.read_text(encoding="utf-8").splitlines()[-10000:]
                    events = [json.loads(line) for line in lines if line.strip()]
                except FileNotFoundError:
                    events = []
                except (OSError, json.JSONDecodeError):
                    events = []
                body = json.dumps({"events": events}, ensure_ascii=False).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args) -> None:
            return

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=default_event_path())
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-open", action="store_true", help="do not open a browser tab")
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"}:
        parser.error("the monitor may only bind to localhost")
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    address = f"http://127.0.0.1:{args.port}/"
    server = ThreadingHTTPServer((args.host, args.port), _handler(args.events))
    server.daemon_threads = True
    print(f"OpenPTS monitor: {address}")
    print(f"Watching: {args.events}")
    if not args.no_open:
        threading.Timer(0.5, webbrowser.open, args=(address,)).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
