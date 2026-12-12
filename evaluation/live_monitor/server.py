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
<title>OpenPTS Live Monitor</title><style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#141c30;--line:#26324a;--text:#e8eefc;--muted:#94a3bd;--blue:#69a7ff;--green:#53d39a;--orange:#ffbd69;--red:#ff6e79}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,Segoe UI,sans-serif}main{max-width:1440px;margin:auto;padding:24px}header{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:20px}h1{font-size:23px;margin:0}h2{font-size:15px;margin:0 0 14px}.muted{color:var(--muted)}.badge{border:1px solid var(--line);border-radius:99px;padding:5px 11px;color:var(--muted)}.live{color:var(--green)}
.grid{display:grid;grid-template-columns:repeat(5,minmax(120px,1fr));gap:12px}.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}.label{color:var(--muted);font-size:12px}.value{font-size:24px;font-weight:650;margin-top:3px}.layout{display:grid;grid-template-columns:1fr 1.2fr;gap:12px;margin-top:12px}.panel{min-height:150px}.agents{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.agent{display:flex;justify-content:space-between;gap:8px;border:1px solid var(--line);border-radius:8px;padding:9px 10px}.state{font-size:11px;color:var(--muted)}.state.active{color:var(--orange)}.state.done{color:var(--green)}.timeline{max-height:440px;overflow:auto}.event{display:grid;grid-template-columns:78px 1fr;gap:10px;padding:9px 0;border-bottom:1px solid var(--line)}.event:last-child{border:0}.event-name{font-weight:600}.event-detail{color:var(--muted);font-size:12px;white-space:pre-wrap}.chart{height:180px;width:100%;display:block}.chart text{fill:var(--muted);font-size:10px}.bar{fill:var(--blue)}.cost{color:var(--green)}.error{color:var(--red)}@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}.layout{grid-template-columns:1fr}}@media(max-width:500px){main{padding:14px}.grid{grid-template-columns:1fr 1fr}.agents{grid-template-columns:1fr}header{align-items:flex-start;flex-direction:column}}
</style></head><body><main>
<header><div><h1>OpenPTS evaluation monitor</h1><div class="muted" id="runline">Waiting for a run…</div></div><div class="badge" id="connection">Connecting</div></header>
<section class="grid">
 <div class="card"><div class="label">OpenRouter spend reported</div><div class="value cost" id="spend">$0.0000</div><div class="label" id="costnote">Actual response usage.cost</div></div>
 <div class="card"><div class="label">Requests completed</div><div class="value" id="requests">0</div></div>
 <div class="card"><div class="label">Input tokens</div><div class="value" id="input">0</div></div>
 <div class="card"><div class="label">Output tokens</div><div class="value" id="output">0</div></div>
 <div class="card"><div class="label">Agent turns</div><div class="value" id="turns">0</div><div class="label" id="turncap">cap not set</div></div>
</section>
<section class="layout"><div class="panel"><h2>Live agent activity</h2><div class="agents" id="agents"></div><p class="muted" id="stage">No activity yet</p></div><div class="panel"><h2>Token usage by request</h2><svg class="chart" id="chart" viewBox="0 0 600 180" preserveAspectRatio="none"></svg></div></section>
<section class="panel timeline" style="margin-top:12px"><h2>Run timeline</h2><div id="events"></div></section>
</main><script>
const fmt=n=>Number(n||0).toLocaleString(); const el=id=>document.getElementById(id); let last=0;
function safe(s){return String(s??'')}
function detail(e){let bits=[];if(e.agent_name||e.agent_id)bits.push(`${e.agent_name||e.agent_id}${e.step_index?` · turn ${e.step_index}`:''}`);if(e.action_type)bits.push(`action: ${e.action_type}`);if(e.tool_name)bits.push(`tool: ${e.tool_name}${e.success===false?' · failed':''}`);if(e.recipient_id)bits.push(`to ${e.recipient_name||e.recipient_id}${e.accepted===false?' · denied':''}`);if(e.input_tokens!=null||e.output_tokens!=null)bits.push(`in ${fmt(e.input_tokens)} · out ${fmt(e.output_tokens)} tokens`);if(e.cost_usd!=null)bits.push(`$${Number(e.cost_usd).toFixed(6)}`);if(e.latency_seconds!=null)bits.push(`${Number(e.latency_seconds).toFixed(1)}s`);if(e.stage)bits.push(e.stage);if(e.message)bits.push(e.message);return bits.join('  |  ')}
function drawChart(calls){let svg=el('chart');svg.replaceChildren();let max=Math.max(1,...calls.map(x=>(x.input_tokens||0)+(x.output_tokens||0)));let width=560,gap=6,bw=Math.max(3,Math.min(20,(width-gap*Math.max(0,calls.length-1))/Math.max(1,calls.length)));calls.slice(-30).forEach((c,i)=>{let total=(c.input_tokens||0)+(c.output_tokens||0),h=130*total/max,x=25+i*(bw+gap),y=145-h;let r=document.createElementNS('http://www.w3.org/2000/svg','rect');r.setAttribute('x',x);r.setAttribute('y',y);r.setAttribute('width',bw);r.setAttribute('height',h);r.setAttribute('rx',2);r.setAttribute('class','bar');r.setAttribute('opacity',String(.45+.55*(c.output_tokens||0)/Math.max(1,total)));svg.append(r)});}
function render(events){let calls=events.filter(e=>e.event==='model_response_received');let sum=(key)=>calls.reduce((a,e)=>a+(Number(e[key])||0),0);let known=calls.filter(e=>Number.isFinite(e.cost_usd));let spend=known.reduce((a,e)=>a+e.cost_usd,0);el('spend').textContent=known.length?'$'+spend.toFixed(6):'—';el('costnote').textContent=`${known.length}/${calls.length} responses reported cost`;el('requests').textContent=fmt(calls.length);el('input').textContent=fmt(sum('input_tokens'));el('output').textContent=fmt(sum('output_tokens'));let turns=events.filter(e=>e.event==='agent_turn_scheduled');el('turns').textContent=fmt(turns.length);let start=events.find(e=>e.event==='run_started');el('turncap').textContent=start?`max ${start.max_turns} · ${start.model||''}`:'cap not set';let run=events.at(-1);if(start)el('runline').textContent=`${start.backend} · ${start.model} · ${start.run_id}`;el('stage').textContent=run?`Current stage: ${run.stage||run.event}`:'No activity yet';
let states={};for(let e of events){if(e.event==='agent_turn_scheduled')states[e.agent_id]={name:e.agent_name||e.agent_id,status:'queued'};if(e.event==='model_request_started')states[e.agent_id]={name:e.agent_name||e.agent_id,status:'working'};if(['model_response_received','agent_turn_finished','agent_turn_failed'].includes(e.event)&&states[e.agent_id])states[e.agent_id].status=e.event==='agent_turn_failed'?'failed':'waiting';if(e.event==='message_delivered')states[e.recipient_id]={name:e.recipient_name||e.recipient_id,status:'queued'}}let box=el('agents');box.replaceChildren();Object.entries(states).forEach(([id,a])=>{let row=document.createElement('div');row.className='agent';let name=document.createElement('span');name.textContent=a.name;let st=document.createElement('span');st.className='state '+(a.status==='working'?'active':a.status==='waiting'?'done':a.status==='queued'?'active':'');st.textContent=a.status;row.append(name,st);box.append(row)});
let list=el('events');list.replaceChildren();events.slice(-100).reverse().forEach(e=>{let row=document.createElement('div');row.className='event';let time=document.createElement('div');time.className='muted';time.textContent=new Date(e.timestamp).toLocaleTimeString();let body=document.createElement('div');let title=document.createElement('div');title.className='event-name';title.textContent=safe(e.event).replaceAll('_',' ');let info=document.createElement('div');info.className='event-detail';info.textContent=detail(e);body.append(title,info);row.append(time,body);list.append(row)});drawChart(calls)}
async function poll(){try{let r=await fetch('/api/events',{cache:'no-store'});let data=await r.json();render(data.events||[]);el('connection').textContent='Connected · live';el('connection').classList.add('live')}catch(e){el('connection').textContent='Waiting for monitor';el('connection').classList.remove('live')}setTimeout(poll,700)}poll();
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
                    lines = events_path.read_text(encoding="utf-8").splitlines()[-1000:]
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
