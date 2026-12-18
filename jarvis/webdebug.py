"""Live debug web page: http://<pi-address>:8765

Shows the assistant state, mic level vs. noise/threshold, what the wake detector
hears, captured audio (playable), transcripts, LLM responses and timings.
Lets you simulate the wake word or type a question to bypass the microphone.
"""
from __future__ import annotations

import json
import logging
import queue
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .events import bus

log = logging.getLogger("jarvis.web")


class _Handler(BaseHTTPRequestHandler):
    server_version = "JarvisDebug/1.0"
    jarvis = None            # set by start_web_debug
    recordings: Path = Path(".")
    pictures: Path = Path(".")

    def log_message(self, *_):   # silence default access log
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/api/status":
            return self._json({"status": bus.status, "history": list(bus.history)})
        m = re.fullmatch(r"/recordings/([\w.-]+\.wav)", self.path)
        if m:
            f = self.recordings / m.group(1)
            if f.is_file():
                return self._send(200, f.read_bytes(), "audio/wav")
            return self._send(404, b"not found", "text/plain")
        m = re.fullmatch(r"/pictures/([\w.-]+\.jpg)", self.path)
        if m:
            f = self.pictures / m.group(1)
            if f.is_file():
                return self._send(200, f.read_bytes(), "image/jpeg")
            return self._send(404, b"not found", "text/plain")
        if self.path == "/events":
            return self._stream()
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            body = {}
        if self.jarvis is None:
            return self._json({"ok": False, "error": "assistant not running"}, 503)
        if self.path == "/api/wake":
            self.jarvis.inject("wake")
            return self._json({"ok": True})
        if self.path == "/api/ask":
            text = str(body.get("text", "")).strip()[:500]
            if not text:
                return self._json({"ok": False, "error": "empty"}, 400)
            self.jarvis.inject("text", text)
            return self._json({"ok": True})
        if self.path == "/api/reset":
            self.jarvis.llm.reset()
            bus.emit("info", "conversation history cleared")
            return self._json({"ok": True})
        self._json({"ok": False}, 404)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = bus.subscribe()
        try:
            snapshot = {"type": "snapshot", "status": bus.status, "history": list(bus.history)}
            self.wfile.write(f"data: {json.dumps(snapshot)}\n\n".encode())
            self.wfile.flush()
            while True:
                try:
                    ev = q.get(timeout=15)
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            bus.unsubscribe(q)


def _local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.0.1", 9))   # no packet is sent; just picks the LAN interface
            return s.getsockname()[0]
    except OSError:
        return "<pi-ip>"


def start_web_debug(jarvis, host: str, port: int, recordings: Path):
    _Handler.jarvis = jarvis
    _Handler.recordings = recordings
    if getattr(jarvis, "vision", None) is not None:
        _Handler.pictures = jarvis.vision.dir
    try:
        server = ThreadingHTTPServer((host, port), _Handler)
    except OSError as exc:
        log.error("Debug page could not start on port %d: %s", port, exc)
        return None
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name="webdebug").start()
    bus.emit("info", f"debug page: http://{_local_ip()}:{port}")
    return server


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jarvis debug</title>
<style>
 :root{--bg:#0e1116;--panel:#161b22;--line:#262c36;--text:#d8dee9;--dim:#7d8590;
   --cyan:#4fc3f7;--green:#7ee787;--yellow:#f2cc60;--red:#ff7b72;--violet:#c297ff}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);
   font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
 header{position:sticky;top:0;z-index:2;background:var(--panel);border-bottom:1px solid var(--line);
   padding:12px 18px;display:flex;flex-wrap:wrap;gap:14px;align-items:center}
 h1{font-size:16px;margin:0 8px 0 0;letter-spacing:.5px}
 .badge{padding:3px 10px;border-radius:99px;font-weight:600;font-size:12px;text-transform:uppercase;
   background:#30363d}
 .badge.waiting{background:#1f3a5f;color:var(--cyan)} .badge.recording{background:#4a1d1d;color:var(--red)}
 .badge.transcribing{background:#3a2f5f;color:var(--violet)} .badge.thinking{background:#4a3c12;color:var(--yellow)}
 .badge.speaking{background:#173f24;color:var(--green)} .badge.offline{background:#30363d;color:var(--dim)}
 .meter{flex:1;min-width:220px;max-width:460px}
 .bar{position:relative;height:14px;background:#0b0e13;border:1px solid var(--line);border-radius:4px;overflow:hidden}
 .fill{position:absolute;inset:0 auto 0 0;width:0;background:linear-gradient(90deg,#2ea043,#f2cc60,#ff7b72);
   transition:width .1s linear}
 .mark{position:absolute;top:-2px;bottom:-2px;width:2px}
 .mark.noise{background:var(--dim)} .mark.thr{background:var(--red)}
 .legend{font-size:11px;color:var(--dim);margin-top:3px;display:flex;gap:12px}
 .controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
 button,input{font:inherit;color:var(--text);background:#21262d;border:1px solid var(--line);
   border-radius:6px;padding:6px 10px} button{cursor:pointer} button:hover{border-color:var(--cyan)}
 input[type=text]{width:280px}
 main{max-width:1000px;margin:0 auto;padding:14px 18px 60px}
 .opts{color:var(--dim);font-size:12px;margin-bottom:10px;display:flex;gap:16px}
 .ev{display:grid;grid-template-columns:92px 110px 1fr;gap:10px;padding:6px 8px;border-bottom:1px solid #1b2028;
   align-items:start}
 .ev .t{color:var(--dim);font-family:ui-monospace,Consolas,monospace;font-size:12px}
 .ev .k{font-weight:600;font-size:12px;text-transform:uppercase}
 .ev .x{white-space:pre-wrap;word-break:break-word}
 .ev .s{color:var(--dim);font-size:12px;margin-left:6px}
 .wake_heard .k{color:#58a6ff;opacity:.8} .wake_heard .x{color:var(--dim)}
 .wake{background:#0f2433} .wake .k{color:var(--cyan)}
 .record .k{color:var(--violet)} .no_speech .k{color:var(--yellow)}
 .transcript{background:#0f2a17} .transcript .k{color:var(--green)} .transcript .x{font-size:16px;color:#fff}
 .response{background:#2b2410} .response .k{color:var(--yellow)} .response .x{font-size:15px}
 .listening .k,.listening .x{color:var(--cyan)}
 .picture{background:#2a1430} .picture .k{color:var(--violet)}
 .rag{background:#14203a} .rag .k{color:#79c0ff}
 .llm_sentence .k{color:var(--dim)} .llm_sentence .x{color:var(--dim)}
 .error{background:#3a1515} .error .k{color:var(--red)} .info .k{color:#58a6ff}
 .sep{height:10px;border-bottom:1px dashed var(--line);margin-bottom:6px}
 audio{height:28px;vertical-align:middle;margin-left:8px}
 #conn{font-size:12px;color:var(--dim)}
</style></head><body>
<header>
  <h1>🤖 JARVIS</h1>
  <span id="state" class="badge offline">offline</span>
  <div class="meter">
    <div class="bar"><div id="fill" class="fill"></div>
      <div id="noise" class="mark noise"></div><div id="thr" class="mark thr"></div></div>
    <div class="legend"><span>mic level <b id="lvl">0</b></span>
      <span>▮ noise <b id="nz">0</b></span><span style="color:var(--red)">▮ speech threshold <b id="th">0</b></span></div>
  </div>
  <div class="controls">
    <button id="wakeBtn" title="Skip the wake word and start recording">🔔 Simulate wake</button>
    <form id="ask" style="display:flex;gap:6px">
      <input id="q" type="text" placeholder="Type a question (skips the mic)…" autocomplete="off">
      <button>Ask</button></form>
    <button id="resetBtn" title="Clear conversation memory">🧹</button>
  </div>
  <span id="conn">connecting…</span>
</header>
<main>
  <div class="opts">
    <label><input type="checkbox" id="showHeard"> show what the wake detector hears</label>
    <label><input type="checkbox" id="showSent"> show streamed sentences</label>
    <label><input type="checkbox" id="autoscroll" checked> newest on top</label>
    <button id="clear" style="padding:2px 8px">clear view</button>
  </div>
  <div id="log"></div>
</main>
<script>
const $=id=>document.getElementById(id), log=$('log');
const LABEL={wake_heard:'heard',wake:'wake',record:'audio',no_speech:'no speech',transcript:'you said',
  llm_sentence:'sentence',response:'jarvis',rag:'knowledge',picture:'picture',listening:'ready',error:'error',info:'info'};
const MAXLVL=6000;
function pct(v){return Math.min(100,Math.sqrt(Math.max(0,v)/MAXLVL)*100)+'%'}
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function setState(s){const b=$('state');b.textContent=s;b.className='badge '+s}
function level(e){$('fill').style.width=pct(e.level);$('noise').style.left=pct(e.noise);
  $('thr').style.left=pct(e.threshold);$('lvl').textContent=e.level;$('nz').textContent=e.noise;
  $('th').textContent=e.threshold||'–'}
function visible(e){if(e.type==='wake_heard')return $('showHeard').checked;
  if(e.type==='llm_sentence')return $('showSent').checked;return true}
function add(e){
  if(!LABEL[e.type])return;
  const d=document.createElement('div');d.className='ev '+e.type;d.dataset.type=e.type;
  if(!visible(e))d.style.display='none';
  let extra='';
  if(e.seconds!==undefined)extra+=`<span class="s">${e.seconds.toFixed(2)} s</span>`;
  if(e.first!==undefined)extra+=`<span class="s">first words after ${e.first.toFixed(2)} s</span>`;
  if(e.picture)extra+=`<br><a href="/pictures/${encodeURIComponent(e.picture)}" target="_blank"><img src="/pictures/${encodeURIComponent(e.picture)}" style="max-width:100%;max-height:360px;margin-top:6px;border-radius:6px"></a>`;
  if(e.file)extra+=`<audio controls preload="none" src="/recordings/${encodeURIComponent(e.file)}"></audio>`;
  d.innerHTML=`<span class="t">${esc(e.time)}</span><span class="k">${LABEL[e.type]}</span>
    <span class="x">${esc(e.text)}${extra}</span>`;
  const top=$('autoscroll').checked;
  top?log.prepend(d):log.append(d);
  if(e.type==='response'||e.type==='no_speech'){   // end of one interaction
    const s=document.createElement('div');s.className='sep';top?log.prepend(s):log.append(s)}
  while(log.children.length>600)log.removeChild($('autoscroll').checked?log.lastChild:log.firstChild);
}
function refilter(){for(const d of log.querySelectorAll('.ev'))d.style.display=visible({type:d.dataset.type})?'':'none'}
$('showHeard').onchange=$('showSent').onchange=refilter;
$('clear').onclick=()=>log.innerHTML='';
const post=(u,b)=>fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
$('wakeBtn').onclick=()=>post('/api/wake');
$('resetBtn').onclick=()=>post('/api/reset');
$('ask').onsubmit=ev=>{ev.preventDefault();const q=$('q').value.trim();if(q){post('/api/ask',{text:q});$('q').value=''}};
function connect(){
  const es=new EventSource('/events');
  es.onopen=()=>$('conn').textContent='● live';
  es.onerror=()=>{$('conn').textContent='○ reconnecting…';setState('offline')};
  es.onmessage=m=>{const e=JSON.parse(m.data);
    if(e.type==='snapshot'){log.innerHTML='';e.history.forEach(add);setState(e.status.state);level(e.status);return}
    if(e.type==='level')return level(e);
    if(e.type==='state')return setState(e.text);
    add(e)};
}
connect();
</script></body></html>"""
