"""Zero-dependency local web console (127.0.0.1 only) for instant voice/mode/monitor switching."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

# Whitelist of hot parameters that the local console is allowed to update live
CONSOLE_HOT_FIELDS = frozenset(
    {
        "main_mode",
        "performance_mode",
        "mode1_voice",
        "mode2_voice",
        "mode3_voice",
        "mute_mode1",
        "mute_mode2",
        "mute_mode3",
        "mode1_pitch_override",
        "mode2_mix_strategy",
        "duck_gain_db",
        "mode2_gain_db",
        "mode3_gain_db",
        "unload_backends_now",
    }
)

_CONSOLE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>全能声境 · OmniVoice 实时控制台</title>
<style>
  :root {
    --bg: #12101a;
    --panel: #1b1726;
    --panel-2: #231e31;
    --border: #332c47;
    --text: #f3effb;
    --muted: #a39bb8;
    --accent: #8b5cf6;
    --accent-hover: #9f7aea;
    --accent-soft: rgba(139, 92, 246, 0.18);
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --radius: 12px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 18px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
    font-size: 14px;
    line-height: 1.45;
  }
  .wrap { max-width: 1080px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 18px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: 0.3px; }
  .badge {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
    font-size: 12px; background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: #64748b; }
  .dot.ready { background: var(--green); box-shadow: 0 0 8px rgba(34,197,94,0.6); }
  .dot.starting { background: var(--amber); }
  .dot.failed { background: var(--red); }
  .top-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .btn {
    cursor: pointer; border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
    padding: 7px 13px; border-radius: 9px; font-size: 13px; font-weight: 500; transition: all .15s;
  }
  .btn:hover { border-color: var(--accent); background: #2c2540; }
  .btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .btn.primary:hover { background: var(--accent-hover); }
  .btn.danger { border-color: rgba(239,68,68,0.45); color: #fca5a5; }
  .btn.danger:hover { background: rgba(239,68,68,0.18); border-color: var(--red); color: #fff; }
  .btn.active { background: var(--accent); border-color: var(--accent); color: #fff; box-shadow: 0 0 0 2px var(--accent-soft); }

  .mode-bar {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;
  }
  .mode-btn {
    cursor: pointer; padding: 14px 16px; border-radius: var(--radius);
    background: var(--panel); border: 1px solid var(--border); color: var(--text);
    text-align: left; transition: all .15s; display: flex; flex-direction: column; gap: 4px;
  }
  .mode-btn:hover { border-color: var(--accent); transform: translateY(-1px); }
  .mode-btn.active { background: var(--accent-soft); border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
  .mode-btn strong { font-size: 15px; }
  .mode-btn span { font-size: 12px; color: var(--muted); }

  .grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
  @media (max-width: 860px) { .grid3, .mode-bar { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 16px; display: flex; flex-direction: column; gap: 12px;
  }
  .card-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .card-head h2 { margin: 0; font-size: 15px; font-weight: 650; }
  .tag { font-size: 11px; padding: 2px 8px; border-radius: 6px; background: var(--panel-2); color: var(--muted); }

  label.field { display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: var(--muted); }
  select, input[type="text"], textarea {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 9px; padding: 9px 11px; font-size: 14px; outline: none; font-family: inherit;
  }
  select:focus, input[type="text"]:focus, textarea:focus { border-color: var(--accent); }

  .toggles { display: flex; flex-wrap: wrap; gap: 8px; }
  .chip {
    cursor: pointer; user-select: none; padding: 6px 11px; border-radius: 8px; font-size: 12.5px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--muted); transition: all .15s;
  }
  .chip:hover { border-color: var(--accent); color: var(--text); }
  .chip.on { background: var(--accent-soft); border-color: var(--accent); color: #ede9fe; }
  .chip.mute-on { background: rgba(239,68,68,0.18); border-color: var(--red); color: #fecaca; }

  .slider-row { display: flex; align-items: center; gap: 10px; }
  .slider-row input[type="range"] { flex: 1; accent-color: var(--accent); }
  .slider-val { min-width: 48px; text-align: right; font-variant-numeric: tabular-nums; font-size: 13px; color: var(--text); }

  .speak-box { display: flex; gap: 8px; }
  .speak-box input { flex: 1; }

  .seg { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .seg button { padding: 6px 8px; font-size: 12px; }

  .footer {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    padding: 10px 14px; border-radius: var(--radius); background: var(--panel); border: 1px solid var(--border);
    font-size: 12px; color: var(--muted);
  }
  .toast { color: #c4b5fd; font-weight: 500; min-height: 18px; }
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <h1>全能声境 · OmniVoice</h1>
      <span class="badge" id="vcBadge"><span class="dot" id="vcDot"></span><span id="vcText">RVC 检测中</span></span>
      <span class="badge" id="ttsBadge"><span class="dot" id="ttsDot"></span><span id="ttsText">TTS 检测中</span></span>
    </div>
    <div class="top-actions">
      <button class="btn" id="btnFast" onclick="setPerf('fast_switch')">快速切换（常驻）</button>
      <button class="btn" id="btnSaver" onclick="setPerf('game_saver')">3A 节能（自动释显存）</button>
      <button class="btn danger" onclick="unloadNow()">立即释放显存</button>
    </div>
  </header>

  <section class="mode-bar">
    <button class="mode-btn" id="mode_passthrough" onclick="setMode('passthrough')">
      <strong>原声直通</strong>
      <span>保留降噪与人声分离，零额外变声延迟</span>
    </button>
    <button class="mode-btn" id="mode_vc" onclick="setMode('vc')">
      <strong>模式 1 · 实时变声 (RVC)</strong>
      <span>本地 Applio 低延迟流式变声，独立选择 RVC 角色</span>
    </button>
    <button class="mode-btn" id="mode_asr_tts" onclick="setMode('asr_tts')">
      <strong>模式 3 · 识别转 TTS</strong>
      <span>说话转文字再合成，独立选择识别 TTS 角色</span>
    </button>
  </section>

  <section class="grid3">
    <div class="card">
      <div class="card-head">
        <h2>模式 1 · 实时变声 (RVC)</h2>
        <span class="tag">独立 RVC 模型</span>
      </div>
      <label class="field">
        变声角色模型
        <select id="selMode1" onchange="patch({mode1_voice: this.value})"></select>
      </label>
      <label class="field">
        半音变调微调
        <div class="slider-row">
          <input type="range" id="pitchRange" min="-12" max="12" step="1" value="0"
                 oninput="document.getElementById('pitchVal').textContent = (this.value > 0 ? '+' : '') + this.value + ' st'"
                 onchange="patch({mode1_pitch_override: Number(this.value)})" />
          <span class="slider-val" id="pitchVal">0 st</span>
          <button class="btn" style="padding:4px 8px;font-size:12px" onclick="patch({mode1_pitch_override: 0})">归零</button>
        </div>
      </label>
      <div class="toggles">
        <button class="chip" id="chipMute1" onclick="toggle('mute_mode1')">静音主麦/变声</button>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>模式 2 · 手动打字 TTS</h2>
        <span class="tag">独立输出口 tts_audio</span>
      </div>
      <label class="field">
        手动 TTS 角色模型
        <select id="selMode2" onchange="patch({mode2_voice: this.value})"></select>
      </label>
      <label class="field">
        与主麦叠声策略（单口兼容时生效）
        <div class="seg">
          <button class="btn" id="mix_mix" onclick="patch({mode2_mix_strategy:'mix'})">双轨叠加</button>
          <button class="btn" id="mix_duck" onclick="patch({mode2_mix_strategy:'duck'})">闪避主麦</button>
          <button class="btn" id="mix_solo" onclick="patch({mode2_mix_strategy:'solo'})">播报独奏</button>
        </div>
      </label>
      <div class="toggles">
        <button class="chip" id="chipMute2" onclick="toggle('mute_mode2')">静音手动 TTS</button>
      </div>
      <div class="speak-box">
        <input type="text" id="speakInput" placeholder="输入文字回车直接朗读..." onkeydown="if(event.key==='Enter') sendSpeak()" />
        <button class="btn primary" onclick="sendSpeak()">朗读</button>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>模式 3 · 识别转 TTS</h2>
        <span class="tag">独立输出口 asr_tts_audio</span>
      </div>
      <label class="field">
        识别转 TTS 角色模型
        <select id="selMode3" onchange="patch({mode3_voice: this.value})"></select>
      </label>
      <div class="toggles">
        <button class="chip" id="chipMute3" onclick="toggle('mute_mode3')">静音识别 TTS</button>
      </div>
      <div style="font-size:12px;color:var(--muted);margin-top:auto;">
        三路角色与音频出口完全独立：可在画布分别接音量调节与耳机监听，控制台点击即热生效，无需再点保存。
      </div>
    </div>
  </section>

  <footer class="footer">
    <div class="toast" id="toast">已连接实时音频管线</div>
    <div style="display:flex;align-items:center;gap:10px;">
      <span id="metaStats">加载中...</span>
      <button class="btn" style="padding:5px 10px;font-size:12px" onclick="reloadProfiles()">刷新角色列表</button>
    </div>
  </footer>
</div>

<script>
let state = null;
let toastTimer = null;

function notify(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.textContent = '实时热更新已就绪（修改即生效）'; }, 2600);
}

function fillSelect(id, items, current, emptyLabel) {
  const sel = document.getElementById(id);
  const prev = sel.dataset.sig || '';
  const sig = JSON.stringify(items.map(x => [x.id, x.label]));
  if (prev !== sig) {
    sel.innerHTML = '';
    if (emptyLabel) {
      const opt0 = document.createElement('option');
      opt0.value = '';
      opt0.textContent = emptyLabel;
      sel.appendChild(opt0);
    }
    for (const item of items) {
      const opt = document.createElement('option');
      opt.value = item.id;
      opt.textContent = item.label + (item.ready ? '' : '（缺文件）');
      sel.appendChild(opt);
    }
    sel.dataset.sig = sig;
  }
  if (document.activeElement !== sel) {
    sel.value = current || '';
  }
}

function setBadge(prefix, ready, stateCode, extAttached, latencyMs, label) {
  const dot = document.getElementById(prefix + 'Dot');
  const txt = document.getElementById(prefix + 'Text');
  dot.className = 'dot ' + (ready ? 'ready' : stateCode === 1 ? 'starting' : stateCode === -1 ? 'failed' : '');
  const modeStr = ready ? (extAttached ? '外部直连' : '已就绪') : (stateCode === 1 ? '启动中' : stateCode === -1 ? '异常' : '待机');
  const latStr = latencyMs > 0 ? ` · ${Math.round(latencyMs)}ms` : '';
  txt.textContent = `${label}：${modeStr}${latStr}`;
}

function render(data) {
  state = data;
  const s = data.settings || {};
  const m = data.monitor || {};
  const profiles = data.profiles || [];

  // Mode buttons
  for (const mode of ['passthrough', 'vc', 'asr_tts']) {
    document.getElementById('mode_' + mode).classList.toggle('active', s.main_mode === mode);
  }
  document.getElementById('btnFast').classList.toggle('active', s.performance_mode === 'fast_switch');
  document.getElementById('btnSaver').classList.toggle('active', s.performance_mode === 'game_saver');

  // Engine badges
  setBadge('vc', m.vc_ready, m.vc_backend_state, m.vc_external_attached, m.vc_latency_ms, 'RVC');
  setBadge('tts', m.tts_ready, m.tts_backend_state, m.tts_external_attached, m.tts_first_chunk_ms, 'TTS');

  // Filtered per-track voice dropdowns (decoupled!)
  const vcVoices = profiles.filter(p => p.vc_enabled);
  const ttsVoices = profiles.filter(p => p.tts_enabled);
  fillSelect('selMode1', vcVoices, s.mode1_voice, '自动选择首个 RVC 角色');
  fillSelect('selMode2', ttsVoices, s.mode2_voice, '自动选择首个 TTS 角色');
  fillSelect('selMode3', ttsVoices, s.mode3_voice, '跟随模式 2 角色');

  // Pitch slider
  const pitch = Number(s.mode1_pitch_override || 0);
  const pr = document.getElementById('pitchRange');
  if (document.activeElement !== pr) {
    pr.value = pitch;
    document.getElementById('pitchVal').textContent = (pitch > 0 ? '+' : '') + pitch + ' st';
  }

  // Mix strategy
  for (const k of ['mix', 'duck', 'solo']) {
    document.getElementById('mix_' + k).classList.toggle('active', s.mode2_mix_strategy === k);
  }

  // Toggle chips
  document.getElementById('chipMute1').className = 'chip' + (s.mute_mode1 ? ' mute-on' : '');
  document.getElementById('chipMute2').className = 'chip' + (s.mute_mode2 ? ' mute-on' : '');
  document.getElementById('chipMute3').className = 'chip' + (s.mute_mode3 ? ' mute-on' : '');

  document.getElementById('metaStats').textContent =
    `角色 ${profiles.length} 个 · 队列 M2:${m.mode2_queue_depth || 0} M3:${m.mode3_queue_depth || 0} · 连接模式 ${s.connection_mode || 'auto'}`;
}

async function fetchState() {
  try {
    const r = await fetch('/api/state', { cache: 'no-store' });
    if (r.ok) render(await r.json());
  } catch (e) {
    document.getElementById('toast').textContent = '等待 ObliviousMic 音频会话启动...';
  }
}

async function patch(change) {
  const r = await fetch('/api/update', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(change),
  });
  if (r.ok) {
    render(await r.json());
    notify('已实时生效');
  }
}

function setMode(m) { patch({ main_mode: m }); }
function setPerf(p) { patch({ performance_mode: p, unload_backends_now: false }); }
function toggle(k) {
  if (!state) return;
  patch({ [k]: !Boolean(state.settings[k]) });
}

async function sendSpeak() {
  const inp = document.getElementById('speakInput');
  const text = inp.value.trim();
  if (!text) return;
  inp.value = '';
  const r = await fetch('/api/speak', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  });
  if (r.ok) notify('已发送朗读：' + text.slice(0, 24));
}

async function reloadProfiles() {
  const r = await fetch('/api/reload_profiles', { method: 'POST' });
  if (r.ok) {
    render(await r.json());
    notify('已重新加载角色列表');
  }
}

async function unloadNow() {
  const r = await fetch('/api/unload', { method: 'POST' });
  if (r.ok) {
    render(await r.json());
    notify('已释放全部本地受管后端显存');
  }
}

fetchState();
setInterval(fetchState, 1200);
</script>
</body>
</html>
"""


class LocalConsoleServer:
    """Lightweight loopback-only HTTP UI server bound to a running OmniVoiceModule."""

    def __init__(
        self,
        *,
        port: int,
        get_state: Callable[[], dict[str, Any]],
        apply_update: Callable[[dict[str, Any]], dict[str, Any]],
        enqueue_speak: Callable[[str], bool],
        reload_profiles: Callable[[], dict[str, Any]],
        unload_now: Callable[[], dict[str, Any]],
    ) -> None:
        self._requested_port = int(port)
        self._get_state = get_state
        self._apply_update = apply_update
        self._enqueue_speak = enqueue_speak
        self._reload_profiles = reload_profiles
        self._unload_now = unload_now
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.actual_port: int = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.actual_port}" if self.actual_port else ""

    def start(self) -> str:
        if self._server is not None:
            return self.url

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or "0")
                if length <= 0 or length > 65536:
                    return {}
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else {}

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    raw = _CONSOLE_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if path == "/api/state":
                    try:
                        self._send_json(outer._get_state())
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=500)
                    return
                self._send_json({"ok": False, "error": "not_found"}, status=404)

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                try:
                    if path == "/api/update":
                        body = self._read_json()
                        filtered = {k: v for k, v in body.items() if k in CONSOLE_HOT_FIELDS}
                        self._send_json(outer._apply_update(filtered))
                        return
                    if path == "/api/speak":
                        body = self._read_json()
                        text = str(body.get("text", "")).strip()
                        ok = outer._enqueue_speak(text) if text else False
                        self._send_json({"ok": ok})
                        return
                    if path == "/api/reload_profiles":
                        self._send_json(outer._reload_profiles())
                        return
                    if path == "/api/unload":
                        self._send_json(outer._unload_now())
                        return
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return
                self._send_json({"ok": False, "error": "not_found"}, status=404)

        for candidate in range(self._requested_port, self._requested_port + 10):
            try:
                srv = ThreadingHTTPServer(("127.0.0.1", candidate), _Handler)
                srv.daemon_threads = True
                self._server = srv
                self.actual_port = int(srv.server_address[1])
                break
            except OSError:
                continue

        if self._server is None:
            return ""

        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="omnivoice-local-console",
            daemon=True,
        )
        self._thread.start()
        return self.url

    def stop(self) -> None:
        srv = self._server
        self._server = None
        self.actual_port = 0
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
