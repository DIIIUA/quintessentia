"""Lightweight Zero-Dependency LAN Server + UDP Self-Broadcaster for Quintessentia.

Provides:
- Automatic LAN IPv4 discovery (`detect_lan_ips`) + clear console Connection Passport
- UDP LAN Beacon (`UDPLANBeacon` on port 8788): broadcasts JSON presence every 3s to
  `<subnet>.255` + `255.255.255.255` and replies immediately to `QUINTESSENTIA_DISCOVER?`
- `discover_lan_servers()` client scanner for `quintessentia discover`
- Multi-threaded `ThreadingHTTPServer` (`0.0.0.0:8787`) serving:
  - `GET /` — Built-in zero-CDN dark-mode LAN Web Chat UI (works offline on any phone/PC!)
  - `GET /api/info` & `GET /health` — Live node telemetry + connection credentials
  - `GET /v1/models` — OpenAI-compatible model listing
  - `POST /v1/chat/completions` — OpenAI-compatible JSON & `stream: true` SSE
    (`delta.reasoning_content` for `<think>` + `delta.content` for final answer)
  - `POST /v1/chat/stop` — stop the running generation immediately
- One generation at a time: a new request (or a closed client socket, detected even during
  prefill and `<think>` buffering) cancels the running one and waits for its VRAM cleanup
- Rotating server log (`logs/server.log`), request body limit (413), optional Bearer API key
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import ipaddress
import json
import logging
import logging.handlers
import math
import os
from pathlib import Path
import select
import socket
import sys
import threading
import time
import traceback
from typing import Any
import uuid
from .i18n import get_lang, tr
from .runtime_config import compute_runtime_limits, model_context_limit
from .token_ledger import is_forgemind_compaction
from .tool_calling import (
    StreamingToolCallGuard,
    is_tool_choice_none,
    normalize_inline_tool_calls,
    parse_tool_calls,
)


_TOOL_PREVIEW = "[Вложения из результатов инструментов предыдущего шага. Это данные инструментов, а не новое поручение пользователя.]"


def _tool_preview_count(history: list[dict[str, Any]], message: dict[str, Any]) -> int:
    """Recognize only ForgeMind's automatically attached previews after a completed batch."""
    parts = message.get("content")
    if (message.get("role") != "user" or not isinstance(parts, list) or len(parts) < 2
            or parts[0] != {"type": "text", "text": _TOOL_PREVIEW}):
        return 0
    for part in parts[1:]:
        if not isinstance(part, dict) or part.get("type") != "image_url":
            return 0
        image = part.get("image_url")
        url = image.get("url") if isinstance(image, dict) else None
        if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url[:96]:
            return 0
    results = []
    for previous in reversed(history):
        if previous.get("role") == "tool":
            call_id = previous.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id or not str(previous.get("content") or "").strip():
                return 0
            results.append(call_id)
            continue
        calls = previous.get("tool_calls")
        if (results and previous.get("role") == "assistant" and isinstance(calls, list)
                and len(calls) == len(results) == len(set(results))
                and all(isinstance(c, dict) and isinstance(c.get("id"), str) for c in calls)
                and {c["id"] for c in calls} == set(results)):
            return len(parts) - 1
        break
    return 0


class _ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR permits two active listeners and routes clients to the stale model.
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


DISCOVER_MAGIC = b"QUINTESSENTIA_DISCOVER?"
DEFAULT_HTTP_PORT = 8787
DEFAULT_BEACON_PORT = 8788


class _IncompleteCompaction(Exception):
    """A partial result must never replace the caller's original history."""


def _complete_summary(event: dict[str, Any] | None) -> str:
    if event is None or event["metrics"].get("finish_reason") != "stop":
        raise _IncompleteCompaction("Summary did not finish. Keep the original history and retry with a smaller fragment.")
    answer = event["answer_text"]
    if not answer.strip():
        raise _IncompleteCompaction("The model returned an empty summary.")
    return answer


def detect_lan_ips() -> tuple[str, list[str]]:
    """Detects primary route LAN IPv4 and all non-loopback IPv4 interfaces on the host."""
    primary = "127.0.0.1"
    for probe_target in ("192.168.1.1", "10.255.255.255", "8.8.8.8"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe_target, 80))
                cand = s.getsockname()[0]
                if cand and not cand.startswith("127.") and not cand.startswith("169.254."):
                    primary = cand
                    break
        except OSError:
            continue

    found: list[str] = []
    if primary != "127.0.0.1":
        found.append(primary)
    try:
        hostname = socket.gethostname()
        _, _, ips = socket.gethostbyname_ex(hostname)
        for ip in ips:
            if ip and not ip.startswith("127.") and not ip.startswith("169.254.") and ip not in found:
                found.append(ip)
    except OSError:
        pass

    # Prefer physical RFC1918 192.168.x.x / 10.x.x.x as primary if primary fell on virtual 172.16-31.x.x
    def _rank_ip(ip_s: str) -> int:
        if ip_s.startswith("192.168."):
            return 0
        if ip_s.startswith("10."):
            return 1
        return 2

    if found:
        found_sorted = sorted(found, key=lambda x: (0 if x == primary and _rank_ip(x) <= 1 else 1, _rank_ip(x)))
        primary = found_sorted[0]
        return primary, found_sorted
    return "127.0.0.1", ["127.0.0.1"]


def _subnet_broadcast_targets(lan_ips: list[str]) -> list[str]:
    targets = ["255.255.255.255"]
    for ip_s in lan_ips:
        try:
            ip_obj = ipaddress.IPv4Address(ip_s)
            if ip_obj.is_loopback:
                continue
            parts = ip_s.split(".")
            bcast24 = f"{parts[0]}.{parts[1]}.{parts[2]}.255"
            if bcast24 not in targets:
                targets.append(bcast24)
        except ValueError:
            continue
    return targets


class UDPLANBeacon:
    """Broadcasts server presence over UDP and answers `QUINTESSENTIA_DISCOVER?` queries on the LAN."""

    def __init__(
        self,
        payload_fn,
        lan_ips: list[str],
        beacon_port: int = DEFAULT_BEACON_PORT,
        interval_s: float = 3.0,
    ):
        self.payload_fn = payload_fn
        self.lan_ips = lan_ips
        self.beacon_port = int(beacon_port)
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self.packets_sent = 0
        self.discoveries_answered = 0

    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", self.beacon_port))
        if self.beacon_port == 0:
            self.beacon_port = int(sock.getsockname()[1])
        sock.settimeout(0.5)
        self._sock = sock
        self._thread = threading.Thread(target=self._loop, name="quintessentia-lan-beacon", daemon=True)
        self._thread.start()

    def _encode_packet(self) -> bytes:
        data = self.payload_fn()
        return json.dumps(data, ensure_ascii=False).encode("utf-8")

    def _loop(self) -> None:
        targets = _subnet_broadcast_targets(self.lan_ips)
        next_bcast = 0.0
        sock = self._sock
        if sock is None:
            return
        while not self._stop.is_set():
            now = time.monotonic()
            if now >= next_bcast:
                pkt = self._encode_packet()
                for tgt in targets:
                    try:
                        sock.sendto(pkt, (tgt, self.beacon_port))
                        self.packets_sent += 1
                    except OSError:
                        pass
                next_bcast = now + self.interval_s

            try:
                msg, addr = sock.recvfrom(4096)
                if msg.strip().startswith(DISCOVER_MAGIC):
                    pkt = self._encode_packet()
                    sock.sendto(pkt, addr)
                    self.discoveries_answered += 1
            except socket.timeout:
                continue
            except OSError:
                break

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None


def discover_lan_servers(timeout_s: float = 2.0, beacon_port: int = DEFAULT_BEACON_PORT) -> list[dict[str, Any]]:
    """Actively probes the LAN via UDP broadcast + listens for Quintessentia beacons."""
    _, lan_ips = detect_lan_ips()
    targets = _subnet_broadcast_targets(lan_ips)
    targets.append("127.0.0.1")

    discovered: dict[str, dict[str, Any]] = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP) as probe_sock:
        probe_sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        probe_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe_sock.bind(("0.0.0.0", 0))
        probe_sock.settimeout(0.25)

        deadline = time.monotonic() + float(timeout_s)
        sent_rounds = 0
        while time.monotonic() < deadline:
            if sent_rounds < 2:
                for tgt in targets:
                    try:
                        probe_sock.sendto(DISCOVER_MAGIC, (tgt, int(beacon_port)))
                    except OSError:
                        pass
                sent_rounds += 1
            try:
                raw, addr = probe_sock.recvfrom(8192)
                info = json.loads(raw.decode("utf-8", errors="replace"))
                if info.get("service") == "quintessentia":
                    key = f"{info.get('lan_ip', addr[0])}:{info.get('http_port', DEFAULT_HTTP_PORT)}"
                    info["responder_ip"] = addr[0]
                    discovered[key] = info
            except (socket.timeout, json.JSONDecodeError):
                continue
            except OSError:
                break

    return list(discovered.values())


def format_connection_passport(passport: dict[str, Any]) -> str:
    """Formats a crisp, copy-paste-ready LAN Connection Passport for terminal output."""
    lan_url = passport["lan_web_url"]
    local_url = passport["local_web_url"]
    oai_url = passport["openai_base_url"]
    model_id = passport["model_id"]
    api_key = passport["api_key"]
    auth_mode = "REQUIRED (Bearer)" if passport.get("require_auth") else "Optional (accepts any Bearer key)"
    extra_ips = [ip for ip in passport.get("all_lan_ips", []) if ip != passport["lan_ip"]]
    extra_line = f"\n  Alt LAN IPs     : {', '.join(f'http://{ip}:{passport['http_port']}' for ip in extra_ips)}" if extra_ips else ""
    lim = passport.get("limits") if isinstance(passport.get("limits"), dict) else None
    limits_line = ""
    if lim and lim.get("effective_context_length"):
        fast_str = f" | fast_vram={lim['fast_vram_context_length']}" if lim.get("fast_vram_context_length") else ""
        limits_line = (
            f"  Auto Limits     : ctx={lim['effective_context_length']}{fast_str} "
            f"(native={lim.get('native_context_length') or '?'}) | "
            f"max_in={lim.get('max_input_tokens')} | max_out={lim.get('max_output_tokens')} "
            f"[{lim.get('context_limit_source', 'auto')}]\n"
        )
        fill = lim.get("context_simulation")
        if fill:
            limits_line += (
                f"  Virtual KV fill : {fill['tokens']} tokens before rounding | "
                f"GPU/RAM/disk layers={fill.get('gpu_layers', 0)}/{fill.get('ram_layers', 0)}/"
                f"{fill.get('disk_layers', 0)} | staging={fill.get('staging_slots', 0)}\n"
            )
    cal = passport.get("calibration") if isinstance(passport.get("calibration"), dict) else None
    cal_line = ""
    if cal and cal.get("ok"):
        pcie_s = f" | PCIe={cal['pcie_h2d_gb_s']} GB/s" if cal.get("pcie_h2d_gb_s") else ""
        cal_line = (
            f"  Calibration     : chunk_ws={cal.get('chunk_workspace_mib')} MiB | "
            f"prefill={cal.get('prefill_tok_per_s')} tok/s | decode={cal.get('decode_tok_per_s')} tok/s{pcie_s}\n"
        )

    return (
        "\n"
        "================================================================================\n"
        "  QUINTESSENTIA LAN NODE — READY FOR CONNECTIONS\n"
        "================================================================================\n"
        f"  Node Hostname   : {passport['hostname']} ({passport['gpu_name']}, mode={passport['vram_mode']})\n"
        f"  Model ID        : {model_id}"
        + (f" [{passport['backend']} / {passport['weight_format']}]" if passport.get("weight_format") else "")
        + "\n"
        + limits_line
        + cal_line
        + f"  Local Browser   : {local_url}\n"
        f"  LAN Web Chat    : {lan_url}{extra_line}\n"
        f"  OpenAI Base URL : {oai_url}\n"
        f"  API Key         : {api_key}  [{auth_mode}]\n"
        f"  LAN UDP Beacon  : UDP :{passport['beacon_port']} (broadcast every 3s + `quintessentia discover`)\n"
        "--------------------------------------------------------------------------------\n"
        "  1) Find from any PC on the same Wi-Fi / LAN:\n"
        "       quintessentia.cmd discover\n\n"
        "  2) Quick curl test (streaming SSE):\n"
        f'       curl -N {oai_url}/chat/completions -H "Content-Type: application/json" '
        f'-H "Authorization: Bearer {api_key}" '
        f'-d "{{\\"model\\":\\"{model_id}\\",\\"stream\\":true,\\"messages\\":[{{\\"role\\":\\"user\\",\\"content\\":\\"{tr("Hello!", "Привет!")}\\"}}]}}"\n\n'
        "  3) Connect Cursor / Continue / OpenWebUI / Python `openai`:\n"
        f'       client = OpenAI(base_url="{oai_url}", api_key="{api_key}")\n'
        "--------------------------------------------------------------------------------\n"
        "  Note (Windows Firewall): if other LAN devices cannot reach port "
        f"{passport['http_port']}, allow TCP {passport['http_port']} & UDP {passport['beacon_port']}:\n"
        f'       netsh advfirewall firewall add rule name="Quintessentia LAN" dir=in action=allow protocol=TCP localport={passport["http_port"]}\n'
        "================================================================================\n"
    )


WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quintessentia LAN Chat</title>
<style>
  :root { --bg:#0b0f17; --panel:#131a26; --border:#233044; --txt:#e6edf7; --muted:#8b9bb4; --acc:#38bdf8; --ok:#34d399; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--txt); display:flex; flex-direction:column; height:100vh; }
  header { padding:12px 18px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; }
  .brand { font-weight:700; font-size:16px; display:flex; align-items:center; gap:8px; }
  .dot { width:9px; height:9px; border-radius:50%; background:var(--ok); display:inline-block; box-shadow:0 0 8px var(--ok); }
  .badges { display:flex; flex-wrap:wrap; gap:8px; font-size:12px; color:var(--muted); align-items:center; }
  .badge { background:#1a2436; border:1px solid var(--border); padding:4px 9px; border-radius:999px; }
  .lang-btn { background:#1e293b; color:#e6edf7; border:1px solid var(--border); border-radius:999px; padding:4px 10px; height:auto; font-size:12px; font-weight:700; cursor:pointer; }
  .lang-btn:hover { border-color:var(--acc); color:var(--acc); }
  main { flex:1; overflow-y:auto; padding:18px; display:flex; flex-direction:column; gap:14px; max-width:940px; width:100%; margin:0 auto; }
  .msg { padding:13px 16px; border-radius:12px; line-height:1.55; white-space:pre-wrap; word-break:break-word; }
  .user { align-self:flex-end; background:#1e3a5f; border:1px solid #2d5488; max-width:82%; }
  .assistant { align-self:flex-start; background:var(--panel); border:1px solid var(--border); width:100%; }
  details.think { margin-bottom:10px; background:#0e1420; border:1px dashed #2b3b55; border-radius:8px; padding:8px 12px; color:var(--muted); font-size:13px; }
  details.think summary { cursor:pointer; color:var(--acc); font-weight:600; user-select:none; }
  .meta-foot { margin-top:8px; font-size:11.5px; color:var(--muted); }
  footer { padding:12px 18px; background:var(--panel); border-top:1px solid var(--border); }
  .bar { max-width:940px; margin:0 auto; display:flex; gap:10px; align-items:center; }
  textarea { flex:1; background:#0d131f; color:var(--txt); border:1px solid var(--border); border-radius:10px; padding:10px 12px; font-size:14px; resize:none; height:48px; font-family:inherit; }
  button { background:var(--acc); color:#06121e; border:none; border-radius:10px; padding:0 18px; height:48px; font-weight:700; cursor:pointer; }
  button:disabled { opacity:0.5; cursor:not-allowed; }
  label.chk { font-size:12.5px; color:var(--muted); display:flex; align-items:center; gap:5px; cursor:pointer; }
  .choices { display:grid; gap:4px; }
  .choices .chk { white-space:nowrap; }
  @media(max-width:550px) {
    .bar { flex-wrap:wrap; }
    .choices { display:flex; flex-basis:100%; gap:14px; }
    .bar textarea { min-width:0; }
  }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span> Quintessentia LAN Node <button class="lang-btn" id="langBtn" title="Switch language / Сменить язык">EN / RU</button><button class="lang-btn" id="keyBtn" title="Set Bearer API Key">Key</button></div>
  <div class="badges" id="badges">Loading node passport...</div>
</header>
<main id="chat"></main>
<footer>
  <div class="bar">
    <div class="choices">
      <label class="chk"><input type="checkbox" id="thinkChk" checked> &lt;think&gt;</label>
      <label class="chk"><input type="checkbox" id="relationChk" autocomplete="off"><span id="relationLabel"></span></label>
    </div>
    <textarea id="inp" placeholder="Ask the local LAN model... (Enter to send, Shift+Enter for newline)"></textarea>
    <button id="sendBtn">Send</button>
  </div>
</footer>
<script>
const chat = document.getElementById('chat');
const inp = document.getElementById('inp');
const sendBtn = document.getElementById('sendBtn');
const badges = document.getElementById('badges');
const thinkChk = document.getElementById('thinkChk');
const relationChk = document.getElementById('relationChk');
const relationLabel = document.getElementById('relationLabel');
relationChk.checked = false;
let relationOverride = false;
relationChk.addEventListener('change', () => { relationOverride = true; });
const langBtn = document.getElementById('langBtn');
const keyBtn = document.getElementById('keyBtn');
let historyMsgs = [];
let apiKeyVal = '';
try { apiKeyVal = localStorage.getItem('quint_api_key') || ''; } catch (e) {}
function authHeaders(extra) {
  const h = Object.assign({}, extra || {});
  if (apiKeyVal) h['Authorization'] = 'Bearer ' + apiKeyVal;
  return h;
}
keyBtn.onclick = () => {
  const v = prompt('API Key (Bearer token):', apiKeyVal);
  if (v !== null) {
    apiKeyVal = v.trim();
    try { localStorage.setItem('quint_api_key', apiKeyVal); } catch (e) {}
    refreshInfo();
  }
};

const I18N = {
  en: {
    loading: 'Loading node passport...',
    placeholder: 'Ask the local LAN model... (Enter to send, Shift+Enter for newline)',
    send: 'Send',
    stop: 'Stop',
    thinking: 'Thinking (<think>)...',
    relations: 'Develop links (experimental)',
    relationCounts: 'Develop · changed / evaluated block positions in first pass',
    relationHint: 'Updates hidden states between decoder blocks. Uncheck to use the original model.',
    showThinking: 'Show thinking (<think>)',
    stopped: 'Stopped',
    connErr: 'Connection error: ',
    ready: 'ready',
    btn: 'EN -> RU',
  },
  ru: {
    loading: 'Загрузка паспорта узла...',
    placeholder: 'Напиши запрос модели в локальной сети... (Enter — отправить, Shift+Enter — перенос)',
    send: 'Отправить',
    stop: 'Стоп',
    thinking: 'Размышление (<think>)...',
    relations: 'Развитие связей (эксп.)',
    relationCounts: 'Develop · изменено / проверено позиций в блоках за первый проход',
    relationHint: 'Меняет внутреннее состояние между блоками модели. Снимите флажок для исходного ответа.',
    showThinking: 'Показать размышление (<think>)',
    stopped: 'Остановлено',
    connErr: 'Ошибка соединения: ',
    ready: 'готов',
    btn: 'RU -> EN',
  }
};

let uiLang = localStorage.getItem('quint_lang') || ((navigator.language || '').toLowerCase().startsWith('ru') ? 'ru' : 'en');
function T(k) { return (I18N[uiLang] || I18N.en)[k] || I18N.en[k]; }
function applyLang(l, persist) {
  uiLang = (l === 'ru') ? 'ru' : 'en';
  document.documentElement.lang = uiLang;
  if (persist) { try { localStorage.setItem('quint_lang', uiLang); } catch (e) {} }
  inp.placeholder = T('placeholder');
  relationLabel.textContent = T('relations');
  relationLabel.parentElement.title = T('relationHint');
  sendBtn.textContent = activeCtrl ? T('stop') : T('send');
  langBtn.textContent = T('btn');
}
langBtn.onclick = () => { applyLang(uiLang === 'en' ? 'ru' : 'en', true); refreshInfo(); };

async function setLiveK(k) {
  try {
    const r = await fetch('/api/q1', {
      method: 'POST',
      headers: authHeaders({'Content-Type': 'application/json'}),
      body: JSON.stringify({q1_planes: k})
    });
    if (r.ok) await refreshInfo();
  } catch (e) {}
}

let serverLangApplied = false;
async function refreshInfo() {
  try {
    const r = await fetch('/api/info', {headers: authHeaders()});
    if (r.status === 401) {
      badges.innerHTML = '<span class="badge">Auth required — click Key to unlock</span>';
      return;
    }
    const d = await r.json();
    if (!serverLangApplied && !localStorage.getItem('quint_lang') && (d.language === 'en' || d.language === 'ru')) {
      serverLangApplied = true;
      applyLang(d.language, false);
    }
    const st = d.engine || {};
    if (!relationOverride && !activeCtrl) relationChk.checked = st.relation_mode === 'develop';
    const lm = st.last_metrics || {};
    const tps = lm.decode_tok_per_s ? `${lm.decode_tok_per_s} tok/s` : T('ready');
    const rb = lm.rssf_generation_balance || {};
    const tb = rb.turn_end_balance || {};
    const kvBadge = (lm.kv_gpu_layers || lm.kv_offloaded_layers) ? `<span class="badge">KV: ${lm.kv_gpu_layers || 0}G/${lm.kv_offloaded_layers || 0}R</span>` : '';
    const balBadge = (tb.d3_margin !== undefined) ? `<span class="badge">Balance: d3=${tb.d3_margin} (${tb.regime || 'OK'})</span>` : '';
    let kCtrl = '';
    if (d.weight_format === 'q1_cubes' && d.q1_planes_loaded) {
      const curK = d.q1_planes || d.q1_planes_loaded;
      const maxK = d.q1_planes_loaded;
      let btns = '';
      for (let i = 1; i <= maxK; i++) {
        const active = (i === curK) ? 'background:#2563eb;color:#fff;border-color:#60a5fa;' : 'background:#1e293b;color:#cbd5e1;border-color:#334155;';
        btns += `<button onclick="setLiveK(${i})" style="margin-left:3px;padding:1px 6px;border-radius:4px;border:1px solid;cursor:pointer;font-size:11px;height:auto;${active}">${i}</button>`;
      }
      kCtrl = `<span class="badge">Q1 K (root ${d.cube_root_bits || 8}b): ${btns}</span>`;
    }
    badges.innerHTML = `
      <span class="badge">Model: ${d.model_id}</span>
      <span class="badge">Format: ${d.weight_format || 'auto'}</span>
      ${kCtrl}
      <span class="badge">GPU: ${d.gpu_name} (${d.vram_mode})</span>
      <span class="badge">VRAM: ${st.allocated_vram_mib || 0} MiB</span>
      <span class="badge">Speed: ${tps}</span>
      ${kvBadge}${balBadge}
      <span class="badge">OpenAI API: ${d.openai_base_url}</span>`;
  } catch (e) {}
}

let activeCtrl = null;
applyLang(uiLang, false);
refreshInfo();

inp.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); if (!activeCtrl) sendPrompt(); }
});
sendBtn.onclick = () => { if (activeCtrl) stopGeneration(); else sendPrompt(); };

function stopGeneration() {
  if (activeCtrl) activeCtrl.abort();
  fetch('/v1/chat/stop', {method: 'POST', headers: authHeaders()}).catch(() => {});
}

async function sendPrompt() {
  const text = inp.value.trim();
  if (!text || activeCtrl) return;
  inp.value = '';
  activeCtrl = new AbortController();
  relationChk.disabled = true;
  sendBtn.textContent = T('stop');
  historyMsgs.push({role: 'user', content: text});

  const uDiv = document.createElement('div');
  uDiv.className = 'msg user';
  uDiv.textContent = text;
  chat.appendChild(uDiv);

  const aDiv = document.createElement('div');
  aDiv.className = 'msg assistant';
  const details = document.createElement('details');
  details.className = 'think';
  details.open = true;
  details.style.display = 'none';
  const summary = document.createElement('summary');
  summary.textContent = T('thinking');
  const thinkBody = document.createElement('div');
  details.appendChild(summary);
  details.appendChild(thinkBody);
  const ansBody = document.createElement('div');
  const metaFoot = document.createElement('div');
  metaFoot.className = 'meta-foot';
  aDiv.appendChild(details);
  aDiv.appendChild(ansBody);
  aDiv.appendChild(metaFoot);
  chat.appendChild(aDiv);
  chat.scrollTop = chat.scrollHeight;

  let fullAns = '';
  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      signal: activeCtrl.signal,
      headers: authHeaders({'Content-Type': 'application/json'}),
      body: JSON.stringify({
        messages: historyMsgs,
        stream: true,
        max_tokens: 1024,
        enable_thinking: thinkChk.checked,
        quintessentia_relation_mode: relationChk.checked ? 'develop' : 'original'
      })
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith('data: ')) continue;
        const payload = ln.slice(6).trim();
        if (payload === '[DONE]') continue;
        const j = JSON.parse(payload);
        const delta = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        if (delta.reasoning_content) {
          details.style.display = 'block';
          thinkBody.textContent += delta.reasoning_content;
        }
        if (delta.content) {
          if (details.open) details.open = false;
          summary.textContent = T('showThinking');
          fullAns += delta.content;
          ansBody.textContent = fullAns;
        }
        if (j.quintessentia_metrics) {
          const m = j.quintessentia_metrics;
          const acc = (m.spec_gate && m.spec_gate.overall_accept_rate_pct) || 0;
          const ec = m.expert_cache;
          const reuse = m.cached_prefix_tokens ? ` | Reused: ${m.cached_prefix_tokens} tok` : '';
          let extra = '';
          if (acc > 0 || (m.avg_tokens_per_backbone_pass && m.avg_tokens_per_backbone_pass > 1.0)) {
            extra = ` | MTP accept: ${acc}%`;
          } else if (ec && ec.slots > 0) {
            extra = ` | Expert cache: ${ec.hit_rate_pct}% (${ec.used_slots}/${ec.slots})`;
          }
          if (m.relations?.path === 'residual_stream_v1' && m.relations.first_forward_rows > 0) {
            const rows = Object.values(m.relations.first_forward_changed_rows || {});
            if (rows.length) {
              const changed = rows.reduce((total, count) => total + count, 0);
              extra += ` | ${T('relationCounts')} ${changed} / ${m.relations.first_forward_rows}`;
            }
          }
          metaFoot.textContent = `${m.decode_tok_per_s} tok/s | ${m.generated_tokens} tok${reuse}${extra} | Peak VRAM: ${m.peak_vram_mib} MiB`;
        }
        chat.scrollTop = chat.scrollHeight;
      }
    }
    historyMsgs.push({role: 'assistant', content: fullAns});
  } catch (err) {
    if (err.name === 'AbortError') {
      metaFoot.textContent = T('stopped');
      historyMsgs.push({role: 'assistant', content: fullAns});
    } else {
      ansBody.textContent = T('connErr') + err;
    }
  } finally {
    activeCtrl = null;
    relationChk.disabled = false;
    sendBtn.textContent = T('send');
    refreshInfo();
  }
}
</script>
</body>
</html>
"""


DEFAULT_MAX_REQUEST_BYTES = 16 * 1024 * 1024
DEFAULT_LOG_FILE = "logs/server.log"


class SafeRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """Rotating log that keeps writing when Windows refuses the rename (WinError 32: file in use)."""

    def doRollover(self) -> None:  # noqa: N802 (stdlib name)
        try:
            super().doRollover()
        except OSError:
            if self.stream is None:
                self.stream = self._open()


def setup_server_logger(log_file: str | Path | None) -> logging.Logger:
    """Creates the `quintessentia.server` logger writing INFO+ to both console and rotating UTF-8 file."""
    log = logging.getLogger("quintessentia.server")
    log.setLevel(logging.INFO)
    log.propagate = False
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    file_fmt = logging.Formatter("%(asctime)s %(levelname)s [%(threadName)s] %(message)s")
    console_fmt = logging.Formatter("%(asctime)s [SRV] %(message)s", datefmt="%H:%M:%S")
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = SafeRotatingFileHandler(path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8", delay=True)
        fh.setLevel(logging.INFO)
        fh.setFormatter(file_fmt)
        log.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(console_fmt)
    log.addHandler(ch)
    return log


def make_disconnect_probe(sock: socket.socket, interval_s: float = 0.05):
    """Returns a cheap callable that reports True once the client closed or reset the connection.

    The request body has been read completely, so a readable socket whose ``MSG_PEEK`` returns
    ``b""`` means the peer sent FIN (an HTTP client's ``call.cancel()``, a closed browser tab, ...).
    It runs during prefill and ``<think>`` buffering, when nothing is written to the socket.
    """
    state = {"last": 0.0, "closed": False}

    def probe() -> bool:
        if state["closed"]:
            return True
        now = time.monotonic()
        if now - state["last"] < interval_s:
            return False
        state["last"] = now
        try:
            readable, _, errored = select.select([sock], [], [sock], 0)
            if errored:
                state["closed"] = True
            elif readable and sock.recv(1, socket.MSG_PEEK) == b"":
                state["closed"] = True
        except (OSError, ValueError):
            state["closed"] = True
        return state["closed"]

    return probe


class GenerationTicket:
    """One request's claim on the GPU; its ``cancel_event`` is polled by the engine."""

    def __init__(self, seq: int, request_id: str):
        self.seq = seq
        self.request_id = request_id
        self.cancel_event = threading.Event()
        self.cancel_reason = ""
        self.started_at = 0.0
        self.client = ""
        self.client_id = ""
        self.tokens = 0
        self.phase = "PREFILL"
        self.first_token_at = 0.0
        self.first_token_count = 0
        self.tok_s = 0.0

    def cancel(self, reason: str) -> None:
        if not self.cancel_event.is_set():
            self.cancel_reason = reason
            self.cancel_event.set()


class ServerGenerationCoordinator:
    """Single-flight GPU access: at most one generation runs and holds VRAM at any time.

    With ``preempt=True`` (default) a new request cancels the running one and every older queued
    one, then waits until the old generation has finished its ``finally`` cleanup before it
    allocates anything. This is what keeps "Stop + send again" from stacking two KV caches.
    """

    def __init__(self, preempt: bool = True):
        self.preempt = bool(preempt)
        self._state_lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._seq = 0
        self._active: GenerationTicket | None = None
        self._last: GenerationTicket | None = None
        self._waiting: dict[int, GenerationTicket] = {}
        self.preemptions = 0
        self.completed = 0
        self.max_completed_prompt_tokens = 0

    def new_ticket(self, request_id: str, *, allow_preempt: bool = True) -> GenerationTicket:
        with self._state_lock:
            self._seq += 1
            ticket = GenerationTicket(self._seq, request_id)
            if self.preempt and allow_preempt:
                for other in [self._active, *self._waiting.values()]:
                    if other is not None and not other.cancel_event.is_set():
                        other.cancel(f"preempted by newer request {request_id}")
                        self.preemptions += 1
            self._waiting[ticket.seq] = ticket
            return ticket

    @contextmanager
    def gpu(self, ticket: GenerationTicket):
        """Holds the GPU for ``ticket``; raises ``GenerationCancelled`` if it is cancelled while queued."""
        from .unified_runtime import GenerationCancelled

        try:
            while not self._gpu_lock.acquire(timeout=0.05):
                if ticket.cancel_event.is_set():
                    raise GenerationCancelled("queue", ticket.cancel_reason)
        finally:
            with self._state_lock:
                self._waiting.pop(ticket.seq, None)
        try:
            if ticket.cancel_event.is_set():
                raise GenerationCancelled("queue", ticket.cancel_reason)
            with self._state_lock:
                self._active = ticket
                ticket.started_at = time.time()
            yield ticket
        finally:
            with self._state_lock:
                if self._active is ticket:
                    self._last = ticket
                    self._active = None
                self.completed += 1
            self._gpu_lock.release()

    def stop_current(self, reason: str = "stop request") -> bool:
        with self._state_lock:
            targets = [t for t in [self._active, *self._waiting.values()] if t is not None]
        for t in targets:
            t.cancel(reason)
        return bool(targets)

    def wait_idle(self, timeout_s: float = 3.0) -> bool:
        """Waits until any active GPU generation exits its cleanup block."""
        acquired = self._gpu_lock.acquire(timeout=max(0.0, float(timeout_s)))
        if acquired:
            self._gpu_lock.release()
        return acquired

    def snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            latest = self._active or self._last
            return {
                "busy": self._active is not None,
                "active_request": self._active.request_id if self._active else None,
                "queued": len(self._waiting),
                "preemptions": self.preemptions,
                "finished": self.completed,
                "max_completed_prompt_tokens": self.max_completed_prompt_tokens,
                "preempt_mode": self.preempt,
                "tokens": self._active.tokens if self._active else 0,
                "phase": self._active.phase if self._active else "READY",
                "tok_s": self._active.tok_s if self._active else 0.0,
                "started_at": self._active.started_at if self._active else None,
                "client": self._active.client if self._active else None,
                "latest_request": latest.request_id if latest else None,
                "client_id": latest.client_id if latest else None,
                "sequence": latest.seq if latest else 0,
                "latest_tokens": latest.tokens if latest else 0,
                "latest_started_at": latest.started_at if latest else None,
            }

    def update_live(self, ticket: GenerationTicket, event: dict[str, Any]) -> None:
        with self._state_lock:
            if self._active is not ticket:
                return
            count = event.get("tokens")
            if event.get("type") == "done":
                metrics = event.get("metrics") or {}
                count = metrics.get("generated_tokens", ticket.tokens)
                if metrics.get("finish_reason") in ("stop", "length") and count:
                    self.max_completed_prompt_tokens = max(
                        self.max_completed_prompt_tokens, int(metrics.get("prompt_tokens") or 0)
                    )
            if count is not None:
                ticket.tokens = max(ticket.tokens, int(count))
            if ticket.tokens and not ticket.first_token_at:
                ticket.first_token_at = time.monotonic()
                ticket.first_token_count = ticket.tokens
            elapsed = time.monotonic() - ticket.first_token_at if ticket.first_token_at else 0.0
            ticket.tok_s = (ticket.tokens - ticket.first_token_count) / elapsed if elapsed > 0 else 0.0
            ticket.phase = "DONE" if event.get("type") == "done" else ("THINKING" if event.get("phase") == "thinking" else "GENERATING")


class RequestError(Exception):
    def __init__(self, status: int, message: str, err_type: str = "invalid_request_error"):
        super().__init__(message)
        self.status = status
        self.message = message
        self.err_type = err_type


class QuintessentiaLANServer:
    """Self-contained LAN HTTP/SSE server + UDP LAN broadcaster wrapping `QuintessentiaUnifiedEngine`."""

    def __init__(
        self,
        engine: Any,
        host: str = "0.0.0.0",
        http_port: int = DEFAULT_HTTP_PORT,
        beacon_port: int = DEFAULT_BEACON_PORT,
        api_key: str = "quintessentia-local",
        require_auth: bool = False,
        enable_beacon: bool = True,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
        log_file: str | Path | None = DEFAULT_LOG_FILE,
        preempt: bool = True,
        body_timeout_s: float = 30.0,
        advertise_host: str | None = None,
        doctor_preflight: dict[str, Any] | None = None,
    ):
        self.engine = engine
        self.doctor_preflight = doctor_preflight if doctor_preflight is not None else getattr(engine, "doctor_preflight", None)
        self.host = host
        self.http_port = int(http_port)
        self.beacon_port = int(beacon_port)
        self.api_key = api_key
        self.require_auth = bool(require_auth)
        self.enable_beacon = bool(enable_beacon)
        self.max_request_bytes = int(max_request_bytes)
        self.body_timeout_s = float(body_timeout_s)
        self.log_file = str(log_file) if log_file else None
        self.log = setup_server_logger(self.log_file)
        self.coordinator = ServerGenerationCoordinator(preempt=preempt)
        self.hostname = socket.gethostname()
        self.lan_ip, self.all_lan_ips = detect_lan_ips()
        advertised = str(advertise_host if advertise_host is not None else os.environ.get("QUINTESSENTIA_ADVERTISE_HOST", "")).strip()
        if advertised:
            ip = ipaddress.IPv4Address(advertised)
            if ip.is_unspecified or ip.is_multicast:
                raise ValueError("advertise_host must be a reachable unicast IPv4 address")
            self.lan_ip = str(ip)
            self.all_lan_ips = [self.lan_ip] + [v for v in self.all_lan_ips if v != self.lan_ip]
        self._gpu = None
        self._gpu_ts = float("-inf")
        self._gpu_cache: dict[str, Any] = {}
        self._gpu_lock = threading.Lock()
        self.started_at = int(time.time())
        self._shutdown = threading.Event()
        self._httpd: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self.beacon: UDPLANBeacon | None = None
        self._startup_limits: dict[str, Any] | None = None

    def gpu_sample(self) -> dict[str, Any]:
        """Lazy, shared NVML reader; never imports HUD or starts subprocesses."""
        with self._gpu_lock:
            now = time.monotonic()
            if now - self._gpu_ts >= 0.5:
                try:
                    if self._gpu is None:
                        from .gpu_probe import DirectNVMLReader
                        self._gpu = DirectNVMLReader()
                    self._gpu_cache = self._gpu.poll() if self._gpu.ok else {}
                except Exception:
                    self._gpu_cache = {}
                self._gpu_ts = time.monotonic()
            return dict(self._gpu_cache)

    def telemetry_snapshot(self) -> dict[str, Any]:
        generation = self.coordinator.snapshot()
        beacon = getattr(self.engine, "_hud_beacon", None)
        state = beacon.snapshot() if beacon is not None and callable(getattr(beacon, "snapshot", None)) else {}
        state.update(port=self.http_port)
        if generation["latest_request"]:
            state.update(request_id=generation["latest_request"], client_id=generation["client_id"],
                         turn=generation["sequence"], pid=os.getpid(),
                         updated_ts=time.time())
            if not generation["busy"]:
                state.update(active=False, phase="DONE", tokens=generation["latest_tokens"],
                             started_at=generation["latest_started_at"], warmup=False)
        if generation["busy"]:
            state.update(active=True, tokens=generation["tokens"], phase=generation["phase"],
                         tok_s=generation["tok_s"], started_at=generation["started_at"],
                         client=generation["client"], request_id=generation["active_request"], warmup=False)
        return state

    def passport(self, *, snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
        from . import __version__
        st = snapshot if snapshot is not None else self.engine.status_snapshot()
        return {
            "service": "quintessentia",
            "product": "Quintessentia",
            "version": __version__,
            "hostname": self.hostname,
            "lan_ip": self.lan_ip,
            "all_lan_ips": self.all_lan_ips,
            "http_port": self.http_port,
            "beacon_port": self.beacon_port,
            "local_web_url": f"http://127.0.0.1:{self.http_port}",
            "lan_web_url": f"http://{self.lan_ip}:{self.http_port}",
            "openai_base_url": f"http://{self.lan_ip}:{self.http_port}/v1",
            "model_id": st.get("model_id", ""),
            "backend": st.get("backend"),
            "weight_format": st.get("weight_format"),
            "q1_planes": st.get("q1_planes"),
            "q1_planes_loaded": st.get("q1_planes_loaded"),
            "cube_root_bits": st.get("cube_root_bits"),
            "rssf_balance_enabled": st.get("rssf_balance_enabled", True),
            "gpu_name": st.get("gpu_name", "NONE"),
            "vram_mode": st.get("vram_mode", "normal"),
            "mtp_enabled": st.get("mtp_enabled", False),
            "api_key": self.api_key if not self.require_auth else "***protected***",
            "require_auth": self.require_auth,
            "auth_required": self.require_auth,
            "started_at": self.started_at,
        }

    def runtime_limits(self, *, snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
        # Discovery endpoints advertise the window measured once after model
        # load. Polling must not feed back KV already occupying this window.
        startup = self._startup_limits
        live = (snapshot or {}).get("limits")
        if startup is not None and startup.get("effective_context_length") is not None:
            limits = dict(startup)
            limits["context_window_basis"] = "startup"
            if isinstance(live, dict):
                # Remaining capacity for an independent allocation, NOT the
                # number of vacant positions in an existing chat.
                limits["live_context_length"] = live.get("estimated_fit_tokens")
                limits["live_fast_vram_context_length"] = live.get("fast_vram_context_length")
                limits["available_kv_mib"] = live.get("available_kv_mib")
        else:
            limits = dict(live) if isinstance(live, dict) else compute_runtime_limits(self.engine)
        # Advisory fallback only when live engine metrics couldn't resolve a field;
        # never overrides measured runtime limits.
        if isinstance(self.doctor_preflight, dict):
            hints = self.doctor_preflight.get("advisory_hints") or {}
            if limits.get("effective_context_length") is None and hints.get("max_context_tokens"):
                limits["effective_context_length"] = int(hints["max_context_tokens"])
                limits["context_limit_source"] = "doctor_preflight_advisory"
            if not limits.get("prefill_chunk_tokens") and hints.get("prefill_chunk_tokens"):
                limits["prefill_chunk_tokens"] = int(hints["prefill_chunk_tokens"])
        limits["max_request_bytes"] = self.max_request_bytes
        return limits

    def doctor_preflight_payload(self, *, snapshot: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Return advisory pre-launch doctor data paired with live server reality."""
        pf = self.doctor_preflight
        if not isinstance(pf, dict):
            return None
        st = snapshot if snapshot is not None else self.engine.status_snapshot()
        vp_est = pf.get("vram_plan") or {}
        rp_est = pf.get("ram_pool_plan") or {}
        vp_live = (st.get("vram_plan") or {}) if isinstance(st, dict) else {}
        rp_live = (st.get("ram_pool") or {}) if isinstance(st, dict) else {}
        mib = 1024 ** 2
        comparison = {
            "advisory": True,
            "predicted_ram_requested_mib": round(int(rp_est.get("requested_bytes") or 0) / mib, 1) if rp_est.get("requested_bytes") else None,
            "actual_ram_locked_mib": round(int(rp_live.get("physically_locked_bytes") or 0) / mib, 1) if rp_live else None,
            "predicted_vram_weights_mib": vp_est.get("weights_mib"),
            "actual_vram_weights_mib": vp_live.get("weights_mib"),
            "predicted_resident_layers": vp_est.get("resident_layers"),
            "actual_resident_layers": vp_live.get("resident_layers"),
            "layers_total": vp_live.get("layers_total") or vp_est.get("layers_total"),
            "predicted_q1_planes": (pf.get("advisory_hints") or {}).get("q1_planes"),
            "actual_q1_planes": st.get("q1_planes") if isinstance(st, dict) else None,
        }
        return {
            "advisory": True,
            "ok": bool(pf.get("ok", False)),
            "source": pf.get("source", "serve_preflight"),
            "generated_at": pf.get("generated_at"),
            "gpu_name": pf.get("gpu_name"),
            "cuda_available": pf.get("cuda_available"),
            "execution_device": pf.get("execution_device"),
            "model_dir": pf.get("model_dir"),
            "model_format": pf.get("model_format"),
            "warnings": list(pf.get("warnings") or []),
            "error": pf.get("error"),
            "mtp_diagnostics_line": pf.get("mtp_diagnostics_line"),
            "vram_plan": vp_est or None,
            "ram_pool_plan": {
                k: rp_est.get(k)
                for k in ("mode", "operator_ceiling_bytes", "requested_bytes", "budget_authority", "error")
                if k in rp_est
            } or None,
            "advisory_hints": pf.get("advisory_hints"),
            "snapshot_file": pf.get("snapshot_file"),
            "comparison": comparison,
        }

    def full_passport_for_console(self) -> dict[str, Any]:
        st = self.engine.status_snapshot()
        p = self.passport(snapshot=st)
        p["api_key"] = self.api_key
        p["limits"] = self.runtime_limits(snapshot=st)
        cal = getattr(self.engine, "calibration", None)
        if isinstance(cal, dict) and cal.get("ok"):
            p["calibration"] = cal
        return p

    def _build_handler(self):
        srv = self
        from .unified_runtime import ContextBudgetExceeded, GenerationCancelled

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                srv.log.info("%s %s", self.address_string(), fmt % args)

            def log_error(self, fmt: str, *args: Any) -> None:
                srv.log.warning("%s %s", self.address_string(), fmt % args)

            def _send_cors(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Quintessentia-Client")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

            def _send_json(self, obj: dict[str, Any], status: int = HTTPStatus.OK, close: bool = False) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self._send_cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                if close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:
                    pass

            def _send_error(self, status: int, message: str, err_type: str = "invalid_request_error", close: bool = False) -> None:
                self._send_json({"error": {"message": message, "type": err_type}}, status, close=close)

            def _is_authorized(self) -> bool:
                if not srv.require_auth:
                    return True
                auth = self.headers.get("Authorization", "")
                expected = f"Bearer {srv.api_key}".encode("utf-8")
                return hmac.compare_digest(auth.encode("utf-8", errors="replace"), expected)

            def _check_auth(self) -> bool:
                if self._is_authorized():
                    return True
                self._send_error(HTTPStatus.UNAUTHORIZED, "Invalid Bearer API key", "auth_error", close=True)
                return False

            def _read_json_body(self) -> dict[str, Any]:
                te = (self.headers.get("Transfer-Encoding") or "").strip().lower()
                if te and te != "identity":
                    raise RequestError(HTTPStatus.LENGTH_REQUIRED, "Chunked request bodies are not supported; send Content-Length")
                raw_len = self.headers.get("Content-Length")
                if raw_len is None or raw_len.strip() == "":
                    return {}
                try:
                    length = int(raw_len)
                except ValueError:
                    raise RequestError(HTTPStatus.BAD_REQUEST, "Invalid Content-Length") from None
                if length < 0:
                    raise RequestError(HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
                if length > srv.max_request_bytes:
                    raise RequestError(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        f"Request body {length} bytes exceeds the limit of {srv.max_request_bytes} bytes",
                    )
                if length == 0:
                    return {}
                self.connection.settimeout(srv.body_timeout_s)
                try:
                    raw = self.rfile.read(length)
                finally:
                    self.connection.settimeout(None)
                if len(raw) != length:
                    raise RequestError(HTTPStatus.BAD_REQUEST, "Request body shorter than Content-Length")
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                    raise RequestError(HTTPStatus.BAD_REQUEST, "Invalid JSON body") from None
                if not isinstance(body, dict):
                    raise RequestError(HTTPStatus.BAD_REQUEST, "JSON body must be an object")
                return body

            def do_OPTIONS(self) -> None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self._send_cors()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:
                try:
                    path = self.path.split("?", 1)[0]
                    if path in ("/", "/index.html"):
                        raw = WEB_UI_HTML.encode("utf-8")
                        self.send_response(HTTPStatus.OK)
                        self._send_cors()
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                        return

                    if path == "/api/info":
                        if not self._check_auth():
                            return
                        st = srv.engine.status_snapshot()
                        info = srv.passport(snapshot=st)
                        info["language"] = get_lang()
                        info["limits"] = srv.runtime_limits(snapshot=st)
                        info["engine"] = {**st, "limits": info["limits"]}
                        info["generation"] = srv.coordinator.snapshot()
                        info["telemetry"] = srv.telemetry_snapshot()
                        info["gpu"] = srv.gpu_sample()
                        info["calibration"] = getattr(srv.engine, "calibration", None)
                        info["doctor_preflight"] = srv.doctor_preflight_payload(snapshot=st)
                        info["capabilities"] = {"tool_calling": True, "reasoning": True, "streaming": True}
                        info["max_request_bytes"] = srv.max_request_bytes
                        if srv.beacon is not None:
                            info["beacon_stats"] = {
                                "packets_sent": srv.beacon.packets_sent,
                                "discoveries_answered": srv.beacon.discoveries_answered,
                            }
                        self._send_json(info)
                        return

                    if path == "/health":
                        if srv.require_auth and not self._is_authorized():
                            self._send_json({"status": "ok", "service": "quintessentia", "auth_required": True})
                            return
                        st = srv.engine.status_snapshot()
                        info = srv.passport(snapshot=st)
                        info["status"] = "ok"
                        info["language"] = get_lang()
                        info["limits"] = srv.runtime_limits(snapshot=st)
                        info["engine"] = {**st, "limits": info["limits"]}
                        info["generation"] = srv.coordinator.snapshot()
                        info["telemetry"] = srv.telemetry_snapshot()
                        info["gpu"] = srv.gpu_sample()
                        info["calibration"] = getattr(srv.engine, "calibration", None)
                        info["doctor_preflight"] = srv.doctor_preflight_payload(snapshot=st)
                        info["capabilities"] = {"tool_calling": True, "reasoning": True, "streaming": True}
                        info["max_request_bytes"] = srv.max_request_bytes
                        if srv.beacon is not None:
                            info["beacon_stats"] = {
                                "packets_sent": srv.beacon.packets_sent,
                                "discoveries_answered": srv.beacon.discoveries_answered,
                            }
                        self._send_json(info)
                        return

                    if path in ("/v1/models", "/api/v0/models"):
                        if not self._check_auth():
                            return
                        lim = srv.runtime_limits()
                        eff_ctx = lim["effective_context_length"]
                        native_ctx = lim["native_context_length"]
                        max_out = lim["max_output_tokens"]
                        max_in = lim["max_input_tokens"]
                        if path == "/api/v0/models":
                            self._send_json(
                                {
                                    "object": "list",
                                    "data": [
                                        {
                                            "id": srv.engine.model_id,
                                            "object": "model",
                                            "type": "llm",
                                            "state": "loaded",
                                            "max_context_length": eff_ctx,
                                            "loaded_context_length": eff_ctx,
                                            "context_length": eff_ctx,
                                            "native_context_length": native_ctx,
                                            "max_output_tokens": max_out,
                                            "max_input_tokens": max_in,
                                            "prefill_chunk_tokens": lim["prefill_chunk_tokens"],
                                            "context_limit_source": lim["context_limit_source"],
                                            "context_limit_enforced": False,
                                            "capabilities": ["tool_use", "reasoning"],
                                        }
                                    ],
                                }
                            )
                            return
                        self._send_json(
                            {
                                "object": "list",
                                "data": [
                                    {
                                        "id": srv.engine.model_id,
                                        "object": "model",
                                        "created": srv.started_at,
                                        "owned_by": "quintessentia-lan",
                                        "context_length": eff_ctx,
                                        "max_model_len": eff_ctx,
                                        "max_context_length": eff_ctx,
                                        "loaded_context_length": eff_ctx,
                                        "context_window": eff_ctx,
                                        "n_ctx": eff_ctx,
                                        "num_ctx": eff_ctx,
                                        "native_context_length": native_ctx,
                                        "max_output_tokens": max_out,
                                        "max_completion_tokens": max_out,
                                        "max_input_tokens": max_in,
                                        "max_prompt_tokens": max_in,
                                        "prefill_chunk_tokens": lim["prefill_chunk_tokens"],
                                        "kv_bytes_per_token": lim["kv_bytes_per_token"],
                                        "context_limit_source": lim["context_limit_source"],
                                        "context_limit_enforced": False,
                                        "capabilities": {
                                            "isolated_gateway_prefix": callable(getattr(srv.engine, "gateway_session", None)),
                                            "tool_calling": True,
                                            "reasoning": True,
                                            "streaming": True,
                                        },
                                    }
                                ],
                            }
                        )
                        return

                    if path in ("/props", "/api/extra/true_max_context_length"):
                        if not self._check_auth():
                            return
                        lim = srv.runtime_limits()
                        eff_ctx = lim["effective_context_length"]
                        native_ctx = lim["native_context_length"]
                        max_out = lim["max_output_tokens"]
                        max_in = lim["max_input_tokens"]
                        if path == "/api/extra/true_max_context_length":
                            self._send_json(
                                {
                                    "value": eff_ctx,
                                    "native_context_length": native_ctx,
                                    "max_output_tokens": max_out,
                                    "max_input_tokens": max_in,
                                    "context_limit_enforced": False,
                                }
                            )
                            return
                        self._send_json(
                            {
                                "n_ctx": eff_ctx,
                                "max_output_tokens": max_out,
                                "max_input_tokens": max_in,
                                "prefill_chunk_tokens": lim["prefill_chunk_tokens"],
                                "native_context_length": native_ctx,
                                "context_limit_enforced": False,
                                "default_generation_settings": {
                                    "n_ctx": eff_ctx,
                                    "n_predict": max_out,
                                    "model": srv.engine.model_id,
                                },
                                "total_slots": 1,
                            }
                        )
                        return

                    self._send_error(HTTPStatus.NOT_FOUND, f"Unknown endpoint {path}", "not_found")
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                except Exception as exc:
                    srv.log.error("GET %s failed: %r\n%s", self.path, exc, traceback.format_exc())
                    self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error", close=True)

            def do_POST(self) -> None:
                try:
                    path = self.path.split("?", 1)[0]
                    if path not in (
                        "/v1/chat/completions",
                        "/v1/chat/stop",
                        "/api/stop",
                        "/api/reset",
                        "/api/compact",
                        "/api/q1",
                        "/api/show",
                    ):
                        self._send_error(HTTPStatus.NOT_FOUND, f"Unknown endpoint {path}", "not_found", close=True)
                        return
                    if not self._check_auth():
                        return
                    try:
                        body = self._read_json_body()
                    except RequestError as exc:
                        srv.log.warning("%s %s rejected: %s %s", self.address_string(), path, int(exc.status), exc.message)
                        self._send_error(exc.status, exc.message, exc.err_type, close=True)
                        return
                    except (TimeoutError, OSError) as exc:
                        srv.log.warning("%s %s body read failed: %r", self.address_string(), path, exc)
                        self.close_connection = True
                        return

                    if path == "/api/show":
                        lim = srv.runtime_limits()
                        eff_ctx = lim["effective_context_length"]
                        max_out = lim["max_output_tokens"]
                        arch = lim.get("architecture") or "llm"
                        params_lines = []
                        if eff_ctx is not None:
                            params_lines.append(f"num_ctx {eff_ctx}")
                        if max_out is not None:
                            params_lines.append(f"num_predict {max_out}")
                        model_info: dict[str, Any] = {
                            "general.architecture": arch,
                            "general.context_length": eff_ctx,
                            f"{arch}.context_length": eff_ctx,
                            "quintessentia.native_context_length": lim["native_context_length"],
                            "quintessentia.max_output_tokens": max_out,
                            "quintessentia.max_input_tokens": lim["max_input_tokens"],
                            "quintessentia.prefill_chunk_tokens": lim["prefill_chunk_tokens"],
                        }
                        self._send_json(
                            {
                                "modelfile": f"FROM {srv.engine.model_id}",
                                "parameters": "\n".join(params_lines),
                                "model_info": model_info,
                                "capabilities": ["completion", "tools", "thinking"],
                            }
                        )
                        return

                    if path in ("/v1/chat/stop", "/api/stop"):
                        stopped = srv.coordinator.stop_current("stop request from client")
                        srv.log.info("stop request from %s: stopped=%s", self.address_string(), stopped)
                        self._send_json({"ok": True, "stopped": stopped})
                        return

                    if path == "/api/reset":
                        ticket = srv.coordinator.new_ticket("reset")
                        try:
                            with srv.coordinator.gpu(ticket):
                                srv.engine.reset_session()
                        except GenerationCancelled:
                            self._send_json({"ok": False, "cancelled": True}, status=499)
                            return
                        self._send_json({"ok": True})
                        return

                    if path == "/api/compact":
                        summary = body.get("summary")
                        if not isinstance(summary, str) or not summary.strip():
                            self._send_error(HTTPStatus.BAD_REQUEST, "`summary` must be a non-empty string")
                            return
                        summary = summary.strip()
                        raw_keep = body.get("keep_last_turns", 1)
                        if isinstance(raw_keep, bool) or isinstance(raw_keep, float):
                            self._send_error(HTTPStatus.BAD_REQUEST, "`keep_last_turns` must be a non-negative integer")
                            return
                        try:
                            keep_last = int(raw_keep)
                        except (TypeError, ValueError):
                            self._send_error(HTTPStatus.BAD_REQUEST, "`keep_last_turns` must be a non-negative integer")
                            return
                        if keep_last < 0:
                            self._send_error(HTTPStatus.BAD_REQUEST, "`keep_last_turns` must be non-negative")
                            return
                        sys_prompt = body.get("system_prompt")
                        raw_max_tok = body.get("max_active_tokens")
                        max_active_tokens = None
                        if raw_max_tok is not None:
                            if isinstance(raw_max_tok, bool) or isinstance(raw_max_tok, float):
                                self._send_error(HTTPStatus.BAD_REQUEST, "`max_active_tokens` must be a positive integer")
                                return
                            try:
                                max_active_tokens = int(raw_max_tok)
                            except (TypeError, ValueError):
                                self._send_error(HTTPStatus.BAD_REQUEST, "`max_active_tokens` must be a positive integer")
                                return
                            if max_active_tokens < 1:
                                self._send_error(HTTPStatus.BAD_REQUEST, "`max_active_tokens` must be positive")
                                return
                        ticket = srv.coordinator.new_ticket("compact")
                        try:
                            with srv.coordinator.gpu(ticket):
                                info = srv.engine.compact_session(
                                    summary,
                                    keep_last_turns=keep_last,
                                    system_prompt=(str(sys_prompt) if sys_prompt is not None else None),
                                    max_active_tokens=max_active_tokens,
                                )
                        except GenerationCancelled:
                            self._send_json({"ok": False, "cancelled": True}, status=499)
                            return
                        except ValueError as exc:
                            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
                            return
                        srv.log.info(
                            "compact from %s: epoch %s -> %s | tokens=%s -> %s",
                            self.address_string(),
                            info.get("closed_epoch"),
                            info.get("new_epoch"),
                            info.get("old_tokens"),
                            info.get("new_tokens"),
                        )
                        self._send_json({"ok": True, **info})
                        return

                    if path == "/api/q1":
                        ticket = srv.coordinator.new_ticket("q1_switch")
                        try:
                            if body.get("calibrate_kl_target") is not None:
                                raw_kl = body["calibrate_kl_target"]
                                if isinstance(raw_kl, bool):
                                    raise ValueError("`calibrate_kl_target` must be a positive number")
                                kl_t = float(raw_kl)
                                if not math.isfinite(kl_t) or kl_t <= 0.0:
                                    raise ValueError("`calibrate_kl_target` must be finite and positive")
                                raw_mk = body.get("min_q1_planes")
                                min_k = None
                                if raw_mk is not None:
                                    if isinstance(raw_mk, bool) or isinstance(raw_mk, float):
                                        raise ValueError("`min_q1_planes` must be a positive integer")
                                    min_k = int(raw_mk)
                                    if min_k < 1:
                                        raise ValueError("`min_q1_planes` must be >= 1")
                                with srv.coordinator.gpu(ticket):
                                    info = srv.engine.calibrate_q1_planes_by_kl(kl_target=kl_t, min_k=min_k)
                                srv.log.info(
                                    "q1 auto-KL from %s: target<=%.3f -> chosen_k=%s (kl=%s)",
                                    self.address_string(), kl_t, info.get("chosen_k"), info.get("chosen_kl"),
                                )
                            elif body.get("q1_planes") is not None:
                                raw_k = body["q1_planes"]
                                if isinstance(raw_k, bool) or isinstance(raw_k, float):
                                    raise ValueError("`q1_planes` must be a positive integer")
                                k_val = int(raw_k)
                                raw_lm = body.get("lm_head_planes")
                                lm_k = None
                                if raw_lm is not None:
                                    if isinstance(raw_lm, bool) or isinstance(raw_lm, float):
                                        raise ValueError("`lm_head_planes` must be a positive integer")
                                    lm_k = int(raw_lm)
                                with srv.coordinator.gpu(ticket):
                                    info = srv.engine.set_active_q1_planes(k_val, lm_head_k=lm_k)
                                srv.log.info(
                                    "q1 live switch from %s: K=%s/%s (modules=%s)",
                                    self.address_string(), info.get("q1_planes"), info.get("q1_planes_loaded"), info.get("updated_modules"),
                                )
                            else:
                                self._send_error(HTTPStatus.BAD_REQUEST, "Provide `q1_planes` or `calibrate_kl_target`")
                                return
                        except (TypeError, ValueError) as exc:
                            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
                            return
                        except GenerationCancelled:
                            self._send_json({"ok": False, "cancelled": True}, status=499)
                            return
                        self._send_json({"ok": True, **info})
                        return

                    self._chat_completions(body)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                except Exception as exc:
                    srv.log.error("POST %s failed: %r\n%s", self.path, exc, traceback.format_exc())
                    self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error", close=True)

            def _chat_completions(self, body: dict[str, Any]) -> None:
                messages = body.get("messages")
                if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and "role" in m for m in messages):
                    self._send_error(HTTPStatus.BAD_REQUEST, "`messages` must be a non-empty array of {role, content}")
                    return
                clean_messages: list[dict[str, Any]] = []
                preview_count = 0
                for m in messages:
                    mc = dict(m)
                    if isinstance(mc.get("content"), list):
                        images = _tool_preview_count(clean_messages, mc)
                        if images:
                            preview_count += images
                            mc["content"] = (_TOOL_PREVIEW + f" Изображений во вложениях: {images}. "
                                             "Модель видит только текст результата инструмента.")
                            clean_messages.append(mc)
                            continue
                        if any(isinstance(part, dict) and part.get("type") not in (None, "text") for part in mc["content"]):
                            image_input = any(isinstance(p, dict) and p.get("type") in ("image_url", "input_image")
                                              for p in mc["content"])
                            srv.log.info("reject unsupported_content image_input=%s", image_input)
                            detail = ("This runtime does not support image input (image_url). Select a vision provider or send text."
                                      if image_input else "This runtime accepts text only. Unsupported content type.")
                            self._send_error(HTTPStatus.BAD_REQUEST, detail, "unsupported_content")
                            return
                        mc["content"] = "".join(
                            str(part.get("text", "")) for part in mc["content"] if isinstance(part, dict)
                        )
                    clean_messages.append(mc)

                raw_tools = body.get("tools")
                if raw_tools is not None:
                    if not isinstance(raw_tools, list) or not all(isinstance(t, dict) for t in raw_tools):
                        self._send_error(HTTPStatus.BAD_REQUEST, "`tools` must be an array of tool objects")
                        return
                tool_choice = body.get("tool_choice")
                if tool_choice is not None and not isinstance(tool_choice, (str, dict)):
                    self._send_error(HTTPStatus.BAD_REQUEST, "`tool_choice` must be a string or an object")
                    return
                tools_active = bool(raw_tools) and not is_tool_choice_none(tool_choice)
                purpose = body.get("quintessentia_purpose")
                compaction = purpose == "compaction" or (
                    purpose is None and not raw_tools and is_forgemind_compaction(clean_messages)
                )
                if compaction and raw_tools:
                    self._send_error(HTTPStatus.BAD_REQUEST, "Compaction accepts text without tools")
                    return

                raw_max_tokens = body.get("max_tokens")
                if raw_max_tokens is None:
                    raw_max_tokens = body.get("max_completion_tokens")
                if raw_max_tokens is None:
                    lim_out = srv.runtime_limits().get("max_output_tokens")
                    max_tokens = min(4096, int(lim_out)) if lim_out else 1024
                else:
                    try:
                        if isinstance(raw_max_tokens, bool):
                            raise TypeError("bool")
                        max_tokens = int(raw_max_tokens)
                    except (TypeError, ValueError):
                        self._send_error(HTTPStatus.BAD_REQUEST, "`max_tokens` must be an integer")
                        return
                if max_tokens < 1:
                    self._send_error(HTTPStatus.BAD_REQUEST, "`max_tokens` must be positive")
                    return

                extra_engine_kw: dict[str, Any] = {}
                if "quintessentia_relation_mode" in body:
                    from src.relational_state import MODES
                    mode = body["quintessentia_relation_mode"]
                    if mode not in MODES:
                        self._send_error(HTTPStatus.BAD_REQUEST, "Invalid quintessentia_relation_mode")
                        return
                    try:
                        params = inspect.signature(srv.engine.stream_chat).parameters
                    except (TypeError, ValueError):
                        params = {}
                    if "relation_mode" not in params and not any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                    ):
                        self._send_error(HTTPStatus.BAD_REQUEST, "Engine does not support relation_mode")
                        return
                    extra_engine_kw["relation_mode"] = mode
                if raw_tools is not None:
                    extra_engine_kw["tools"] = raw_tools
                if tool_choice is not None:
                    extra_engine_kw["tool_choice"] = tool_choice
                for float_key in ("temperature", "top_p", "repetition_penalty", "presence_penalty"):
                    if body.get(float_key) is not None:
                        raw_v = body[float_key]
                        if isinstance(raw_v, bool):
                            self._send_error(HTTPStatus.BAD_REQUEST, f"`{float_key}` must be a finite number")
                            return
                        try:
                            fv = float(raw_v)
                        except (TypeError, ValueError):
                            self._send_error(HTTPStatus.BAD_REQUEST, f"`{float_key}` must be a number")
                            return
                        if not math.isfinite(fv):
                            self._send_error(HTTPStatus.BAD_REQUEST, f"`{float_key}` must be finite")
                            return
                        if float_key == "temperature" and fv < 0.0:
                            self._send_error(HTTPStatus.BAD_REQUEST, "`temperature` must be >= 0")
                            return
                        if float_key == "top_p" and not (0.0 < fv <= 1.0):
                            self._send_error(HTTPStatus.BAD_REQUEST, "`top_p` must be in (0, 1]")
                            return
                        if float_key == "repetition_penalty" and fv < 1.0:
                            self._send_error(HTTPStatus.BAD_REQUEST, "`repetition_penalty` must be >= 1.0")
                            return
                        if float_key == "presence_penalty" and fv < 0.0:
                            self._send_error(HTTPStatus.BAD_REQUEST, "`presence_penalty` must be >= 0.0")
                            return
                        extra_engine_kw[float_key] = fv
                for int_key in ("top_k", "seed"):
                    if body.get(int_key) is not None:
                        raw_v = body[int_key]
                        if isinstance(raw_v, bool) or isinstance(raw_v, float):
                            self._send_error(HTTPStatus.BAD_REQUEST, f"`{int_key}` must be an integer")
                            return
                        try:
                            iv = int(raw_v)
                        except (TypeError, ValueError):
                            self._send_error(HTTPStatus.BAD_REQUEST, f"`{int_key}` must be an integer")
                            return
                        if int_key == "top_k" and iv < 0:
                            self._send_error(HTTPStatus.BAD_REQUEST, "`top_k` must be >= 0")
                            return
                        extra_engine_kw[int_key] = iv

                stream = bool(body.get("stream", False))
                enable_thinking = bool(body.get("enable_thinking", not compaction))
                use_session = not compaction and bool(body.get("use_session_cache", True))
                scope = self.headers.get("X-Quintessentia-Gateway")
                raw_cache = body.get("use_session_cache")
                received = ("true" if raw_cache is True else "false" if raw_cache is False
                            else "null" if raw_cache is None else "other")
                raw_flag = self.headers.get("X-Quintessentia-Cache-Request") if scope is not None else received
                if raw_flag not in ("true", "false", "null", "other"):
                    raw_flag = "unknown"
                isolate = getattr(srv.engine, "gateway_session", None)
                if scope is not None and (not callable(isolate) or len(scope) != 32
                                          or any(c not in "0123456789abcdef" for c in scope)):
                    self._send_error(HTTPStatus.BAD_REQUEST, "Invalid gateway scope")
                    return
                resume_id = body.get("quintessentia_resume_id")
                can_resume = getattr(srv.engine, "can_resume_turn", None)
                if resume_id is not None and (
                    not callable(can_resume) or not use_session or not isinstance(resume_id, str)
                    or not 1 <= len(resume_id) <= 128
                ):
                    self._send_error(HTTPStatus.BAD_REQUEST, "Invalid pause or session cache disabled")
                    return
                pause_id = uuid.uuid4().hex if use_session and callable(can_resume) else None
                if compaction:
                    extra_engine_kw["compaction"] = True
                req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created_ts = int(time.time())
                model_id = srv.engine.model_id
                probe = make_disconnect_probe(self.connection)
                ticket = srv.coordinator.new_ticket(req_id, allow_preempt=scope is None and resume_id is None and not compaction and body.get("preempt") is not False)
                ticket.client = self.client_address[0]
                ticket.client_id = self.headers.get("X-Quintessentia-Client", "")[:128]
                t0 = time.perf_counter()
                srv.log.info(
                    "%s start %s stream=%s messages=%d max_tokens=%d tools=%d tool_choice=%s compaction=%s gateway=%s cache=%s tool_previews=%d",
                    req_id, self.address_string(), stream, len(clean_messages), max_tokens,
                    len(raw_tools) if raw_tools else 0, tool_choice, compaction, scope is not None, use_session, preview_count,
                )

                def cancel_check() -> bool:
                    if ticket.cancel_event.is_set() or srv._shutdown.is_set():
                        return True
                    if probe():
                        ticket.cancel("client disconnected")
                        return True
                    return False

                live_tokens = 0
                live_phase = "thinking" if enable_thinking else "answer"
                from src.execution_feedback import DeliveryClock
                sse_clock = DeliveryClock(forecast=False)

                def chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> dict[str, Any]:
                    obj = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                        "quintessentia_live": {"tokens": live_tokens, "phase": live_phase},
                    }
                    obj.update(extra)
                    return obj

                headers_sent = False
                sse_write_lock = threading.Lock()

                def _write_sse(payload_obj: dict[str, Any]) -> bool:
                    line = f"data: {json.dumps(payload_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                    try:
                        with sse_write_lock:
                            self.wfile.write(line)
                            self.wfile.flush()
                            # Time successful data flushes only. Role, keepalive,
                            # progress, and the terminal usage packet are not text.
                            choices = payload_obj.get("choices")
                            delta = (choices[0].get("delta") or {}) if choices else {}
                            if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                                sse_clock.arrive(0)
                        return True
                    except OSError:
                        ticket.cancel("client disconnected (write failed)")
                        return False

                def _write_sse_comment(text: str) -> bool:
                    try:
                        with sse_write_lock:
                            self.wfile.write(f": {text}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        return True
                    except OSError:
                        ticket.cancel("client disconnected (keepalive failed)")
                        return False

                def _supported_engine_kwargs(extra: dict[str, Any]) -> dict[str, Any]:
                    if not extra:
                        return {}
                    try:
                        sig = inspect.signature(srv.engine.stream_chat)
                        params = sig.parameters
                        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                            return dict(extra)
                        return {k: v for k, v in extra.items() if k in params}
                    except (TypeError, ValueError):
                        return {}

                outcome = "ok"
                req_metrics: dict[str, Any] = {}
                gen = None
                try:
                    session = isolate(scope, cache=use_session) if scope is not None else nullcontext()
                    with srv.coordinator.gpu(ticket), session:
                        if resume_id is not None and not can_resume(
                            resume_id, clean_messages, enable_thinking, extra_engine_kw.get("tools"),
                            extra_engine_kw.get("tool_choice"), ticket.client_id,
                        ):
                            outcome = "resume_mismatch"
                            self._send_error(HTTPStatus.CONFLICT, "Pause unavailable or request changed",
                                             "resume_mismatch", close=True)
                            return
                        if pause_id:
                            extra_engine_kw.update(pause_id=pause_id, resume_id=resume_id, pause_owner=ticket.client_id)
                        hb = getattr(srv.engine, "_hud_beacon", None)
                        if hb is not None and callable(getattr(hb, "set_request_context", None)):
                            hb.set_request_context(req_id, ticket.client_id, warmup=False)
                        gen = srv.engine.stream_chat(
                            clean_messages,
                            max_new_tokens=max_tokens,
                            enable_thinking=enable_thinking,
                            use_session_cache=use_session,
                            stop_on_eos=True,
                            cancel_check=cancel_check,
                            **_supported_engine_kwargs(extra_engine_kw),
                        )
                        if not stream:
                            done_ev = None
                            try:
                                for ev in gen:
                                    srv.coordinator.update_live(ticket, ev)
                                    if ev["type"] == "done":
                                        done_ev = ev
                            finally:
                                gen.close()
                            if compaction:
                                if ticket.cancel_event.is_set():
                                    raise GenerationCancelled("decode", ticket.cancel_reason)
                                _complete_summary(done_ev)
                            assert done_ev is not None
                            m = done_ev["metrics"]
                            req_metrics = m
                            raw_answer = done_ev["answer_text"]
                            finish_reason = m["finish_reason"]
                            parsed_calls: list[dict[str, Any]] = []
                            if tools_active:
                                clean_text, parsed_calls = parse_tool_calls(
                                    raw_answer, tools=raw_tools, allow_bare_json=True
                                )
                                if parsed_calls:
                                    msg_out: dict[str, Any] = {
                                        "role": "assistant",
                                        "content": clean_text if clean_text else None,
                                        "tool_calls": parsed_calls,
                                    }
                                    finish_reason = "tool_calls"
                                else:
                                    msg_out = {"role": "assistant", "content": raw_answer}
                            else:
                                msg_out = {
                                    "role": "assistant",
                                    "content": raw_answer if compaction else normalize_inline_tool_calls(raw_answer),
                                }
                            if done_ev["thinking_text"]:
                                msg_out["reasoning_content"] = done_ev["thinking_text"]
                            self._send_json(
                                {
                                    "id": req_id,
                                    "object": "chat.completion",
                                    "created": created_ts,
                                    "model": model_id,
                                    "choices": [{"index": 0, "message": msg_out, "finish_reason": finish_reason}],
                                    "usage": {
                                        "prompt_tokens": m["prompt_tokens"],
                                        "completion_tokens": m["generated_tokens"],
                                        "total_tokens": m["prompt_tokens"] + m["generated_tokens"],
                                    },
                                    "quintessentia_metrics": m,
                                }
                            )
                            return

                        self.send_response(HTTPStatus.OK)
                        self._send_cors()
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True
                        headers_sent = True
                        start_fields = {"quintessentia_resume_id": pause_id} if pause_id else {}
                        if resume_id is not None:
                            start_fields["quintessentia_replace_partial"] = True
                        if not _write_sse(chunk({"role": "assistant"}, **start_fields)):
                            return
                        stop_keepalive = threading.Event()
                        tc_guard = StreamingToolCallGuard(
                            tools=raw_tools if tools_active else None,
                            structured_mode=tools_active,
                        )

                        def _prefill_keepalive() -> None:
                            while not stop_keepalive.wait(8.0):
                                if ticket.cancel_event.is_set() or srv._shutdown.is_set():
                                    break
                                if not _write_sse_comment("prefill"):
                                    break

                        ka_thread = threading.Thread(
                            target=_prefill_keepalive, name="quintessentia-sse-ka", daemon=True
                        )
                        ka_thread.start()
                        summary_parts: list[str] = []
                        summary_terminal = None
                        try:
                            for ev in gen:
                                srv.coordinator.update_live(ticket, ev)
                                if not stop_keepalive.is_set():
                                    stop_keepalive.set()
                                if ev["type"] in ("delta", "progress"):
                                    live_tokens = max(live_tokens, int(ev.get("tokens", live_tokens)))
                                    live_phase = "thinking" if ev.get("phase") == "thinking" else "answer"
                                if ev["type"] == "progress":
                                    if not _write_sse(chunk({})):
                                        break
                                elif ev["type"] == "delta":
                                    if ev["phase"] == "thinking":
                                        if not _write_sse(chunk({"reasoning_content": ev["text"]})):
                                            break
                                    elif compaction:
                                        # A summary can quote literal tool calls. Forward every piece verbatim.
                                        if not _write_sse(chunk({"content": ev["text"]})):
                                            break
                                        summary_parts.append(ev["text"])
                                    else:
                                        broken = False
                                        for piece in tc_guard.push(ev["text"]):
                                            if piece and not _write_sse(chunk({"content": piece})):
                                                broken = True
                                                break
                                        if broken:
                                            break
                                elif ev["type"] == "done":
                                    m = ev["metrics"]
                                    req_metrics = m
                                    live_tokens = max(live_tokens, int(m.get("generated_tokens", live_tokens)))
                                    if compaction:
                                        full = _complete_summary(ev)
                                        sent = 0
                                        for piece in summary_parts:
                                            if not full.startswith(piece, sent):
                                                raise _IncompleteCompaction("Streamed summary differs from the final text.")
                                            sent += len(piece)
                                        summary_parts.clear()
                                        rem_text, parsed_calls = full[sent:], []
                                    else:
                                        rem_text, parsed_calls = tc_guard.finish()
                                    if rem_text and not _write_sse(chunk({"content": rem_text})):
                                        break
                                    finish_reason = m["finish_reason"]
                                    if parsed_calls:
                                        delta_calls = [
                                            {
                                                "index": idx,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": {
                                                    "name": tc["function"]["name"],
                                                    "arguments": tc["function"]["arguments"],
                                                },
                                            }
                                            for idx, tc in enumerate(parsed_calls)
                                        ]
                                        _write_sse(chunk({"tool_calls": delta_calls}))
                                        finish_reason = "tool_calls"
                                    usage_obj = {
                                        "prompt_tokens": m["prompt_tokens"],
                                        "completion_tokens": m["generated_tokens"],
                                        "total_tokens": m["prompt_tokens"] + m["generated_tokens"],
                                    }
                                    m["sse_delivery"] = dict(
                                        data_chunks=sse_clock.groups, first_data_ms=sse_clock.first_ms,
                                        flush_intervals=sse_clock.intervals.stats())
                                    terminal = chunk({}, finish_reason, usage=usage_obj, quintessentia_metrics=m)
                                    if compaction:
                                        # Some clients commit on finish_reason alone. Wait for generator cleanup.
                                        summary_terminal = terminal
                                    else:
                                        _write_sse(terminal)
                        finally:
                            stop_keepalive.set()
                            ka_thread.join(timeout=0.2)
                            gen.close()
                        if compaction:
                            if ticket.cancel_event.is_set():
                                raise GenerationCancelled("decode", ticket.cancel_reason)
                            if summary_terminal is None:
                                raise _IncompleteCompaction("Summary stream ended prematurely.")
                            if not _write_sse(summary_terminal):
                                return
                        try:
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        except OSError:
                            pass
                except _IncompleteCompaction as exc:
                    outcome = "incomplete compaction"
                    if headers_sent:
                        _write_sse({"error": {"message": str(exc), "type": "incomplete_compaction"}})
                    else:
                        self._send_error(HTTPStatus.UNPROCESSABLE_ENTITY, str(exc), "incomplete_compaction", close=True)
                except GenerationCancelled as exc:
                    outcome = f"cancelled ({exc.phase}: {ticket.cancel_reason or exc.reason})"
                    if headers_sent:
                        if compaction:
                            _write_sse({"error": {"message": "Compaction cancelled", "type": "cancelled"}})
                            return
                        if _write_sse(chunk({}, "stop", quintessentia_cancelled=True)):
                            try:
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                            except OSError:
                                pass
                    elif not probe():
                        self._send_error(499, "Generation cancelled: " + (ticket.cancel_reason or exc.reason), "cancelled", close=True)
                except ContextBudgetExceeded as exc:
                    outcome = f"error: {exc!r}"
                    error_type = "context_length_exceeded"
                    if headers_sent:
                        _write_sse({"error": {"message": str(exc), "type": error_type}})
                    else:
                        self._send_error(HTTPStatus.BAD_REQUEST, str(exc), error_type, close=True)
                except Exception as exc:  # engine failures (CUDA OOM, ...) must never leave the server wedged
                    outcome = f"error: {exc!r}"
                    srv.log.error("%s failed: %r\n%s", req_id, exc, traceback.format_exc())
                    if headers_sent:
                        _write_sse({"error": {"message": str(exc), "type": "server_error"}})
                    else:
                        self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Generation failed: {exc}", "server_error", close=True)
                finally:
                    if gen is not None:
                        gen.close()
                    if outcome == "ok" and ticket.cancel_event.is_set():
                        outcome = f"cancelled (decode: {ticket.cancel_reason or 'client disconnected'})"
                    m = req_metrics or ((getattr(srv.engine, "last_metrics", {}) or {}) if outcome == "ok" else {})
                    if req_metrics and m.get("prefix_trace"):
                        srv.log.info("%s prefix req_use_session_cache_raw=%s received=%s %s", req_id,
                                     raw_flag, received, json.dumps(m["prefix_trace"], separators=(",", ":")))
                    if compaction and req_metrics:
                        spill = m.get("compaction_kv") or {}
                        gate = m.get("spec_gate") or {}
                        srv.log.info(
                            "%s compaction prefix_reused=%s kv_gpu=%s kv_offloaded=%s kv_disk_bytes=%s "
                            "temp_created=%s temp_cleaned=%s graph_verifies=%s segmented_over_limit=%s",
                            req_id, m.get("cached_prefix_tokens"), m.get("kv_gpu_layers"), m.get("kv_offloaded_layers"),
                            spill.get("disk_bytes_at_finish"), spill.get("temp_created"), spill.get("temp_cleaned"),
                            gate.get("cudagraph_verify_passes", 0), gate.get("cudagraph_segmented_over_limit", 0),
                        )
                    srv.log.info(
                        "%s end %s in %.2fs | prompt=%s gen=%s prefill_ms=%s tok/s=%s peak_vram_mib=%s alloc_mib=%.1f cached=%s prefilled=%s resumed=%s",
                        req_id, outcome, time.perf_counter() - t0, m.get("prompt_tokens", "-"), m.get("generated_tokens", "-"),
                        m.get("prefill_ms", "-"), m.get("decode_tok_per_s", "-"), m.get("peak_vram_mib", "-"),
                        _allocated_mib(), m.get("cached_prefix_tokens", "-"), m.get("prefill_input_tokens", "-"),
                        m.get("resumed_tokens", 0),
                    )

        return Handler

    def start_background(self) -> None:
        # Calibration normally already did the virtual fill. Also probe the
        # skipped/failed-calibration path before binding or announcing the port.
        self._startup_limits = (getattr(self.engine, "_calibrated_limits", None)
                                or compute_runtime_limits(self.engine, simulate=True))
        if self._startup_limits.get("context_simulation") and hasattr(self.engine, "calibrate_hardware_limits"):
            self.engine._calibrated_limits = self._startup_limits
        handler_cls = self._build_handler()
        self._httpd = _ExclusiveThreadingHTTPServer((self.host, self.http_port), handler_cls)
        self._httpd.daemon_threads = True
        self.http_port = int(self._httpd.server_address[1])
        telemetry = getattr(self.engine, "_hud_beacon", None)
        if telemetry is not None and callable(getattr(telemetry, "bind_server", None)):
            telemetry.bind_server(self.http_port, ready=True)
        if self.enable_beacon:
            self.beacon = UDPLANBeacon(
                payload_fn=self.passport,
                lan_ips=self.all_lan_ips,
                beacon_port=self.beacon_port,
            )
            self.beacon.start()
        self._http_thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.25}, name="quintessentia-lan-http", daemon=True
        )
        self._http_thread.start()
        self.log.info(
            "server started on %s:%s (log=%s, max_request_bytes=%s, auth=%s, preempt=%s)",
            self.host, self.http_port, self.log_file, self.max_request_bytes, self.require_auth, self.coordinator.preempt,
        )

    def _handle_console_key(self, ch: str) -> bool:
        """Process a single interactive console hotkey while serving. Returns True to stop server."""
        if not ch:
            return False
        low = ch.lower()
        if ch in ("\x03", "\x1b") or low in ("q", "m"):
            self.log.info("shutdown requested via keyboard (%r)", ch if ch.isprintable() else "CTRL_C/ESC")
            return True
        if low == "o":
            url = f"http://127.0.0.1:{self.http_port}"
            try:
                from .cli import open_url_in_browser
                ok = open_url_in_browser(url)
                self.log.info("open browser %s -> %s", url, "ok" if ok else "failed")
            except Exception as exc:
                self.log.warning("open browser failed: %s", exc)
            return False
        if low == "h":
            try:
                from .cli import launch_desktop_hud
                ok = launch_desktop_hud(quiet=False, bind_to_console=True)
                self.log.info("desktop HUD launch -> %s", "ok" if ok else "failed")
            except Exception as exc:
                self.log.warning("desktop HUD launch failed: %s", exc)
            return False
        if ch.isdigit() and ch != "0":
            k_val = int(ch)
            loaded = int(getattr(self.engine, "q1_planes_loaded", 0) or 0)
            if loaded >= 1 and hasattr(self.engine, "set_active_q1_planes"):
                if k_val <= loaded:
                    ticket = self.coordinator.new_ticket("console_q1_switch")
                    try:
                        with self.coordinator.gpu(ticket):
                            res = self.engine.set_active_q1_planes(k_val)
                        self.log.info(
                            "console Q1 switch: K=%s/%s (modules=%s)",
                            res.get("q1_planes"), res.get("q1_planes_loaded"), res.get("updated_modules"),
                        )
                    except Exception as exc:
                        self.log.warning("console Q1 switch K=%s failed: %s", k_val, exc)
                else:
                    self.log.info("K=%s exceeds loaded Q1 planes (%s)", k_val, loaded)
        return False

    def serve_forever(self) -> None:
        self.start_background()
        print(format_connection_passport(self.full_passport_for_console()), flush=True)
        if self.log_file:
            print(f"  Server log: {Path(self.log_file).resolve()}", flush=True)
        interactive_tty = False
        try:
            interactive_tty = bool(sys.stdin.isatty() and sys.stdout.isatty())
        except Exception:
            interactive_tty = False

        if interactive_tty:
            q1_loaded = int(getattr(self.engine, "q1_planes_loaded", 0) or 0)
            k_hint = (
                tr(
                    f"  [1..{min(9, q1_loaded)}] switch Q1 K  |",
                    f"  [1..{min(9, q1_loaded)}] переключить Q1 K  |",
                )
                if q1_loaded >= 2
                else ""
            )
            print(
                tr(
                    "  Hotkeys: [M / Q / Esc / Ctrl+C] stop server & return to menu  |"
                    "  [O] open Web UI  |  [H] Desktop HUD  |{k_hint}",
                    "  Горячие клавиши: [M / Q / Esc / Ctrl+C] выключить сервер и вернуться в меню  |"
                    "  [O] открыть Web UI  |  [H] Desktop HUD  |{k_hint}",
                    k_hint=k_hint,
                ),
                flush=True,
            )
            print(tr("  Live server log:", "  Живой лог сервера:"), flush=True)

        old_term = None
        posix_fd: int | None = None
        try:
            if interactive_tty and os.name != "nt":
                import select
                import termios
                import tty

                posix_fd = sys.stdin.fileno()
                old_term = termios.tcgetattr(posix_fd)
                tty.setcbreak(posix_fd)
                while not self._shutdown.is_set():
                    r, _, _ = select.select([posix_fd], [], [], 0.25)
                    if not r:
                        continue
                    b0 = os.read(posix_fd, 1)
                    if not b0:
                        break
                    if b0 == b"\x1b":
                        # Distinguish bare Esc from arrow/focus escape sequences
                        r2, _, _ = select.select([posix_fd], [], [], 0.08)
                        if r2:
                            # Drain the escape sequence without exiting
                            while True:
                                rn, _, _ = select.select([posix_fd], [], [], 0.02)
                                if not rn:
                                    break
                                os.read(posix_fd, 32)
                            continue
                        if self._handle_console_key("\x1b"):
                            break
                        continue
                    ch = b0.decode("utf-8", errors="ignore")
                    if self._handle_console_key(ch):
                        break
            elif interactive_tty and os.name == "nt":
                import msvcrt

                while not self._shutdown.is_set():
                    if msvcrt.kbhit():
                        ch = msvcrt.getwch()
                        if ch in ("\x00", "\xe0"):
                            if msvcrt.kbhit():
                                msvcrt.getwch()
                            continue
                        if self._handle_console_key(ch):
                            break
                    else:
                        time.sleep(0.15)
            else:
                while not self._shutdown.is_set():
                    time.sleep(0.5)
        except KeyboardInterrupt:
            print(tr("\n[Quintessentia] Stopping LAN server...", "\n[Quintessentia] Останавливаю LAN-сервер..."), flush=True)
        finally:
            if old_term is not None and posix_fd is not None:
                try:
                    import termios
                    termios.tcsetattr(posix_fd, termios.TCSADRAIN, old_term)
                except Exception:
                    pass
            print(
                tr(
                    "\n[Quintessentia] Shutting down LAN server and releasing VRAM...",
                    "\n[Quintessentia] Выключаю LAN-сервер и освобождаю видеопамять...",
                ),
                flush=True,
            )
            self.stop()

    def stop(self) -> None:
        self._shutdown.set()
        self.coordinator.stop_current("server shutdown")
        if self.beacon is not None:
            self.beacon.stop()
            self.beacon = None
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=2.0)
            self._http_thread = None
        self.coordinator.wait_idle(timeout_s=3.0)
        with self._gpu_lock:
            if self._gpu is not None:
                self._gpu.close()
                self._gpu = None
        self.log.info("server stopped")
        for h in list(self.log.handlers):
            try:
                h.flush()
                h.close()
            except Exception:
                pass
            self.log.removeHandler(h)


_SERVER_WARN_LOCK = threading.Lock()
_SERVER_WARNED: set[str] = set()


def _warn_server_once(key: str, message: str) -> None:
    with _SERVER_WARN_LOCK:
        if key in _SERVER_WARNED or len(_SERVER_WARNED) >= 32:
            return
        _SERVER_WARNED.add(key)
    try:
        print(f"[quintessentia_lan] WARNING: {message}", file=sys.stderr, flush=True)
    except OSError:
        pass


def _allocated_mib() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024 ** 2)
    except Exception as exc:
        _warn_server_once("allocated_mib", f"Failed to query CUDA allocated VRAM telemetry: {exc}")
    return 0.0
