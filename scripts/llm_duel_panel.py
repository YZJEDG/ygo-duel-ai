#!/usr/bin/env python3
"""ygo-duel-ai M20 One-Stop AI Duel Control Panel Backend.

100% Python standard library (zero third-party dependencies).
Provides a local HTTP API and serves the offline Liquid Glass SPA under
`scripts/panel_ui/index.html`.

Security guarantees:
- NEVER returns, logs, or prints plaintext API keys from `.env.llm` or `.env.deepseek`.
- GET endpoints only expose `has_key` and masked hint (e.g. `sk-****1234`).
- External processes (e.g. pre-existing :7911 lobby or SakuraFRP) are strictly read-only;
  this panel only stops child processes spawned by itself.
- `--self-test` runs completely isolated on a random localhost port and temp directory.
"""

from __future__ import annotations

import argparse
import atexit
import collections
import datetime
import importlib.util
import json
import os
import re
import select
import shlex
import shutil
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORT = 18788
DEFAULT_HOST = "127.0.0.1"
DEFAULT_LOBBY_HOST = "127.0.0.1"
DEFAULT_LOBBY_PORT = 7911
DEFAULT_MDPRO3_DECK_DIR = Path(r"D:\game\MDPro3\Deck")
STOC_CHAT = 0x19

VALID_THINK_LEVELS = ("off", "low", "smart", "high", "max")
VALID_DEPTHS = ("normal", "deep")
VALID_ROUTES = ("llm", "hybrid")

LLM_PRESETS: List[Dict[str, str]] = [
    {
        "id": "deepseek",
        "name": "DeepSeek 官方",
        "badge": "推荐",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
        "model_placeholder": "deepseek-flash",
        "desc": "官方低延迟接口，默认匹配 M20 思维链优化",
    },
    {
        "id": "bailian",
        "name": "阿里云百炼",
        "badge": "通义",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen3.7-plus",
        "model_placeholder": "qwen3.7-plus",
        "desc": "DashScope OpenAI 兼容端点，适合国内高速直连",
    },
    {
        "id": "ark",
        "name": "火山方舟",
        "badge": "字节",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "",
        "model_placeholder": "自定义接入点/模型（如 ep-xxxxxxxx）",
        "desc": "请填入方舟控制台创建的推理接入点 ID 或模型名",
    },
    {
        "id": "infini",
        "name": "无问芯穹",
        "badge": "MaaS",
        "base_url": "https://cloud.infini-ai.com/maas/v1",
        "model": "deepseek-flash",
        "model_placeholder": "deepseek-flash",
        "desc": "Infini-AI 兼容接口，开箱即用",
    },
    {
        "id": "ollama",
        "name": "本地 Ollama",
        "badge": "离线",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "",
        "model_placeholder": "自定义本地模型（如 qwen2.5:14b）",
        "desc": "本机局域网私有部署，无需外网 Key",
    },
    {
        "id": "custom",
        "name": "自定义 OpenAI 兼容接口",
        "badge": "通用",
        "base_url": "",
        "model": "",
        "model_placeholder": "输入模型名称",
        "desc": "兼容 OpenRouter、vLLM、LM Studio、OneAPI 等",
    },
]

MCP_CLIENT_GUIDES: List[Dict[str, str]] = [
    {
        "name": "OpenCode",
        "path": "~/.config/opencode/opencode.json（或项目根目录 opencode.json）",
        "note": "将下方 mcpServers.ygo-duel-ai 内容按 OpenCode MCP 格式挂载",
    },
    {
        "name": "Antigravity",
        "path": "~/.gemini/settings.json 或 ~/.gemini/antigravity/mcp_config.json",
        "note": "直接粘贴到顶层 mcpServers 对象下，重启会话即可生效",
    },
    {
        "name": "Cline",
        "path": "VS Code → Cline 插件 → MCP Servers → Configure MCP Servers",
        "note": "打开 cline_mcp_settings.json 并合并 ygo-duel-ai 条目",
    },
    {
        "name": "Claude Desktop",
        "path": "%APPDATA%\\Claude\\claude_desktop_config.json",
        "note": "粘贴至 mcpServers 字段后完全重启 Claude Desktop",
    },
]


def _now_hms() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def _now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _resolve_python_executable(repo_root: Path) -> Path:
    for cand in (
        repo_root / ".venv" / "Scripts" / "python.exe",
        repo_root / ".venv" / "bin" / "python",
    ):
        if cand.is_file():
            return cand.resolve()
    return Path(sys.executable).resolve()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(text)
            fp.flush()
            try:
                os.fsync(fp.fileno())
            except OSError:
                pass
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _read_dotenv_pairs(path: Path) -> Dict[str, str]:
    pairs: Dict[str, str] = {}
    if not path.is_file():
        return pairs
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
                val = val[1:-1]
            if key:
                pairs[key] = val
    except OSError:
        return {}
    return pairs


def _is_placeholder_or_mask(value: str) -> bool:
    v = (value or "").strip()
    if not v:
        return True
    if "****" in v:
        return True
    if re.search(r"(?i)(your_.*api_key|replace_me|placeholder|^<.*>$)", v):
        return True
    return False


def mask_api_key(api_key: str) -> str:
    k = (api_key or "").strip()
    if not k:
        return ""
    if len(k) <= 4:
        return "****"
    if len(k) <= 8:
        return f"{k[:1]}****{k[-2:]}"
    if k.startswith("sk-") and len(k) >= 9:
        return f"sk-****{k[-4:]}"
    return f"{k[:3]}****{k[-4:]}"


def _redact_secret(text: str, secrets: Sequence[str]) -> str:
    out = str(text or "")
    for sec in secrets:
        s = (sec or "").strip()
        if len(s) >= 6 and s in out:
            out = out.replace(s, mask_api_key(s))
    return out


def _probe_tcp(host: str, port: int, timeout_sec: float = 0.5) -> Tuple[bool, float, str]:
    t0 = time.monotonic()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout_sec)
    try:
        sock.connect((host, int(port)))
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return True, latency_ms, ""
    except OSError as exc:
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return False, latency_ms, exc.__class__.__name__
    finally:
        sock.close()


def _parse_host_port(addr: str, default_port: int = DEFAULT_LOBBY_PORT) -> Tuple[str, int]:
    s = (addr or "").strip()
    if not s:
        return "", default_port
    if s.startswith("http://") or s.startswith("https://"):
        parsed = urllib.parse.urlparse(s)
        return parsed.hostname or "", int(parsed.port or default_port)
    if s.startswith("[") and "]" in s:
        end = s.index("]")
        host = s[1:end].strip()
        rest = s[end + 1 :].strip()
        if rest.startswith(":"):
            return host, int(rest[1:])
        return host, default_port
    if ":" in s:
        host, port_str = s.rsplit(":", 1)
        host = host.strip()
        try:
            port = int(port_str.strip())
        except ValueError:
            raise ValueError(f"端口无效: {port_str}")
        if not (1 <= port <= 65535):
            raise ValueError(f"端口超出范围 (1-65535): {port}")
        return host, port
    return s, default_port


def _detect_sakura_processes() -> List[Dict[str, Any]]:
    """Read-only detection of local SakuraFRP / frpc processes on Windows."""
    if os.name != "nt":
        return []
    targets = {"sakuralauncher.exe", "sakurafrpservice.exe", "frpc.exe"}
    found: List[Dict[str, Any]] = []
    try:
        proc = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            return []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line or not line.startswith('"'):
                continue
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) < 2:
                continue
            img = parts[0].strip()
            if img.lower() in targets:
                try:
                    pid = int(parts[1].strip())
                except ValueError:
                    pid = 0
                found.append({"name": img, "pid": pid})
    except (OSError, subprocess.SubprocessError):
        return []
    return found


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_ydk_counts(path: Path) -> Tuple[List[int], List[int], List[int]]:
    main: List[int] = []
    extra: List[int] = []
    side: List[int] = []
    section = "main"
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return main, extra, side
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("#main"):
            section = "main"
            continue
        if low.startswith("#extra"):
            section = "extra"
            continue
        if low.startswith("!side"):
            section = "side"
            continue
        if line.startswith("#") or line.startswith("!"):
            continue
        try:
            code = int(line)
        except ValueError:
            continue
        if code <= 0:
            continue
        if section == "main":
            main.append(code)
        elif section == "extra":
            extra.append(code)
        else:
            side.append(code)
    return main, extra, side


class RingLogBuffer:
    """Thread-safe bounded log buffer with monotonic sequence numbers."""

    def __init__(self, maxlen: int = 400) -> None:
        self._buf: Deque[Dict[str, Any]] = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._next_seq = 1

    def append(self, text: str, level: str = "info", stream: str = "stdout") -> Dict[str, Any]:
        clean = str(text).rstrip("\r\n")
        if not clean:
            return {}
        with self._lock:
            entry = {
                "seq": self._next_seq,
                "ts": _now_hms(),
                "stream": stream,
                "level": level,
                "text": clean,
            }
            self._next_seq += 1
            self._buf.append(entry)
            return entry

    def since(self, seq: int = 0) -> Tuple[List[Dict[str, Any]], int, int]:
        with self._lock:
            if seq <= 0:
                items = list(self._buf)
            else:
                items = [e for e in self._buf if e["seq"] > seq]
            last_seq = self._next_seq - 1
            total = len(self._buf)
            return items, last_seq, total

    def tail(self, n: int = 40) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._buf)[-max(1, n) :]

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


class LocalChatInjectProxy:
    """Lightweight loopback TCP proxy enabling zero-patch !think / !depth / !route hot-switching.

    Forwards bytes transparently between the panel-managed `ygo_tcp_bridge.py` client
    and the target lobby server. Injecting a `STOC_CHAT` frame ONLY toward the client
    triggers the bridge's native chat command handlers without modifying bridge source
    or sending unsolicited frames to the lobby server.
    """

    def __init__(self, target_host: str, target_port: int, on_log: Callable[[str], None]) -> None:
        self.target_host = target_host
        self.target_port = int(target_port)
        self._on_log = on_log
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(4)
        self.listen_port = int(self._srv.getsockname()[1])
        self._stop = threading.Event()
        self._client_lock = threading.Lock()
        self._active_client_sock: Optional[socket.socket] = None
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        self._srv.settimeout(0.3)
        while not self._stop.is_set():
            try:
                client_sock, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._relay, args=(client_sock,), daemon=True)
            t.start()

    def _relay(self, client_sock: socket.socket) -> None:
        upstream_sock: Optional[socket.socket] = None
        try:
            upstream_sock = socket.create_connection((self.target_host, self.target_port), timeout=5.0)
            client_sock.setblocking(False)
            upstream_sock.setblocking(False)
            with self._client_lock:
                self._active_client_sock = client_sock
            sockets = [client_sock, upstream_sock]
            while not self._stop.is_set():
                try:
                    readable, _, errored = select.select(sockets, [], sockets, 0.2)
                except (OSError, ValueError):
                    break
                if errored:
                    break
                if not readable:
                    continue
                if client_sock in readable:
                    try:
                        data = client_sock.recv(16384)
                    except BlockingIOError:
                        data = b""
                    except OSError:
                        break
                    if not data:
                        break
                    self._sendall_blocking(upstream_sock, data)
                if upstream_sock in readable:
                    try:
                        data = upstream_sock.recv(16384)
                    except BlockingIOError:
                        data = b""
                    except OSError:
                        break
                    if not data:
                        break
                    with self._client_lock:
                        self._sendall_blocking(client_sock, data)
        except OSError as exc:
            if not self._stop.is_set():
                self._on_log(f"[PANEL-PROXY] 连接目标 {self.target_host}:{self.target_port} 失败: {exc.__class__.__name__}")
        finally:
            with self._client_lock:
                if self._active_client_sock is client_sock:
                    self._active_client_sock = None
            for s in (client_sock, upstream_sock):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    @staticmethod
    def _sendall_blocking(sock: socket.socket, data: bytes) -> None:
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            try:
                n = sock.send(view[sent:])
                if n <= 0:
                    raise ConnectionError("socket send returned 0")
                sent += n
            except BlockingIOError:
                select.select([], [sock], [], 0.2)

    def inject_chat_to_client(self, message: str, sender: int = 1) -> bool:
        payload = struct.pack("<H", sender & 0xFFFF) + message.encode("utf-16-le") + b"\x00\x00"
        body = bytes([STOC_CHAT]) + payload
        frame = struct.pack("<H", len(body)) + body
        with self._client_lock:
            sock = self._active_client_sock
            if sock is None:
                return False
            try:
                self._sendall_blocking(sock, frame)
                return True
            except OSError:
                return False

    def close(self) -> None:
        self._stop.set()
        with self._client_lock:
            sock = self._active_client_sock
            self._active_client_sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        try:
            self._srv.close()
        except OSError:
            pass


class _ProcessJobGuard:
    """Windows Job Object guard (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE).

    Binds every panel-spawned child process to the panel service lifetime so
    children cannot outlive the panel as orphaned "external" processes on
    console close, crash, or hard termination. Never touches external processes.
    """

    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    JobObjectExtendedLimitInformation = 9

    def __init__(self) -> None:
        self._handle: Any = None
        self._k32: Any = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            k32.AssignProcessToJobObject.restype = wintypes.BOOL
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]

            job = k32.CreateJobObjectW(None, None)
            if not job:
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(
                job,
                self.JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                k32.CloseHandle(job)
                return
            self._k32 = k32
            self._handle = job
        except Exception:
            self._k32 = None
            self._handle = None

    @property
    def active(self) -> bool:
        return self._handle is not None

    def attach(self, proc: subprocess.Popen[Any]) -> bool:
        if self._handle is None or self._k32 is None or proc is None:
            return False
        try:
            proc_handle = getattr(proc, "_handle", None)
            if not proc_handle:
                return False
            return bool(self._k32.AssignProcessToJobObject(self._handle, int(proc_handle)))
        except Exception:
            return False

    def close(self) -> None:
        handle = self._handle
        k32 = self._k32
        self._handle = None
        if handle is not None and k32 is not None:
            try:
                k32.CloseHandle(handle)
            except Exception:
                pass


def _install_win_console_close_handler(on_close: Callable[[], None]) -> Any:
    """Register SetConsoleCtrlHandler so closing the console window cleans up cleanly."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def _ctrl_handler(ctrl_type: int) -> bool:
            # 0=CTRL_C, 1=CTRL_BREAK, 2=CTRL_CLOSE, 5=CTRL_LOGOFF, 6=CTRL_SHUTDOWN
            if ctrl_type in (0, 1, 2, 5, 6):
                try:
                    on_close()
                except Exception:
                    pass
                return ctrl_type == 2
            return False

        cb = handler_type(_ctrl_handler)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.SetConsoleCtrlHandler.restype = wintypes.BOOL
        k32.SetConsoleCtrlHandler.argtypes = [handler_type, wintypes.BOOL]
        if k32.SetConsoleCtrlHandler(cb, True):
            return cb
    except Exception:
        pass
    return None


@dataclass
class PanelPaths:
    repo_root: Path = REPO_ROOT
    env_llm: Optional[Path] = None
    env_deepseek: Optional[Path] = None
    panel_config: Optional[Path] = None
    manifest: Optional[Path] = None
    merged_cdb: Optional[Path] = None
    base_cdb: Optional[Path] = None
    extra_script_dir: Optional[Path] = None
    reflections: Optional[Path] = None
    memory: Optional[Path] = None
    candidate_out: Optional[Path] = None
    backup_dir: Optional[Path] = None
    decks_dir: Optional[Path] = None
    mdpro3_deck_dir: Optional[Path] = DEFAULT_MDPRO3_DECK_DIR
    ui_html: Optional[Path] = None
    lobby_host: str = DEFAULT_LOBBY_HOST
    lobby_port: int = DEFAULT_LOBBY_PORT

    def __post_init__(self) -> None:
        r = self.repo_root.resolve()
        self.repo_root = r
        self.env_llm = (self.env_llm or (r / ".env.llm")).resolve()
        self.env_deepseek = (self.env_deepseek or (r / ".env.deepseek")).resolve()
        self.panel_config = (self.panel_config or (r / "data" / "m20_panel_config.json")).resolve()
        self.manifest = (self.manifest or (r / "data" / "cache" / "expansions" / "manifest.json")).resolve()
        self.merged_cdb = (self.merged_cdb or (r / "data" / "cache" / "expansions" / "merged_cards.cdb")).resolve()
        self.base_cdb = (self.base_cdb or (r / "assets" / "cards.cdb")).resolve()
        self.extra_script_dir = (self.extra_script_dir or (r / "data" / "cache" / "expansions" / "scripts")).resolve()
        self.reflections = (self.reflections or (r / "data" / "replays" / "dsh_reflections.jsonl")).resolve()
        self.memory = (self.memory or (r / "data" / "dsh_deck_memory.json")).resolve()
        self.candidate_out = (self.candidate_out or (r / "data" / "m20_flywheel" / "deck_memory_candidates.json")).resolve()
        self.backup_dir = (self.backup_dir or (r / "data" / "m20_flywheel" / "backups")).resolve()
        self.decks_dir = (self.decks_dir or (r / "assets" / "decks")).resolve()
        self.ui_html = (self.ui_html or (r / "scripts" / "panel_ui" / "index.html")).resolve()


class PanelController:
    """Thread-safe controller backing all 6 panel modules."""

    def __init__(self, paths: Optional[PanelPaths] = None) -> None:
        self.paths = paths or PanelPaths()
        self._lock = threading.RLock()
        self._job_guard = _ProcessJobGuard()

        # Duel process state
        self.duel_logs = RingLogBuffer(maxlen=400)
        self._duel_stop = threading.Event()
        self._duel_thread: Optional[threading.Thread] = None
        self._duel_proc: Optional[subprocess.Popen[str]] = None
        self._duel_proxy: Optional[LocalChatInjectProxy] = None
        self._duel_status_file: Optional[Path] = None
        self._duel_round = 0
        self._duel_params: Dict[str, Any] = {}
        self._duel_params_updated_at: float = 0.0
        self._duel_last_error = ""

        # Lobby process state
        self.lobby_logs = RingLogBuffer(maxlen=250)
        self._lobby_proc: Optional[subprocess.Popen[str]] = None

        # Tunnel process state
        self.tunnel_logs = RingLogBuffer(maxlen=250)
        self._tunnel_proc: Optional[subprocess.Popen[str]] = None

        # Cached DIY card code set
        self._diy_codes_cache: Optional[Tuple[float, set[int]]] = None

        # Cached modules
        self._m20_kit_mod: Any = None
        self._curate_mod: Any = None

    def _python_exe(self) -> str:
        return str(_resolve_python_executable(self.paths.repo_root))

    def _load_m20_kit(self) -> Any:
        if self._m20_kit_mod is None:
            self._m20_kit_mod = _load_module_from_path(
                "m20_kit_setup_panel_ref",
                self.paths.repo_root / "scripts" / "m20_kit_setup.py",
            )
        return self._m20_kit_mod

    def _load_curate_mod(self) -> Any:
        if self._curate_mod is None:
            self._curate_mod = _load_module_from_path(
                "curate_deck_memory_panel_ref",
                self.paths.repo_root / "scripts" / "curate_deck_memory.py",
            )
        return self._curate_mod

    def _known_secrets(self) -> List[str]:
        secrets: List[str] = []
        for p in (self.paths.env_llm, self.paths.env_deepseek):
            if p and p.is_file():
                pairs = _read_dotenv_pairs(p)
                for k in ("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
                    v = pairs.get(k, "").strip()
                    if v and not _is_placeholder_or_mask(v):
                        secrets.append(v)
        return secrets

    # ------------------------------------------------------------------
    # Module 1: LLM API Configuration Center
    # ------------------------------------------------------------------
    def _read_effective_llm_raw(self) -> Dict[str, Any]:
        """Internal only — NEVER return directly from an HTTP endpoint."""
        source = "none"
        pairs: Dict[str, str] = {}
        assert self.paths.env_llm is not None and self.paths.env_deepseek is not None
        if self.paths.env_llm.is_file():
            pairs = _read_dotenv_pairs(self.paths.env_llm)
            source = ".env.llm"
        elif self.paths.env_deepseek.is_file():
            pairs = _read_dotenv_pairs(self.paths.env_deepseek)
            source = ".env.deepseek"

        api_key = (pairs.get("LLM_API_KEY") or pairs.get("DEEPSEEK_API_KEY") or "").strip()
        if _is_placeholder_or_mask(api_key):
            api_key = ""
        base_url = (pairs.get("LLM_BASE_URL") or pairs.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com/v1").strip()
        model = (pairs.get("LLM_MODEL") or pairs.get("DEEPSEEK_MODEL") or "deepseek-flash").strip()
        return {
            "source": source,
            "env_llm_exists": self.paths.env_llm.is_file(),
            "env_deepseek_exists": self.paths.env_deepseek.is_file(),
            "api_key": api_key,
            "base_url": base_url,
            "model": model,
        }

    def get_llm_config(self) -> Dict[str, Any]:
        raw = self._read_effective_llm_raw()
        api_key = str(raw["api_key"])
        return {
            "ok": True,
            "source": raw["source"],
            "env_llm_exists": bool(raw["env_llm_exists"]),
            "env_deepseek_exists": bool(raw["env_deepseek_exists"]),
            "base_url": str(raw["base_url"]),
            "model": str(raw["model"]),
            "has_key": bool(api_key),
            "key_mask": mask_api_key(api_key),
            "presets": LLM_PRESETS,
        }

    def save_llm_config(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.paths.env_llm is not None
        current = self._read_effective_llm_raw()
        base_url = str(payload.get("base_url", current["base_url"]) or "").strip()
        model = str(payload.get("model", current["model"]) or "").strip()
        submitted_key = str(payload.get("api_key", "") or "").strip()
        clear_key = bool(payload.get("clear_key", False))

        if base_url and not (base_url.startswith("http://") or base_url.startswith("https://")):
            raise ValueError("Base URL 必须以 http:// 或 https:// 开头")

        if clear_key:
            eff_key = ""
        elif _is_placeholder_or_mask(submitted_key):
            eff_key = str(current["api_key"])
        else:
            eff_key = submitted_key

        lines = [
            "# Generated by scripts/llm_duel_panel.py (DO NOT COMMIT)",
            f"LLM_BASE_URL={base_url}",
            f"LLM_MODEL={model}",
            f"LLM_API_KEY={eff_key}",
            "",
        ]
        _atomic_write_text(self.paths.env_llm, "\n".join(lines))
        return self.get_llm_config()

    def test_llm_connection(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        current = self._read_effective_llm_raw()
        base_url = str(payload.get("base_url") or current["base_url"] or "").strip().rstrip("/")
        model = str(payload.get("model") or current["model"] or "").strip()
        submitted_key = str(payload.get("api_key") or "").strip()
        api_key = str(current["api_key"]) if _is_placeholder_or_mask(submitted_key) else submitted_key

        if not base_url:
            return {"ok": False, "latency_ms": 0.0, "status_code": 0, "reply_preview": "", "error": "请先填写 Base URL"}
        if not (base_url.startswith("http://") or base_url.startswith("https://")):
            return {"ok": False, "latency_ms": 0.0, "status_code": 0, "reply_preview": "", "error": "Base URL 必须以 http:// 或 https:// 开头"}

        secrets = [s for s in (api_key, str(current["api_key"])) if s]
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        t0 = time.monotonic()

        def _do_request(url: str, body: Optional[bytes] = None) -> Tuple[int, str]:
            req = urllib.request.Request(url, data=body, headers=headers, method=("POST" if body is not None else "GET"))
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                return int(resp.getcode() or 200), resp.read().decode("utf-8", errors="replace")

        chat_url = f"{base_url}/chat/completions"
        models_url = f"{base_url}/models"
        chat_error = ""
        chat_status = 0

        if model:
            body_bytes = json.dumps(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                    "temperature": 0,
                }
            ).encode("utf-8")
            try:
                status_code, resp_text = _do_request(chat_url, body_bytes)
                latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
                preview = ""
                try:
                    data = json.loads(resp_text)
                    choices = data.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        msg = choices[0].get("message") or {}
                        preview = str(msg.get("content") or msg.get("reasoning_content") or "").strip()[:120]
                except Exception:
                    preview = resp_text[:120]
                return {
                    "ok": True,
                    "latency_ms": latency_ms,
                    "status_code": status_code,
                    "endpoint": "/chat/completions",
                    "reply_preview": _redact_secret(preview or "OK", secrets),
                    "error": "",
                }
            except urllib.error.HTTPError as exc:
                chat_status = int(exc.code)
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    err_body = str(exc.reason)
                chat_error = _redact_secret(f"HTTP {exc.code}: {err_body}", secrets)
                if exc.code in (401, 403):
                    return {
                        "ok": False,
                        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                        "status_code": chat_status,
                        "endpoint": "/chat/completions",
                        "reply_preview": "",
                        "error": chat_error,
                    }
            except Exception as exc:
                chat_error = _redact_secret(f"{exc.__class__.__name__}: {exc}", secrets)

        # Fallback probe: GET /models
        try:
            status_code, resp_text = _do_request(models_url, None)
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            preview = ""
            try:
                data = json.loads(resp_text)
                items = data.get("data") if isinstance(data, dict) else []
                names = [str(it.get("id")) for it in (items or [])[:5] if isinstance(it, dict) and it.get("id")]
                preview = f"可用模型({len(items or [])}): " + ", ".join(names) if names else "模型列表接口可达"
            except Exception:
                preview = resp_text[:120]
            return {
                "ok": True,
                "latency_ms": latency_ms,
                "status_code": status_code,
                "endpoint": "/models",
                "reply_preview": _redact_secret(preview, secrets),
                "error": "" if not chat_error else f"chat 回退至 /models（原提示: {chat_error[:120]}）",
            }
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:260]
            except Exception:
                err_body = str(exc.reason)
            return {
                "ok": False,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "status_code": int(exc.code),
                "endpoint": "/models",
                "reply_preview": "",
                "error": _redact_secret(chat_error or f"HTTP {exc.code}: {err_body}", secrets),
            }
        except Exception as exc:
            return {
                "ok": False,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "status_code": chat_status,
                "endpoint": "/models",
                "reply_preview": "",
                "error": _redact_secret(chat_error or f"{exc.__class__.__name__}: {exc}", secrets),
            }

    # ------------------------------------------------------------------
    # Module 2: Deck Discovery & Duel Process Control
    # ------------------------------------------------------------------
    def _get_diy_code_set(self) -> set[int]:
        merged = self.paths.merged_cdb
        base = self.paths.base_cdb
        assert merged is not None and base is not None
        if not merged.is_file():
            return set()
        mtime = merged.stat().st_mtime
        if self._diy_codes_cache is not None and self._diy_codes_cache[0] == mtime:
            return self._diy_codes_cache[1]
        diy_codes: set[int] = set()
        try:
            conn_m = sqlite3.connect(f"file:{merged.as_posix()}?mode=ro", uri=True)
            try:
                merged_ids = {int(r[0]) for r in conn_m.execute("SELECT id FROM datas")}
            finally:
                conn_m.close()
            if base.is_file():
                conn_b = sqlite3.connect(f"file:{base.as_posix()}?mode=ro", uri=True)
                try:
                    base_ids = {int(r[0]) for r in conn_b.execute("SELECT id FROM datas")}
                finally:
                    conn_b.close()
                diy_codes = merged_ids - base_ids
            else:
                diy_codes = {c for c in merged_ids if c >= 98000000}
        except sqlite3.Error:
            diy_codes = set()
        self._diy_codes_cache = (mtime, diy_codes)
        return diy_codes

    def list_decks(self) -> Dict[str, Any]:
        diy_codes = self._get_diy_code_set()
        seen_keys: set[str] = set()
        decks: List[Dict[str, Any]] = []

        scan_roots: List[Tuple[str, Optional[Path]]] = [
            ("assets/decks", self.paths.decks_dir),
            ("MDPro3/Deck", self.paths.mdpro3_deck_dir),
        ]
        for source_label, root in scan_roots:
            if root is None or not root.is_dir():
                continue
            try:
                ydk_files = sorted(root.rglob("*.ydk"), key=lambda p: str(p).lower())
            except OSError:
                continue
            for p in ydk_files:
                if not p.is_file():
                    continue
                norm_name = p.stem.strip().lower()
                rel_display = p.name
                try:
                    if source_label == "assets/decks":
                        rel_display = p.relative_to(root).as_posix()
                except ValueError:
                    rel_display = p.name
                dedup_key = f"{norm_name}::{p.stat().st_size}"
                if dedup_key in seen_keys or norm_name in seen_keys:
                    continue
                seen_keys.add(norm_name)
                seen_keys.add(dedup_key)

                main_c, extra_c, side_c = _parse_ydk_counts(p)
                all_codes = main_c + extra_c + side_c
                is_diy = any((c & 0x7FFFFFFF) >= 98000000 or (c & 0x7FFFFFFF) in diy_codes for c in all_codes)
                decks.append(
                    {
                        "name": p.stem,
                        "display": rel_display,
                        "path": str(p.resolve()),
                        "source": source_label,
                        "is_diy": is_diy,
                        "main_count": len(main_c),
                        "extra_count": len(extra_c),
                        "side_count": len(side_c),
                    }
                )
        return {
            "ok": True,
            "count": len(decks),
            "decks": decks,
        }

    def _resolve_harness_rel_or_abs(self) -> Optional[Path]:
        for rel in (
            "build_m20/headless_harness.exe",
            "build_m19/headless_harness.exe",
            "build/headless_harness.exe",
        ):
            cand = self.paths.repo_root / rel
            if cand.is_file():
                return cand
        return None

    def _resolve_fallback_model(self) -> str:
        for rel in (
            "data/selfplay/m19_text_v2/models/lobby_m19.onnx",
            "data/selfplay/m19_text_v2/models/champion.onnx",
            "data/selfplay/m11_local/models/champion.onnx",
        ):
            if (self.paths.repo_root / rel).is_file():
                return rel
        return "data/selfplay/m19_text_v2/models/lobby_m19.onnx"

    def _duel_is_running(self) -> bool:
        with self._lock:
            return self._duel_thread is not None and self._duel_thread.is_alive()

    def _read_bridge_status(self) -> Dict[str, Any]:
        sf = self._duel_status_file
        if sf is None or not sf.is_file():
            return {}
        try:
            data = json.loads(sf.read_text(encoding="utf-8", errors="ignore"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def start_duel(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._duel_is_running():
                return {"ok": False, "error": "AI 决斗进程已在运行中，如需切换参数请先停止或使用热指令。", "status": self.get_duel_status()}

            auto_random = bool(payload.get("auto_random", False))
            deck = "random" if auto_random else str(payload.get("deck", "random") or "random").strip()
            think_level = str(payload.get("think_level", "smart") or "smart").strip().lower()
            depth = str(payload.get("depth", "normal") or "normal").strip().lower()
            route = str(payload.get("route", "llm") or "llm").strip().lower()
            reflect = bool(payload.get("reflect", True))
            target_host = str(payload.get("target_host", DEFAULT_LOBBY_HOST) or DEFAULT_LOBBY_HOST).strip()
            ai_name = str(payload.get("ai_name", "LLM_AI") or "LLM_AI").strip()
            room_pass = str(payload.get("room_pass", "") or "").strip()
            try:
                target_port = int(payload.get("target_port", DEFAULT_LOBBY_PORT))
            except (TypeError, ValueError):
                raise ValueError("目标端口必须是整数")
            if not (1 <= target_port <= 65535):
                raise ValueError("目标端口超出范围 (1-65535)")
            if think_level not in VALID_THINK_LEVELS:
                raise ValueError(f"无效思考档位: {think_level}")
            if depth not in VALID_DEPTHS:
                raise ValueError(f"无效验线深度: {depth}")
            if route not in VALID_ROUTES:
                raise ValueError(f"无效决策路由: {route}")

            bridge_script = self.paths.repo_root / "scripts" / "ygo_tcp_bridge.py"
            if not bridge_script.is_file():
                raise FileNotFoundError("未找到 scripts/ygo_tcp_bridge.py")

            harness_path = self._resolve_harness_rel_or_abs()
            if harness_path is None:
                raise FileNotFoundError("未找到 headless_harness.exe（已检查 build_m20 / build_m19 / build）")

            self._duel_params = {
                "deck": deck,
                "auto_random": auto_random,
                "think_level": think_level,
                "depth": depth,
                "route": route,
                "reflect": reflect,
                "target_host": target_host,
                "target_port": target_port,
                "ai_name": ai_name,
                "room_pass": room_pass,
            }
            self._duel_params_updated_at = time.time()
            self._duel_last_error = ""
            self._duel_round = 0
            self._duel_stop.clear()

            tmp_status = Path(tempfile.gettempdir()) / f"ygo_panel_duel_status_{os.getpid()}.json"
            self._duel_status_file = tmp_status
            try:
                tmp_status.unlink(missing_ok=True)
            except OSError:
                pass

            self._duel_proxy = LocalChatInjectProxy(
                target_host,
                target_port,
                on_log=lambda msg: self.duel_logs.append(msg, level="warn", stream="panel"),
            )
            self.duel_logs.append(
                f"[PANEL] 启动常驻 AI 对战 | 目标 {target_host}:{target_port} | 卡组={deck} | think={think_level} | depth={depth} | route={route}",
                stream="panel",
            )
            self._duel_thread = threading.Thread(
                target=self._duel_supervisor_loop,
                args=(bridge_script, harness_path),
                daemon=True,
            )
            self._duel_thread.start()
            return {"ok": True, "status": self.get_duel_status()}

    def _sync_params_from_bridge_status(self) -> Dict[str, Any]:
        with self._lock:
            sf = self._duel_status_file
            params = dict(self._duel_params)
            updated_at = self._duel_params_updated_at
        if sf is None or not sf.is_file():
            return params
        try:
            st_mtime = float(sf.stat().st_mtime)
            st = json.loads(sf.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, json.JSONDecodeError):
            return params
        if not isinstance(st, dict) or st_mtime <= updated_at:
            return params
        changed = False
        with self._lock:
            if self._duel_params_updated_at > updated_at:
                return dict(self._duel_params)
            tl = str(st.get("think_level") or "").strip().lower()
            if tl in VALID_THINK_LEVELS and self._duel_params.get("think_level") != tl:
                self._duel_params["think_level"] = tl
                changed = True
            dp = str(st.get("llm_depth") or "").strip().lower()
            if dp in VALID_DEPTHS and self._duel_params.get("depth") != dp:
                self._duel_params["depth"] = dp
                changed = True
            rt = str(st.get("llm_route") or "").strip().lower()
            if rt in VALID_ROUTES and self._duel_params.get("route") != rt:
                self._duel_params["route"] = rt
                changed = True
            dk = str(st.get("deck") or "").strip()
            if dk and not self._duel_params.get("auto_random") and Path(dk).is_file() and self._duel_params.get("deck") != dk:
                self._duel_params["deck"] = dk
                changed = True
            if changed:
                self._duel_params_updated_at = st_mtime
            return dict(self._duel_params)

    def _duel_supervisor_loop(self, bridge_script: Path, harness_path: Path) -> None:
        secrets = self._known_secrets()
        fallback_model = self._resolve_fallback_model()
        while not self._duel_stop.is_set():
            params = self._sync_params_from_bridge_status()
            with self._lock:
                proxy = self._duel_proxy
                status_file = self._duel_status_file
            if proxy is None:
                break

            target_host = str(params["target_host"])
            target_port = int(params["target_port"])
            ok_tcp, _, tcp_err = _probe_tcp(target_host, target_port, timeout_sec=1.0)
            if not ok_tcp:
                self.duel_logs.append(
                    f"[PANEL] 等待目标大厅 {target_host}:{target_port} 就绪 ({tcp_err})...",
                    level="warn",
                    stream="panel",
                )
                if self._duel_stop.wait(2.0):
                    break
                continue

            raw_llm = self._read_effective_llm_raw()
            secrets = self._known_secrets()
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            if raw_llm["api_key"]:
                env["LLM_API_KEY"] = str(raw_llm["api_key"])
                env["DEEPSEEK_API_KEY"] = str(raw_llm["api_key"])
            if raw_llm["base_url"]:
                env["LLM_BASE_URL"] = str(raw_llm["base_url"])
                env["DEEPSEEK_BASE_URL"] = str(raw_llm["base_url"])
            if raw_llm["model"]:
                env["LLM_MODEL"] = str(raw_llm["model"])
                env["DEEPSEEK_MODEL"] = str(raw_llm["model"])

            with self._lock:
                self._duel_round += 1
                rnd = self._duel_round

            deck_arg = "random" if params.get("auto_random") else str(params.get("deck") or "random")
            cmd: List[str] = [
                self._python_exe(),
                str(bridge_script),
                "--backend", "llm",
                "--name", str(params.get("ai_name") or "LLM_AI"),
                "--mode", "auto",
                "--deck", deck_arg,
                "--auto-redeck-after-duel",
                "--host", "127.0.0.1",
                "--port", str(proxy.listen_port),
                "--llm-model", str(raw_llm["model"] or "deepseek-flash"),
                "--think-level", str(params["think_level"]),
                "--llm-route", str(params["route"]),
                "--llm-depth", str(params["depth"]),
                "--llm-base-url", str(raw_llm["base_url"] or "https://api.deepseek.com/v1"),
                "--harness", str(harness_path),
                "--model", fallback_model,
                "--control-stdin",
                "--llm-shadow-lookahead",
            ]
            if status_file is not None:
                cmd.extend(["--status-file", str(status_file)])
            if params.get("room_pass"):
                cmd.extend(["--pass", str(params["room_pass"])])
            if params.get("reflect", True):
                cmd.append("--post-duel-reflect")

            self.duel_logs.append(
                f"[PANEL] 第 {rnd} 局进房（模型={raw_llm['model']}，卡组={deck_arg}，think={params['think_level']}，depth={params['depth']}，route={params['route']}）...",
                stream="panel",
            )
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.paths.repo_root),
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception as exc:
                msg = _redact_secret(f"启动桥接进程失败: {exc}", secrets)
                with self._lock:
                    self._duel_last_error = msg
                self.duel_logs.append(f"[ERROR] {msg}", level="error", stream="panel")
                break

            self._job_guard.attach(proc)
            with self._lock:
                self._duel_proc = proc

            def _pump(pipe: Any, stream_name: str) -> None:
                try:
                    for line in iter(pipe.readline, ""):
                        redacted = _redact_secret(line.rstrip("\r\n"), secrets)
                        if redacted:
                            lvl = "error" if ("ERROR" in redacted or "Traceback" in redacted) else "info"
                            self.duel_logs.append(redacted, level=lvl, stream=stream_name)
                except Exception:
                    pass
                finally:
                    try:
                        pipe.close()
                    except Exception:
                        pass

            t_out = threading.Thread(target=_pump, args=(proc.stdout, "stdout"), daemon=True)
            t_err = threading.Thread(target=_pump, args=(proc.stderr, "stderr"), daemon=True)
            t_out.start()
            t_err.start()

            rc = proc.wait()
            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)
            with self._lock:
                self._duel_proc = None

            if self._duel_stop.is_set():
                self.duel_logs.append(f"[PANEL] AI 对战进程已停止 (rc={rc})", stream="panel")
                break

            self.duel_logs.append(
                f"[PANEL] 第 {rnd} 局已结束 (rc={rc})，1.5s 后自动重连守房...",
                level="warn",
                stream="panel",
            )
            if self._duel_stop.wait(1.5):
                break

        with self._lock:
            if self._duel_proxy is not None:
                self._duel_proxy.close()
                self._duel_proxy = None

    def stop_duel(self) -> Dict[str, Any]:
        with self._lock:
            self._duel_stop.set()
            proc = self._duel_proc
            thread = self._duel_thread
            proxy = self._duel_proxy

        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()

        if proxy is not None:
            proxy.close()

        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        with self._lock:
            self._duel_proc = None
            self._duel_thread = None
            self._duel_proxy = None
        return {"ok": True, "status": self.get_duel_status()}

    def _send_stdin_cmd(self, proc: Optional[subprocess.Popen[str]], obj: Dict[str, Any]) -> bool:
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return False
        try:
            proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            return True
        except Exception:
            return False

    def send_duel_command(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self._duel_is_running():
            return {"ok": False, "error": "当前没有运行中的 AI 对战进程"}

        cmd = str(payload.get("cmd", "") or "").strip().lower()
        with self._lock:
            proc = self._duel_proc
            proxy = self._duel_proxy

        if cmd in ("set_think", "think", "!think"):
            val = str(payload.get("value", "") or "").strip().lower()
            if val not in VALID_THINK_LEVELS:
                raise ValueError(f"无效思考档位: {val}（可选: {', '.join(VALID_THINK_LEVELS)}）")
            with self._lock:
                self._duel_params["think_level"] = val
                self._duel_params_updated_at = time.time()
            ok_stdin = self._send_stdin_cmd(proc, {"cmd": "set_think", "value": val})
            ok_inj = ok_stdin or self._inject_chat_command(proxy, f"!think {val}")
            msg = f"已热切换 think={val}" if ok_stdin else (f"已热发送 !think {val}" if ok_inj else f"已更新下一局 think={val}（当前无活动连接）")
            self.duel_logs.append(f"[PANEL-HOT] {msg}", stream="panel")
            return {"ok": True, "applied_live": ok_inj, "message": msg, "status": self.get_duel_status()}

        if cmd in ("set_depth", "depth", "!depth"):
            val = str(payload.get("value", "") or "").strip().lower()
            if val not in VALID_DEPTHS:
                raise ValueError(f"无效验线深度: {val}（可选: normal, deep）")
            with self._lock:
                self._duel_params["depth"] = val
                self._duel_params_updated_at = time.time()
            ok_stdin = self._send_stdin_cmd(proc, {"cmd": "set_depth", "value": val})
            ok_inj = ok_stdin or self._inject_chat_command(proxy, f"!depth {val}")
            msg = f"已热切换 depth={val}" if ok_stdin else (f"已热发送 !depth {val}" if ok_inj else f"已更新下一局 depth={val}（当前无活动连接）")
            self.duel_logs.append(f"[PANEL-HOT] {msg}", stream="panel")
            return {"ok": True, "applied_live": ok_inj, "message": msg, "status": self.get_duel_status()}

        if cmd in ("set_route", "route", "!route"):
            val = str(payload.get("value", "") or "").strip().lower()
            if val not in VALID_ROUTES:
                raise ValueError(f"无效决策路由: {val}（可选: llm, hybrid）")
            with self._lock:
                self._duel_params["route"] = val
                self._duel_params_updated_at = time.time()
            ok_stdin = self._send_stdin_cmd(proc, {"cmd": "set_route", "value": val})
            ok_inj = ok_stdin or self._inject_chat_command(proxy, f"!route {val}")
            msg = f"已热切换 route={val}" if ok_stdin else (f"已热发送 !route {val}" if ok_inj else f"已更新下一局 route={val}（当前无活动连接）")
            self.duel_logs.append(f"[PANEL-HOT] {msg}", stream="panel")
            return {"ok": True, "applied_live": ok_inj, "message": msg, "status": self.get_duel_status()}

        if cmd in ("swap_deck", "deck", "!deck"):
            deck_val = str(payload.get("deck") or payload.get("value") or "").strip()
            if not deck_val:
                raise ValueError("请指定目标卡组路径或关键词")
            deck_path = Path(deck_val)
            with self._lock:
                self._duel_params["deck"] = deck_val
                self._duel_params["auto_random"] = (deck_val.lower() == "random")
                self._duel_params_updated_at = time.time()
            if deck_path.is_file() and proc is not None and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "swap_deck", "deck": str(deck_path.resolve())}, ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                    msg = f"已热切换卡组: {deck_path.name}"
                    self.duel_logs.append(f"[PANEL-HOT] {msg}", stream="panel")
                    return {"ok": True, "applied_live": True, "message": msg, "status": self.get_duel_status()}
                except Exception as exc:
                    return {"ok": False, "error": f"发送切卡组指令失败: {exc}"}
            ok_inj = self._inject_chat_command(proxy, f"!deck {deck_val}")
            msg = f"已热发送 !deck {deck_val}" if ok_inj else f"已记录卡组变更（下一局生效）: {deck_val}"
            self.duel_logs.append(f"[PANEL-HOT] {msg}", stream="panel")
            return {"ok": True, "applied_live": ok_inj, "message": msg, "status": self.get_duel_status()}

        if cmd == "start_duel":
            if proc is not None and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "start_duel"}) + "\n")
                    proc.stdin.flush()
                    self.duel_logs.append("[PANEL-HOT] 已发送 start_duel 指令", stream="panel")
                    return {"ok": True, "applied_live": True, "message": "已发送开始决斗指令", "status": self.get_duel_status()}
                except Exception as exc:
                    return {"ok": False, "error": f"发送失败: {exc}"}
            return {"ok": False, "error": "桥接子进程 stdin 不可用"}

        raise ValueError(f"不支持的热指令: {cmd}")

    def _inject_chat_command(self, proxy: Optional[LocalChatInjectProxy], chat_text: str) -> bool:
        if proxy is None:
            return False
        st = self._read_bridge_status()
        seat = st.get("seat")
        sender = 0 if seat == 1 else 1
        return proxy.inject_chat_to_client(chat_text, sender=sender)

    def get_duel_status(self) -> Dict[str, Any]:
        running = self._duel_is_running()
        params = self._sync_params_from_bridge_status() if running else None
        with self._lock:
            pid = self._duel_proc.pid if (self._duel_proc is not None and self._duel_proc.poll() is None) else None
            if params is None:
                params = dict(self._duel_params)
            rnd = self._duel_round
            last_err = self._duel_last_error
        _, last_seq, total = self.duel_logs.since(999999999)
        return {
            "ok": True,
            "running": running,
            "pid": pid,
            "round": rnd,
            "params": params,
            "bridge_status": self._read_bridge_status() if running else {},
            "log_count": total,
            "last_seq": last_seq,
            "last_error": last_err,
        }

    def get_duel_logs(self, since: int = 0) -> Dict[str, Any]:
        items, last_seq, total = self.duel_logs.since(since)
        return {
            "ok": True,
            "logs": items,
            "last_seq": last_seq,
            "total": total,
            "running": self._duel_is_running(),
        }

    # ------------------------------------------------------------------
    # Module 3: Local Lobby (:7911) & DIY Expansion Manager
    # ------------------------------------------------------------------
    def get_lobby_status(self) -> Dict[str, Any]:
        host = self.paths.lobby_host
        port = self.paths.lobby_port
        reachable, latency_ms, err = _probe_tcp(host, port, timeout_sec=0.5)
        with self._lock:
            proc_alive = self._lobby_proc is not None and self._lobby_proc.poll() is None
            pid = self._lobby_proc.pid if proc_alive and self._lobby_proc is not None else None

        if proc_alive:
            state = "panel_managed"
            label = "运行中（面板托管）"
        elif reachable:
            state = "external"
            label = "运行中（外部托管）"
        else:
            state = "stopped"
            label = "未运行"

        harness = self._resolve_harness_rel_or_abs()
        return {
            "ok": True,
            "state": state,
            "state_label": label,
            "reachable": reachable,
            "managed_by_panel": proc_alive,
            "host": host,
            "port": port,
            "latency_ms": latency_ms if reachable else 0.0,
            "pid": pid,
            "probe_error": err if not reachable else "",
            "harness_path": str(harness) if harness else "",
            "log_tail": self.lobby_logs.tail(40),
        }

    def start_lobby(self) -> Dict[str, Any]:
        cur = self.get_lobby_status()
        if cur["reachable"] or cur["managed_by_panel"]:
            return {
                "ok": True,
                "already_running": True,
                "message": f"端口 {self.paths.lobby_port} 已处于「{cur['state_label']}」状态，无需重复启动。",
                "status": cur,
            }

        harness = self._resolve_harness_rel_or_abs()
        if harness is None:
            raise FileNotFoundError("未找到 headless_harness.exe（已检查 build_m20 / build_m19 / build）")

        merged_cdb = self.paths.merged_cdb
        base_cdb = self.paths.base_cdb
        extra_dir = self.paths.extra_script_dir
        assert merged_cdb is not None and base_cdb is not None and extra_dir is not None

        def _arg_path(p: Path) -> str:
            # Prefer repo-relative POSIX paths so Windows non-ASCII repo paths do not
            # pass raw GBK bytes into C++ nlohmann::json argv logging.
            try:
                return p.resolve().relative_to(self.paths.repo_root.resolve()).as_posix()
            except ValueError:
                return str(p)

        cmd: List[str] = [
            str(harness),
            "--tcp-lobby-port", str(self.paths.lobby_port),
            "--tcp-host-bind", self.paths.lobby_host,
            "--lobby-mode", "single",
        ]
        if merged_cdb.is_file():
            cmd.extend(["--cdb", _arg_path(merged_cdb)])
            if extra_dir.is_dir():
                cmd.extend(["--extra-script-dir", _arg_path(extra_dir)])
        elif base_cdb.is_file():
            cmd.extend(["--cdb", _arg_path(base_cdb)])
        else:
            raise FileNotFoundError("未找到可用数据库 (merged_cards.cdb 或 assets/cards.cdb)")

        self.lobby_logs.append(f"[PANEL] 直接启动大厅进程: {' '.join(cmd)}", stream="panel")
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.paths.repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        attached = self._job_guard.attach(proc)
        with self._lock:
            self._lobby_proc = proc
        if attached:
            self.lobby_logs.append("[PANEL] 已绑定大厅进程到面板生命周期 (Job Object，随服务退出自动回收)。", stream="panel")

        def _pump(pipe: Any, stream_name: str) -> None:
            try:
                for line in iter(pipe.readline, ""):
                    if line.strip():
                        self.lobby_logs.append(line.rstrip("\r\n"), stream=stream_name)
            except Exception:
                pass
            finally:
                try:
                    pipe.close()
                except Exception:
                    pass

        threading.Thread(target=_pump, args=(proc.stdout, "stdout"), daemon=True).start()
        threading.Thread(target=_pump, args=(proc.stderr, "stderr"), daemon=True).start()

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            ok, _, _ = _probe_tcp(self.paths.lobby_host, self.paths.lobby_port, timeout_sec=0.25)
            if ok:
                break
            time.sleep(0.15)

        st = self.get_lobby_status()
        if not st["reachable"] and not st["managed_by_panel"]:
            return {"ok": False, "error": "大厅进程退出，请查看大厅日志。", "status": st}
        return {"ok": True, "already_running": False, "message": "本地大厅已启动并挂载 DIY 扩展。", "status": st}

    def stop_lobby(self) -> Tuple[int, Dict[str, Any]]:
        st = self.get_lobby_status()
        if st["state"] == "external":
            return (
                HTTPStatus.CONFLICT,
                {
                    "ok": False,
                    "blocked": True,
                    "error": f"端口 {self.paths.lobby_port} 当前由外部进程托管，面板拒绝强杀。如需关闭请在启动它的外部窗口中手动停止。",
                    "status": st,
                },
            )
        with self._lock:
            proc = self._lobby_proc
            self._lobby_proc = None
        if proc is None or proc.poll() is not None:
            return HTTPStatus.OK, {"ok": True, "message": "当前没有面板托管的大厅进程。", "status": self.get_lobby_status()}

        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
        self.lobby_logs.append("[PANEL] 已停止面板托管的大厅进程。", stream="panel")
        return HTTPStatus.OK, {"ok": True, "message": "已停止面板托管的本地大厅。", "status": self.get_lobby_status()}

    def get_diy_status(self) -> Dict[str, Any]:
        manifest_path = self.paths.manifest
        sync_script = self.paths.repo_root / "scripts" / "expansion_sync.py"
        assert manifest_path is not None
        manifest: Dict[str, Any] = {}
        exists = manifest_path.is_file()
        if exists:
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(loaded, dict):
                    manifest = loaded
            except (OSError, json.JSONDecodeError):
                manifest = {}
        return {
            "ok": True,
            "manifest_exists": exists,
            "has_expansions": bool(manifest.get("has_expansions", False)),
            "expansion_cards_count": int(manifest.get("expansion_cards_count", 0) or 0),
            "expansion_scripts_count": int(manifest.get("expansion_scripts_count", 0) or 0),
            "active_cdb": str(manifest.get("active_cdb", "")),
            "extra_script_dir": str(manifest.get("extra_script_dir", "")),
            "sources": manifest.get("sources") or [],
            "updated_at": str(manifest.get("updated_at", "")),
            "sync_script_available": sync_script.is_file(),
            "sync_script_path": "scripts/expansion_sync.py" if sync_script.is_file() else "",
        }

    def sync_diy_expansions(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        sync_script = self.paths.repo_root / "scripts" / "expansion_sync.py"
        if not sync_script.is_file():
            return {
                "ok": False,
                "error": "未探测到 scripts/expansion_sync.py，请将 DIY .ypk 放入 expansions 目录并手动运行同步工具。",
                "status": self.get_diy_status(),
            }
        cmd = [self._python_exe(), str(sync_script)]
        if bool(payload.get("force", False)):
            cmd.append("--force")
        proc = subprocess.run(
            cmd,
            cwd=str(self.paths.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._diy_codes_cache = None
        output = (proc.stdout + "\n" + proc.stderr).strip()[-2000:]
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "output": output,
            "error": "" if proc.returncode == 0 else "扩展同步执行失败，请检查输出。",
            "status": self.get_diy_status(),
        }

    # ------------------------------------------------------------------
    # Module 4: Tunnel & Multiplayer Center
    # ------------------------------------------------------------------
    def _default_tunnel_config(self) -> Dict[str, Any]:
        remote_addr = "frp.example.com:12345"
        tui_cfg = self.paths.repo_root / "data" / "tui_last_config.json"
        if tui_cfg.is_file():
            try:
                lc = json.loads(tui_cfg.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(lc, dict) and str(lc.get("remote_game_addr", "")).strip():
                    remote_addr = str(lc["remote_game_addr"]).strip()
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "remote_addr": remote_addr,
            "room_pass": "",
            "ai_name": "LLM_AI",
            "frpc_command": "",
        }

    def get_tunnel_config(self) -> Dict[str, Any]:
        cfg = self._default_tunnel_config()
        p = self.paths.panel_config
        assert p is not None
        if p.is_file():
            try:
                saved = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(saved, dict):
                    for k in ("remote_addr", "room_pass", "ai_name", "frpc_command"):
                        if k in saved and saved[k] is not None:
                            cfg[k] = str(saved[k])
            except (OSError, json.JSONDecodeError):
                pass
        with self._lock:
            managed_alive = self._tunnel_proc is not None and self._tunnel_proc.poll() is None
            pid = self._tunnel_proc.pid if managed_alive and self._tunnel_proc is not None else None
        return {
            "ok": True,
            "config": cfg,
            "managed_running": managed_alive,
            "managed_pid": pid,
            "sakura_processes": _detect_sakura_processes(),
            "logs": self.tunnel_logs.tail(60),
        }

    def save_tunnel_config(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        cur = self.get_tunnel_config()["config"]
        new_cfg = {
            "remote_addr": str(payload.get("remote_addr", cur["remote_addr"]) or "").strip(),
            "room_pass": str(payload.get("room_pass", cur["room_pass"]) or "").strip(),
            "ai_name": str(payload.get("ai_name", cur["ai_name"]) or "LLM_AI").strip(),
            "frpc_command": str(payload.get("frpc_command", cur["frpc_command"]) or "").strip(),
        }
        if new_cfg["remote_addr"]:
            host, port = _parse_host_port(new_cfg["remote_addr"])
            if not host:
                raise ValueError("远程穿透地址无效")
            new_cfg["remote_addr"] = f"{host}:{port}"
        assert self.paths.panel_config is not None
        _atomic_write_json(self.paths.panel_config, new_cfg)
        return self.get_tunnel_config()

    def test_tunnel(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        cur = self.get_tunnel_config()["config"]
        addr = str(payload.get("remote_addr") or cur["remote_addr"] or "").strip()
        sakura = _detect_sakura_processes()
        if not addr:
            return {
                "ok": False,
                "online": False,
                "host": "",
                "port": 0,
                "latency_ms": 0.0,
                "error": "请先填写远程穿透地址（如 frp.example.com:12345）",
                "sakura_running": bool(sakura),
                "sakura_processes": sakura,
            }
        host, port = _parse_host_port(addr)
        online, latency_ms, err = _probe_tcp(host, port, timeout_sec=2.0)
        return {
            "ok": True,
            "online": online,
            "host": host,
            "port": port,
            "latency_ms": latency_ms,
            "error": err if not online else "",
            "sakura_running": bool(sakura),
            "sakura_processes": sakura,
        }

    def start_tunnel(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._tunnel_proc is not None and self._tunnel_proc.poll() is None:
                return {"ok": True, "already_running": True, "message": "自定义 frpc 隧道已在运行。", "status": self.get_tunnel_config()}
        cmd_str = str(payload.get("frpc_command") or self.get_tunnel_config()["config"].get("frpc_command") or "").strip()
        if not cmd_str:
            raise ValueError("请先填写自定义 frpc 启动命令行")
        try:
            args = shlex.split(cmd_str, posix=(os.name != "nt"))
        except ValueError as exc:
            raise ValueError(f"frpc 命令行解析失败: {exc}")
        if not args:
            raise ValueError("frpc 命令行不能为空")
        args = [a.strip('"') for a in args]

        self.tunnel_logs.append(f"[PANEL] 启动自定义隧道: {args[0]} ...", stream="panel")
        proc = subprocess.Popen(
            args,
            cwd=str(self.paths.repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._job_guard.attach(proc)
        with self._lock:
            self._tunnel_proc = proc

        def _pump(pipe: Any, stream_name: str) -> None:
            try:
                for line in iter(pipe.readline, ""):
                    if line.strip():
                        self.tunnel_logs.append(line.rstrip("\r\n"), stream=stream_name)
            except Exception:
                pass
            finally:
                try:
                    pipe.close()
                except Exception:
                    pass

        threading.Thread(target=_pump, args=(proc.stdout, "stdout"), daemon=True).start()
        threading.Thread(target=_pump, args=(proc.stderr, "stderr"), daemon=True).start()
        return {"ok": True, "already_running": False, "message": "自定义 frpc 隧道已启动。", "status": self.get_tunnel_config()}

    def stop_tunnel(self) -> Dict[str, Any]:
        with self._lock:
            proc = self._tunnel_proc
            self._tunnel_proc = None
        if proc is None or proc.poll() is not None:
            return {"ok": True, "message": "当前没有面板托管的隧道进程。", "status": self.get_tunnel_config()}
        proc.terminate()
        try:
            proc.wait(timeout=2.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
        self.tunnel_logs.append("[PANEL] 已停止面板托管的自定义隧道进程。", stream="panel")
        return {"ok": True, "message": "已停止面板托管的隧道进程。", "status": self.get_tunnel_config()}

    # ------------------------------------------------------------------
    # Module 5: MCP One-Click Hub
    # ------------------------------------------------------------------
    def get_mcp_check(self) -> Dict[str, Any]:
        mod = self._load_m20_kit()
        results = mod.run_env_checks(
            repo_root=self.paths.repo_root,
            host=self.paths.lobby_host,
            port=self.paths.lobby_port,
        )
        items: List[Dict[str, str]] = []
        summary = {"ok": 0, "warn": 0, "missing": 0}
        for r in results:
            st = str(r.status).upper()
            if st == "OK":
                summary["ok"] += 1
            elif st == "WARN":
                summary["warn"] += 1
            else:
                summary["missing"] += 1
            items.append(
                {
                    "name": str(r.name),
                    "status": st,
                    "detail": str(r.detail),
                    "hint": str(r.hint or ""),
                }
            )
        return {"ok": True, "items": items, "summary": summary}

    def get_mcp_config(self) -> Dict[str, Any]:
        mod = self._load_m20_kit()
        cfg = mod.build_mcp_config(repo_root=self.paths.repo_root)
        return {
            "ok": True,
            "config": cfg,
            "config_json": json.dumps(cfg, ensure_ascii=False, indent=2),
            "clients": MCP_CLIENT_GUIDES,
        }

    # ------------------------------------------------------------------
    # Module 6: Symbolic Memory Curation Center
    # ------------------------------------------------------------------
    def get_memory_status(self) -> Dict[str, Any]:
        assert self.paths.reflections is not None and self.paths.memory is not None
        ref_records: List[Dict[str, Any]] = []
        if self.paths.reflections.is_file():
            try:
                curate = self._load_curate_mod()
                ref_records = curate.parse_reflection_lines(self.paths.reflections)
            except Exception:
                ref_records = []

        deck_stats_map: Dict[str, Dict[str, Any]] = {}
        for rec in ref_records:
            dk = str(rec.get("deck_key") or "default")
            entry = deck_stats_map.setdefault(
                dk,
                {
                    "deck_key": dk,
                    "deck_name": str(rec.get("deck_name") or dk),
                    "total": 0,
                    "win": 0,
                    "loss": 0,
                    "draw": 0,
                },
            )
            entry["total"] += 1
            res = str(rec.get("result") or "draw")
            if res in ("win", "loss", "draw"):
                entry[res] += 1

        mem_decks: List[Dict[str, Any]] = []
        default_tips_count = 0
        if self.paths.memory.is_file():
            try:
                mem_obj = json.loads(self.paths.memory.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(mem_obj, dict):
                    for d in mem_obj.get("decks") or []:
                        if not isinstance(d, dict):
                            continue
                        tips = d.get("tips") or []
                        mem_decks.append(
                            {
                                "id": str(d.get("id") or ""),
                                "title": str(d.get("title") or d.get("id") or ""),
                                "tip_count": len(tips),
                                "total_chars": sum(len(str(t)) for t in tips),
                            }
                        )
                    default_obj = mem_obj.get("default")
                    if isinstance(default_obj, dict):
                        default_tips_count = len(default_obj.get("tips") or [])
            except (OSError, json.JSONDecodeError):
                pass

        return {
            "ok": True,
            "reflections_exists": self.paths.reflections.is_file(),
            "reflections_count": len(ref_records),
            "reflection_decks": sorted(deck_stats_map.values(), key=lambda x: (-x["total"], x["deck_key"])),
            "memory_exists": self.paths.memory.is_file(),
            "memory_deck_count": len(mem_decks),
            "memory_total_tips": sum(x["tip_count"] for x in mem_decks) + default_tips_count,
            "memory_decks": mem_decks,
            "default_tips_count": default_tips_count,
        }

    def _run_curate(self, payload: Dict[str, Any], *, apply: bool) -> Dict[str, Any]:
        assert self.paths.reflections is not None
        assert self.paths.memory is not None
        assert self.paths.candidate_out is not None
        assert self.paths.backup_dir is not None

        script = self.paths.repo_root / "scripts" / "curate_deck_memory.py"
        if not script.is_file():
            raise FileNotFoundError("未找到 scripts/curate_deck_memory.py")

        no_llm = bool(payload.get("no_llm", True))
        deck_filter = str(payload.get("deck", "") or "").strip()

        cmd = [
            self._python_exe(),
            str(script),
            "--reflections", str(self.paths.reflections),
            "--memory", str(self.paths.memory),
            "--out", str(self.paths.candidate_out),
            "--backup-dir", str(self.paths.backup_dir),
        ]
        if deck_filter:
            cmd.extend(["--deck", deck_filter])
        if no_llm:
            cmd.append("--no-llm")
        if apply:
            cmd.append("--apply")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        secrets: List[str] = []
        if not no_llm:
            raw_llm = self._read_effective_llm_raw()
            secrets = self._known_secrets()
            if raw_llm["api_key"]:
                env["LLM_API_KEY"] = str(raw_llm["api_key"])
                env["DEEPSEEK_API_KEY"] = str(raw_llm["api_key"])
            if raw_llm["base_url"]:
                env["LLM_BASE_URL"] = str(raw_llm["base_url"])
                env["DEEPSEEK_BASE_URL"] = str(raw_llm["base_url"])
            if raw_llm["model"]:
                env["LLM_MODEL"] = str(raw_llm["model"])
                env["DEEPSEEK_MODEL"] = str(raw_llm["model"])

        proc = subprocess.run(
            cmd,
            cwd=str(self.paths.repo_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        stdout = _redact_secret(proc.stdout or "", secrets)
        stderr = _redact_secret(proc.stderr or "", secrets)

        if proc.returncode != 0:
            return {
                "ok": False,
                "applied": False,
                "empty": False,
                "diff": "",
                "output": (stdout + "\n" + stderr).strip()[-2000:],
                "error": f"curate_deck_memory.py 执行失败 (rc={proc.returncode})",
            }

        if "未找到复盘记录" in stdout or "未匹配到卡组" in stdout:
            return {
                "ok": True,
                "applied": False,
                "empty": True,
                "diff": "",
                "backup_info": "",
                "no_llm": no_llm,
                "message": "当前暂无可提炼的复盘记录。",
                "output": stdout.strip(),
            }

        diff_txt = ""
        marker = "=== Diff 预览 ==="
        if marker in stdout:
            after = stdout.split(marker, 1)[1]
            for stop_marker in ("=== 已应用至:", "=== 安全提示:"):
                if stop_marker in after:
                    after = after.split(stop_marker, 1)[0]
            diff_txt = after.strip()

        backup_info = ""
        if "=== 原文件已备份至:" in stdout:
            bline = stdout.split("=== 原文件已备份至:", 1)[1].splitlines()[0].strip()
            backup_info = bline.rstrip("=").strip()

        return {
            "ok": True,
            "applied": apply,
            "empty": False,
            "no_llm": no_llm,
            "diff": diff_txt,
            "candidate_path": str(self.paths.candidate_out),
            "backup_info": backup_info,
            "message": ("已备份原记忆文件并应用更新。" if apply else "已生成候选 Diff 预览（未修改真实记忆文件）。"),
            "output": stdout.strip(),
        }

    def preview_memory(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._run_curate(payload, apply=False)

    def apply_memory(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if not bool(payload.get("confirm", False)):
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "需要二次确认（confirm=true）才能覆盖记忆文件。"}
        res = self._run_curate(payload, apply=True)
        return (HTTPStatus.OK if res.get("ok") else HTTPStatus.INTERNAL_SERVER_ERROR), res

    # ------------------------------------------------------------------
    # Graceful cleanup (only panel-owned subprocesses!)
    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        try:
            self.stop_duel()
        except Exception:
            pass
        try:
            if self.get_lobby_status().get("managed_by_panel"):
                self.stop_lobby()
        except Exception:
            pass
        try:
            self.stop_tunnel()
        except Exception:
            pass
        try:
            self._job_guard.close()
        except Exception:
            pass
        sf = self._duel_status_file
        if sf is not None:
            try:
                sf.unlink(missing_ok=True)
            except OSError:
                pass


def make_handler(controller: PanelController) -> type[BaseHTTPRequestHandler]:
    class PanelHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence noisy per-request logs; never print secrets.
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(int(code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def _read_json_body(self) -> Dict[str, Any]:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                length = int(length_hdr)
            except ValueError:
                raise ValueError("Invalid Content-Length")
            if length < 0 or length > 2 * 1024 * 1024:
                raise ValueError("Request body too large")
            if length == 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            if not raw.strip():
                return {}
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object")
            return obj

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                if path in ("/", "/index.html"):
                    html_path = controller.paths.ui_html
                    assert html_path is not None
                    if not html_path.is_file():
                        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "UI 文件 scripts/panel_ui/index.html 不存在"})
                        return
                    self._send_html(html_path.read_bytes())
                    return
                if path == "/api/health":
                    self._send_json(HTTPStatus.OK, {"ok": True, "service": "ygo-duel-panel", "ts": _now_iso()})
                    return
                if path == "/api/llm/config":
                    self._send_json(HTTPStatus.OK, controller.get_llm_config())
                    return
                if path == "/api/decks":
                    self._send_json(HTTPStatus.OK, controller.list_decks())
                    return
                if path == "/api/duel/status":
                    self._send_json(HTTPStatus.OK, controller.get_duel_status())
                    return
                if path == "/api/duel/logs":
                    since = int((qs.get("since") or ["0"])[0] or "0")
                    self._send_json(HTTPStatus.OK, controller.get_duel_logs(since=since))
                    return
                if path == "/api/lobby/status":
                    self._send_json(HTTPStatus.OK, controller.get_lobby_status())
                    return
                if path == "/api/diy/status":
                    self._send_json(HTTPStatus.OK, controller.get_diy_status())
                    return
                if path == "/api/tunnel/config":
                    self._send_json(HTTPStatus.OK, controller.get_tunnel_config())
                    return
                if path == "/api/mcp/check":
                    self._send_json(HTTPStatus.OK, controller.get_mcp_check())
                    return
                if path == "/api/mcp/config":
                    self._send_json(HTTPStatus.OK, controller.get_mcp_config())
                    return
                if path == "/api/memory/status":
                    self._send_json(HTTPStatus.OK, controller.get_memory_status())
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown endpoint: {path}"})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": _redact_secret(str(exc), controller._known_secrets())},
                )

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/llm/config":
                    self._send_json(HTTPStatus.OK, controller.save_llm_config(body))
                    return
                if path == "/api/llm/test":
                    self._send_json(HTTPStatus.OK, controller.test_llm_connection(body))
                    return
                if path == "/api/duel/start":
                    self._send_json(HTTPStatus.OK, controller.start_duel(body))
                    return
                if path == "/api/duel/stop":
                    self._send_json(HTTPStatus.OK, controller.stop_duel())
                    return
                if path == "/api/duel/command":
                    self._send_json(HTTPStatus.OK, controller.send_duel_command(body))
                    return
                if path == "/api/duel/logs/clear":
                    controller.duel_logs.clear()
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return
                if path == "/api/lobby/start":
                    self._send_json(HTTPStatus.OK, controller.start_lobby())
                    return
                if path == "/api/lobby/stop":
                    code, resp = controller.stop_lobby()
                    self._send_json(code, resp)
                    return
                if path == "/api/diy/sync":
                    self._send_json(HTTPStatus.OK, controller.sync_diy_expansions(body))
                    return
                if path == "/api/tunnel/config":
                    self._send_json(HTTPStatus.OK, controller.save_tunnel_config(body))
                    return
                if path == "/api/tunnel/test":
                    self._send_json(HTTPStatus.OK, controller.test_tunnel(body))
                    return
                if path == "/api/tunnel/start":
                    self._send_json(HTTPStatus.OK, controller.start_tunnel(body))
                    return
                if path == "/api/tunnel/stop":
                    self._send_json(HTTPStatus.OK, controller.stop_tunnel())
                    return
                if path == "/api/memory/preview":
                    self._send_json(HTTPStatus.OK, controller.preview_memory(body))
                    return
                if path == "/api/memory/apply":
                    code, resp = controller.apply_memory(body)
                    self._send_json(code, resp)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown endpoint: {path}"})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": _redact_secret(str(exc), controller._known_secrets())},
                )

    return PanelHTTPHandler


def _find_app_browser_candidates() -> List[Tuple[str, Path]]:
    """Return ordered list of (browser_label, executable_path) for Edge/Chrome app mode."""
    candidates: List[Tuple[str, Path]] = []
    seen: set[str] = set()

    def _add(label: str, raw: Optional[str | Path]) -> None:
        if not raw:
            return
        p = Path(raw)
        key = str(p).lower()
        if key in seen:
            return
        seen.add(key)
        candidates.append((label, p))

    if os.name == "nt":
        pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        local_app = os.environ.get("LOCALAPPDATA", "")
        _add("Edge", Path(pf86) / r"Microsoft\Edge\Application\msedge.exe")
        _add("Edge", Path(pf) / r"Microsoft\Edge\Application\msedge.exe")
        _add("Edge", shutil.which("msedge"))
        _add("Chrome", Path(pf) / r"Google\Chrome\Application\chrome.exe")
        _add("Chrome", Path(pf86) / r"Google\Chrome\Application\chrome.exe")
        if local_app:
            _add("Chrome", Path(local_app) / r"Google\Chrome\Application\chrome.exe")
        _add("Chrome", shutil.which("chrome"))
    else:
        _add("Edge", shutil.which("msedge"))
        _add("Edge", shutil.which("microsoft-edge"))
        _add("Chrome", shutil.which("google-chrome"))
        _add("Chrome", shutil.which("chrome"))
        _add("Chrome", shutil.which("chromium"))

    return candidates


def _open_browser_window(url: str) -> str:
    """Open URL preferentially in Edge App mode, falling back to Chrome App mode or default browser."""
    for label, exe in _find_app_browser_candidates():
        if exe.is_file():
            try:
                subprocess.Popen(
                    [str(exe), f"--app={url}"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
                print(f"[ygo-duel-panel] 已拉起 {label} 独立窗口: {exe}", flush=True)
                return f"{label}:{exe}"
            except OSError:
                continue
    webbrowser.open(url)
    print(f"[ygo-duel-panel] 未找到 Edge/Chrome，已回退系统默认浏览器: {url}", flush=True)
    return "default"


def _is_panel_already_running(host: str, port: int, timeout_sec: float = 1.0) -> bool:
    """Return True if an HTTP server is already responding on host:port."""
    probe_host = "127.0.0.1" if host in ("", "0.0.0.0", "::") else host
    alive, _, _ = _probe_tcp(probe_host, port, timeout_sec=timeout_sec)
    if not alive:
        return False
    url = f"http://{probe_host}:{port}/"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return 200 <= resp.status < 500
    except urllib.error.HTTPError as exc:
        return 200 <= exc.code < 500
    except (OSError, urllib.error.URLError):
        return False


def run_self_test() -> int:
    """Isolated end-to-end self-test on a random localhost port and temp directory."""

    class PanelSelfTest(unittest.TestCase):
        def _http(self, base: str, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[int, str, Any]:
            data = json.dumps(payload).encode("utf-8") if payload is not None else None
            headers = {"Content-Type": "application/json"} if payload is not None else {}
            req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    text = resp.read().decode("utf-8", errors="replace")
                    ct = resp.headers.get("Content-Type", "")
                    obj = json.loads(text) if "application/json" in ct else None
                    return int(resp.getcode()), text, obj
            except urllib.error.HTTPError as exc:
                text = exc.read().decode("utf-8", errors="replace")
                try:
                    obj = json.loads(text)
                except Exception:
                    obj = None
                return int(exc.code), text, obj

        def test_panel_endpoints_isolated(self) -> None:
            fake_secret = "sk-SELF-TEST-SUPER-SECRET-NEVER-LEAK-987654"
            with tempfile.TemporaryDirectory() as tmp:
                tdir = Path(tmp)
                env_llm = tdir / ".env.llm"
                env_ds = tdir / ".env.deepseek"
                panel_cfg = tdir / "m20_panel_config.json"
                mem_file = tdir / "dsh_deck_memory.json"
                ref_file = tdir / "dsh_reflections.jsonl"
                out_file = tdir / "candidate.json"
                bak_dir = tdir / "backups"

                # Seed isolated reflection & memory files
                mem_file.write_text(
                    json.dumps({"version": 1, "decks": [{"id": "test_deck", "title": "测试卡组", "tips": ["旧规则1"]}], "default": {"id": "default", "title": "通用", "tips": []}}, ensure_ascii=False),
                    encoding="utf-8",
                )
                ref_file.write_text(
                    json.dumps(
                        {
                            "deck_key": "test_deck",
                            "deck_name": "测试卡组",
                            "result": "win",
                            "verified_combos": ["优先检索核心怪兽展开压制终场"],
                            "rules_gotchas": ["注意一回合一次名额限制"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                orig_mem_bytes = mem_file.read_bytes()

                # Spin up a dummy TCP server with accept loop to simulate an EXTERNAL :7911 lobby
                dummy_lobby = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                dummy_lobby.bind(("127.0.0.1", 0))
                dummy_lobby.listen(16)
                dummy_lobby.settimeout(0.2)
                dummy_port = int(dummy_lobby.getsockname()[1])
                dummy_stop = threading.Event()

                def _dummy_accept() -> None:
                    while not dummy_stop.is_set():
                        try:
                            c, _ = dummy_lobby.accept()
                            c.close()
                        except socket.timeout:
                            continue
                        except OSError:
                            break

                dummy_th = threading.Thread(target=_dummy_accept, daemon=True)
                dummy_th.start()

                paths = PanelPaths(
                    repo_root=REPO_ROOT,
                    env_llm=env_llm,
                    env_deepseek=env_ds,
                    panel_config=panel_cfg,
                    reflections=ref_file,
                    memory=mem_file,
                    candidate_out=out_file,
                    backup_dir=bak_dir,
                    mdpro3_deck_dir=None,
                    lobby_host="127.0.0.1",
                    lobby_port=dummy_port,
                )
                ctrl = PanelController(paths)
                srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ctrl))
                srv_port = int(srv.server_address[1])
                base = f"http://127.0.0.1:{srv_port}"
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    # 1. Home HTML contains all 6 module anchors
                    code, html, _ = self._http(base, "GET", "/")
                    self.assertEqual(code, 200)
                    for marker in ("mod-duel", "mod-llm", "mod-lobby", "mod-tunnel", "mod-mcp", "mod-memory"):
                        self.assertIn(marker, html, f"Missing UI module section: {marker}")

                    # 2. LLM config write/read & strict zero-leak check
                    code, raw_save, saved = self._http(
                        base,
                        "POST",
                        "/api/llm/config",
                        {
                            "base_url": "https://api.deepseek.com/v1",
                            "model": "deepseek-flash",
                            "api_key": fake_secret,
                        },
                    )
                    self.assertEqual(code, 200)
                    self.assertTrue(saved["has_key"])
                    self.assertNotIn(fake_secret, raw_save)
                    self.assertIn("****", saved["key_mask"])

                    # Re-saving with masked placeholder must preserve original key
                    code, raw_save2, saved2 = self._http(
                        base,
                        "POST",
                        "/api/llm/config",
                        {
                            "base_url": "https://cloud.infini-ai.com/maas/v1",
                            "model": "deepseek-flash",
                            "api_key": saved["key_mask"],
                        },
                    )
                    self.assertEqual(code, 200)
                    self.assertTrue(saved2["has_key"])
                    self.assertNotIn(fake_secret, raw_save2)
                    self.assertIn(fake_secret, env_llm.read_text(encoding="utf-8"))

                    code, raw_get, got = self._http(base, "GET", "/api/llm/config")
                    self.assertEqual(code, 200)
                    self.assertTrue(got["has_key"])
                    self.assertEqual(len(got["presets"]), 6)
                    self.assertNotIn(fake_secret, raw_get)

                    # 3. Decks listing
                    code, _, decks = self._http(base, "GET", "/api/decks")
                    self.assertEqual(code, 200)
                    self.assertTrue(decks["ok"])
                    self.assertIsInstance(decks["decks"], list)

                    # 4. Lobby status sees simulated external server & refuses force-kill
                    code, _, lobby = self._http(base, "GET", "/api/lobby/status")
                    self.assertEqual(code, 200)
                    self.assertEqual(lobby["state"], "external")
                    self.assertIn("外部托管", lobby["state_label"])

                    code, _, stop_resp = self._http(base, "POST", "/api/lobby/stop", {})
                    self.assertEqual(code, HTTPStatus.CONFLICT)
                    self.assertFalse(stop_resp["ok"])
                    self.assertTrue(stop_resp.get("blocked"))
                    # Confirm dummy lobby is still alive
                    alive, _, _ = _probe_tcp("127.0.0.1", dummy_port, timeout_sec=0.5)
                    self.assertTrue(alive)

                    # 5. DIY status
                    code, _, diy = self._http(base, "GET", "/api/diy/status")
                    self.assertEqual(code, 200)
                    self.assertTrue(diy["ok"])

                    # 6. Tunnel config write/read
                    code, _, tcfg = self._http(
                        base,
                        "POST",
                        "/api/tunnel/config",
                        {"remote_addr": "frp.example.com:12345", "room_pass": "abc", "frpc_command": ""},
                    )
                    self.assertEqual(code, 200)
                    self.assertEqual(tcfg["config"]["remote_addr"], "frp.example.com:12345")
                    self.assertTrue(panel_cfg.is_file())

                    # 7. MCP check & config
                    code, _, mcheck = self._http(base, "GET", "/api/mcp/check")
                    self.assertEqual(code, 200)
                    self.assertEqual(len(mcheck["items"]), 7)
                    code, _, mcfg = self._http(base, "GET", "/api/mcp/config")
                    self.assertEqual(code, 200)
                    self.assertIn("mcpServers", mcfg["config"])

                    # 8. Memory status & preview (--no-llm, isolated) must NOT mutate mem_file
                    code, _, mstat = self._http(base, "GET", "/api/memory/status")
                    self.assertEqual(code, 200)
                    self.assertEqual(mstat["reflections_count"], 1)

                    code, _, mprev = self._http(base, "POST", "/api/memory/preview", {"no_llm": True})
                    self.assertEqual(code, 200)
                    self.assertTrue(mprev["ok"])
                    self.assertFalse(mprev["applied"])
                    self.assertIn("优先检索核心怪兽展开压制终场", mprev["diff"])
                    self.assertEqual(mem_file.read_bytes(), orig_mem_bytes)

                    # 9. Apply without confirm must be rejected
                    code, _, mapp_rej = self._http(base, "POST", "/api/memory/apply", {"no_llm": True})
                    self.assertEqual(code, HTTPStatus.BAD_REQUEST)
                    self.assertFalse(mapp_rej["ok"])
                    self.assertEqual(mem_file.read_bytes(), orig_mem_bytes)

                    # 10. Browser candidates & already-running panel probe
                    cands = _find_app_browser_candidates()
                    self.assertTrue(len(cands) > 0)
                    self.assertTrue(_is_panel_already_running("127.0.0.1", srv_port))

                    # 11. Hot-control stdin delivery & reconnect sync from status.json
                    class _FakeStdin:
                        def __init__(self) -> None:
                            self.lines: List[str] = []

                        def write(self, s: str) -> int:
                            self.lines.append(s)
                            return len(s)

                        def flush(self) -> None:
                            pass

                    class _FakeProc:
                        def __init__(self) -> None:
                            self.pid = 99999
                            self.stdin = _FakeStdin()

                        def poll(self) -> None:
                            return None

                    st_sync = tdir / "bridge_status_sync.json"
                    st_sync.write_text(
                        json.dumps({"think_level": "smart", "llm_depth": "deep", "llm_route": "llm", "deck": str(mem_file)}),
                        encoding="utf-8",
                    )
                    fake_proc = _FakeProc()
                    ctrl._duel_params = {"deck": "random", "auto_random": False, "think_level": "smart", "depth": "deep", "route": "llm"}
                    ctrl._duel_params_updated_at = time.time() - 5.0
                    ctrl._duel_status_file = st_sync
                    ctrl._duel_proc = fake_proc  # type: ignore[assignment]
                    orig_is_running = ctrl._duel_is_running
                    ctrl._duel_is_running = lambda: True  # type: ignore[method-assign]
                    try:
                        # Newer status.json (in-room !depth/!think/!route) syncs into _duel_params
                        st_sync.write_text(
                            json.dumps({"think_level": "low", "llm_depth": "normal", "llm_route": "hybrid"}),
                            encoding="utf-8",
                        )
                        t_newer = time.time() - 1.0
                        os.utime(st_sync, (t_newer, t_newer))
                        synced = ctrl._sync_params_from_bridge_status()
                        self.assertEqual(synced["think_level"], "low")
                        self.assertEqual(synced["depth"], "normal")
                        self.assertEqual(synced["route"], "hybrid")
                        # Panel send_duel_command writes JSON directly to stdin and persists _duel_params
                        r_dp = ctrl.send_duel_command({"cmd": "set_depth", "value": "deep"})
                        self.assertTrue(r_dp["ok"] and r_dp["applied_live"])
                        self.assertEqual(json.loads(fake_proc.stdin.lines[-1]), {"cmd": "set_depth", "value": "deep"})
                        self.assertEqual(ctrl._duel_params["depth"], "deep")
                        r_th = ctrl.send_duel_command({"cmd": "set_think", "value": "off"})
                        self.assertTrue(r_th["ok"] and r_th["applied_live"])
                        self.assertEqual(json.loads(fake_proc.stdin.lines[-1]), {"cmd": "set_think", "value": "off"})
                        r_rt = ctrl.send_duel_command({"cmd": "set_route", "value": "llm"})
                        self.assertTrue(r_rt["ok"] and r_rt["applied_live"])
                        self.assertEqual(json.loads(fake_proc.stdin.lines[-1]), {"cmd": "set_route", "value": "llm"})
                        # Older status.json must NOT clobber newer panel changes
                        after = ctrl._sync_params_from_bridge_status()
                        self.assertEqual(after["depth"], "deep")
                        self.assertEqual(after["think_level"], "off")
                        self.assertEqual(after["route"], "llm")
                    finally:
                        ctrl._duel_is_running = orig_is_running  # type: ignore[method-assign]
                        ctrl._duel_proc = None
                        ctrl._duel_status_file = None

                    # 12. Windows Job Object kills bound child when guard closes
                    if os.name == "nt":
                        jg = _ProcessJobGuard()
                        self.assertTrue(jg.active)
                        child = subprocess.Popen(
                            [sys.executable, "-c", "import time; time.sleep(30)"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                        try:
                            self.assertTrue(jg.attach(child))
                            time.sleep(0.15)
                            self.assertIsNone(child.poll())
                            jg.close()
                            child.wait(timeout=3.0)
                            self.assertIsNotNone(child.poll())
                        finally:
                            jg.close()
                            if child.poll() is None:
                                child.kill()
                                child.wait(timeout=2.0)
                finally:
                    dummy_stop.set()
                    ctrl.shutdown()
                    srv.shutdown()
                    srv.server_close()
                    dummy_lobby.close()
                    dummy_th.join(timeout=1.0)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PanelSelfTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ygo-duel-ai M20 One-Stop AI Duel Control Panel")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 18788)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open browser window")
    parser.add_argument("--self-test", action="store_true", help="Run isolated self-tests")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    controller = PanelController(PanelPaths(repo_root=REPO_ROOT))
    atexit.register(controller.shutdown)
    _win_ctrl_cb = _install_win_console_close_handler(controller.shutdown)  # keep reference alive

    def _handle_sig(_signum: int, _frame: Any) -> None:
        controller.shutdown()
        raise SystemExit(0)

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_sig)
            except ValueError:
                pass

    port = int(args.port)
    display_host = "127.0.0.1" if args.host in ("", "0.0.0.0", "::") else args.host
    url = f"http://{display_host}:{port}"

    if _is_panel_already_running(args.host, port):
        print(f"[ygo-duel-panel] 检测到面板已在运行: {url}", flush=True)
        if not args.no_browser:
            _open_browser_window(url)
        return 0

    try:
        server = ThreadingHTTPServer((args.host, port), make_handler(controller))
    except OSError as exc:
        if getattr(exc, "winerror", None) == 10048 or exc.errno == 98:
            print(f"[ygo-duel-panel] 端口 {port} 已被占用，直接打开已有面板: {url}", flush=True)
            if not args.no_browser:
                _open_browser_window(url)
            return 0
        raise

    print(f"[ygo-duel-panel] 服务已就绪: {url}", flush=True)
    print("[ygo-duel-panel] 按 Ctrl+C 退出（仅停止面板托管子进程，不影响外部 :7911 或 SakuraFRP）。", flush=True)
    if not args.no_browser:
        def _launch_browser_bg() -> None:
            time.sleep(0.25)
            _open_browser_window(url)

        threading.Thread(target=_launch_browser_bg, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        controller.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
