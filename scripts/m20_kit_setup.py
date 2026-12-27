#!/usr/bin/env python3
"""M20 Dual-Mode LLM & MCP Kit Checker and MCP Config Generator.

Pure Python standard library tool (zero third-party dependencies).

Security guarantee:
  This tool NEVER reads, parses, prints, copies, or modifies the contents of
  `.env.llm` or `.env.deepseek`. For env files it only inspects file existence
  and byte size (> 0) via filesystem metadata (`stat`).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
MIN_PYTHON = (3, 10)
DEFAULT_LOBBY_HOST = "127.0.0.1"
DEFAULT_LOBBY_PORT = 7911
DEFAULT_LOBBY_TIMEOUT_SEC = 0.5


@dataclass
class CheckResult:
    name: str
    status: str  # "OK" | "WARN" | "MISSING"
    detail: str
    hint: str = ""


def _resolve_python_executable(repo_root: Path) -> Path:
    """Prefer repository .venv interpreter; fall back to sys.executable."""
    candidates = [
        repo_root / ".venv" / "Scripts" / "python.exe",
        repo_root / ".venv" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return Path(sys.executable).resolve()


def _probe_tcp_port(host: str, port: int, timeout_sec: float = DEFAULT_LOBBY_TIMEOUT_SEC) -> Tuple[bool, str]:
    """Perform a lightweight TCP connect probe without sending any game traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout_sec)
    try:
        sock.connect((host, port))
        return True, f"{host}:{port} reachable"
    except OSError as exc:
        return False, f"{host}:{port} unreachable ({exc.__class__.__name__})"
    finally:
        sock.close()


def _stat_env_file(path: Path) -> Tuple[bool, bool, int]:
    """Return (exists, non_empty, size_bytes) without ever opening the file."""
    if not path.is_file():
        return False, False, 0
    size = path.stat().st_size
    return True, size > 0, size


def _count_ydk_files(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for entry in directory.iterdir() if entry.is_file() and entry.suffix.lower() == ".ydk")


def run_env_checks(
    repo_root: Optional[Path] = None,
    *,
    host: str = DEFAULT_LOBBY_HOST,
    port: int = DEFAULT_LOBBY_PORT,
    timeout_sec: float = DEFAULT_LOBBY_TIMEOUT_SEC,
    environ: Optional[Dict[str, str]] = None,
) -> List[CheckResult]:
    """Run all M20 kit health checks without reading any secret values."""
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    env_map = os.environ if environ is None else environ
    results: List[CheckResult] = []

    # 1. Python version & interpreter path
    py_ver = sys.version_info[:3]
    py_ver_str = f"{py_ver[0]}.{py_ver[1]}.{py_ver[2]}"
    py_exe = str(Path(sys.executable).resolve())
    if (py_ver[0], py_ver[1]) >= MIN_PYTHON:
        results.append(
            CheckResult(
                name="Python",
                status="OK",
                detail=f"{py_ver_str} ({py_exe})",
            )
        )
    else:
        results.append(
            CheckResult(
                name="Python",
                status="MISSING",
                detail=f"{py_ver_str} < {MIN_PYTHON[0]}.{MIN_PYTHON[1]} ({py_exe})",
                hint="请安装 Python 3.10+ 并重建 .venv。",
            )
        )

    # 2. .env.llm / .env.deepseek existence & non-empty check (metadata only, NO reading!)
    llm_exists, llm_nonempty, llm_size = _stat_env_file(root / ".env.llm")
    ds_exists, ds_nonempty, ds_size = _stat_env_file(root / ".env.deepseek")
    has_env_var = any(bool((env_map.get(k) or "").strip()) for k in ("LLM_API_KEY", "DEEPSEEK_API_KEY"))

    env_parts: List[str] = []
    if llm_exists:
        env_parts.append(f".env.llm=present({'non-empty' if llm_nonempty else 'empty'}, {llm_size}B)")
    else:
        env_parts.append(".env.llm=absent")
    if ds_exists:
        env_parts.append(f".env.deepseek=present({'non-empty' if ds_nonempty else 'empty'}, {ds_size}B)")
    else:
        env_parts.append(".env.deepseek=absent")
    if has_env_var:
        env_parts.append("env_var=set(redacted)")

    if llm_nonempty or ds_nonempty or has_env_var:
        results.append(
            CheckResult(
                name="LLM Env File",
                status="OK",
                detail="; ".join(env_parts),
            )
        )
    else:
        results.append(
            CheckResult(
                name="LLM Env File",
                status="WARN",
                detail="; ".join(env_parts),
                hint="模式 A：复制 .env.llm.example 为 .env.llm 并填入密钥；模式 B（MCP 接管）可忽略。",
            )
        )

    # 3. C++ headless_harness binary (prefer build_m20, fall back to build_m19 / build)
    harness_candidates = [
        ("build_m20/headless_harness.exe", "primary (supports 1-Ply + 20-step shadow lookahead)"),
        ("build_m19/headless_harness.exe", "fallback (legacy lookahead)"),
        ("build/headless_harness.exe", "fallback (legacy build)"),
    ]
    found_harness: Optional[Tuple[str, str]] = None
    for rel, desc in harness_candidates:
        if (root / rel).is_file():
            found_harness = (rel, desc)
            break

    if found_harness is not None:
        rel, desc = found_harness
        status = "OK" if rel.startswith("build_m20/") else "WARN"
        hint = "" if status == "OK" else "建议编译 build_m20/headless_harness.exe 以启用完整 1-Ply + 20 步展开前瞻。"
        results.append(CheckResult(name="Harness Binary", status=status, detail=f"{rel} ({desc})", hint=hint))
    else:
        results.append(
            CheckResult(
                name="Harness Binary",
                status="MISSING",
                detail="build_m20 / build_m19 / build headless_harness.exe not found",
                hint="请按 README_LLM_MCP.md 使用 CMake 编译 build_m20/headless_harness.exe。",
            )
        )

    # 4. Optional fallback ONNX model
    onnx_candidates = [
        "data/selfplay/m19_text_v2/models/lobby_m19.onnx",
        "data/selfplay/m19_text_v2/models/champion.onnx",
        "data/selfplay/m11_local/models/champion.onnx",
    ]
    found_onnx = next((rel for rel in onnx_candidates if (root / rel).is_file()), None)
    if found_onnx is not None:
        status = "OK" if found_onnx.endswith("lobby_m19.onnx") else "WARN"
        hint = "" if status == "OK" else "当前使用回退 ONNX 模型（可选）。"
        results.append(CheckResult(name="Fallback ONNX", status=status, detail=f"{found_onnx} (optional)", hint=hint))
    else:
        results.append(
            CheckResult(
                name="Fallback ONNX",
                status="WARN",
                detail="optional fallback model not found",
                hint="可选：纯 LLM / MCP 模式下非必需；hybrid 路由或降级兜底时需要。",
            )
        )

    # 5. Card database (prefer merged_cards.cdb for DIY support, fall back to assets/cards.cdb)
    merged_cdb = root / "data/cache/expansions/merged_cards.cdb"
    base_cdb = root / "assets/cards.cdb"
    if merged_cdb.is_file():
        size_mb = merged_cdb.stat().st_size / (1024 * 1024)
        results.append(
            CheckResult(
                name="Card DB (CDB)",
                status="OK",
                detail=f"data/cache/expansions/merged_cards.cdb ({size_mb:.1f} MB, DIY-enabled)",
            )
        )
    elif base_cdb.is_file():
        size_mb = base_cdb.stat().st_size / (1024 * 1024)
        results.append(
            CheckResult(
                name="Card DB (CDB)",
                status="WARN",
                detail=f"assets/cards.cdb ({size_mb:.1f} MB, base only)",
                hint="如需 DIY 扩展卡文支持，请先同步生成 data/cache/expansions/merged_cards.cdb。",
            )
        )
    else:
        results.append(
            CheckResult(
                name="Card DB (CDB)",
                status="MISSING",
                detail="neither data/cache/expansions/merged_cards.cdb nor assets/cards.cdb found",
                hint="请放置官方 cards.cdb 至 assets/cards.cdb 或运行扩展同步脚本。",
            )
        )

    # 6. Available decks
    root_decks = _count_ydk_files(root / "assets/decks")
    pool_decks = _count_ydk_files(root / "assets/decks/pool")
    total_decks = root_decks + pool_decks
    if total_decks > 0:
        results.append(
            CheckResult(
                name="Decks (.ydk)",
                status="OK",
                detail=f"{total_decks} total (assets/decks={root_decks}, pool={pool_decks})",
            )
        )
    else:
        results.append(
            CheckResult(
                name="Decks (.ydk)",
                status="WARN",
                detail="0 .ydk decks found under assets/decks/ or assets/decks/pool/",
                hint="请在 assets/decks/ 或 assets/decks/pool/ 放入至少 1 套 .ydk 卡组。",
            )
        )

    # 7. Local lobby TCP probe (timeout 0.5s)
    lobby_up, lobby_detail = _probe_tcp_port(host, port, timeout_sec=timeout_sec)
    if lobby_up:
        results.append(CheckResult(name="Lobby Port", status="OK", detail=lobby_detail))
    else:
        results.append(
            CheckResult(
                name="Lobby Port",
                status="WARN",
                detail=lobby_detail,
                hint=f"开打前请先启动监听 {host}:{port} 的大厅服务端（如 headless_harness.exe 或 MDPro3 本地房）。",
            )
        )

    return results


def format_check_table(results: List[CheckResult], repo_root: Path) -> str:
    """Format health check results as an aligned OK / WARN / MISSING table."""
    lines: List[str] = [
        f"=== ygo-duel-ai M20 Kit Check ({repo_root.resolve()}) ===",
        "",
        f"{'STATUS':<8} {'ITEM':<16} DETAIL",
        f"{'-' * 8} {'-' * 16} {'-' * 54}",
    ]
    hints: List[str] = []
    ok_count = 0
    warn_count = 0
    miss_count = 0

    for item in results:
        if item.status == "OK":
            ok_count += 1
        elif item.status == "WARN":
            warn_count += 1
        else:
            miss_count += 1
        lines.append(f"{item.status:<8} {item.name:<16} {item.detail}")
        if item.hint:
            hints.append(f"  - [{item.status}] {item.name}: {item.hint}")

    lines.append("")
    lines.append(f"Summary: OK={ok_count}, WARN={warn_count}, MISSING={miss_count}")
    if hints:
        lines.append("")
        lines.append("Fix Hints:")
        lines.extend(hints)
    return "\n".join(lines)


def build_mcp_config(repo_root: Optional[Path] = None) -> Dict[str, object]:
    """Generate standard mcpServers JSON snippet for Antigravity / Gemini CLI / Claude / Cursor."""
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    python_exe = _resolve_python_executable(root)
    mcp_script = (root / "scripts" / "mcp_diplomat_server.py").resolve()
    return {
        "mcpServers": {
            "ygo-duel-ai": {
                "command": str(python_exe),
                "args": [str(mcp_script)],
                "env": {
                    "PYTHONUTF8": "1",
                    "PYTHONUNBUFFERED": "1",
                },
            }
        }
    }


def _run_self_test() -> int:
    """Isolated self-tests verifying redaction and valid MCP JSON generation."""

    class KitSetupTest(unittest.TestCase):
        def test_check_never_leaks_secret_values(self) -> None:
            fake_file_secret = "sk-THIS-FAKE-SECRET-MUST-NEVER-APPEAR-IN-OUTPUT-9999"
            fake_env_secret = "sk-ANOTHER-FAKE-ENV-SECRET-MUST-NOT-LEAK-8888"
            with tempfile.TemporaryDirectory() as tmp:
                tmp_root = Path(tmp)
                (tmp_root / ".env.llm").write_text(
                    f"LLM_API_KEY={fake_file_secret}\nLLM_BASE_URL=https://example.invalid/v1\n",
                    encoding="utf-8",
                )
                (tmp_root / "assets" / "decks").mkdir(parents=True)
                (tmp_root / "assets" / "decks" / "sample.ydk").write_text("#main\n", encoding="utf-8")
                (tmp_root / "assets" / "cards.cdb").write_bytes(b"\x00" * 64)
                (tmp_root / "build_m20").mkdir(parents=True)
                (tmp_root / "build_m20" / "headless_harness.exe").write_bytes(b"")

                results = run_env_checks(
                    tmp_root,
                    host="127.0.0.1",
                    port=1,  # reserved/unreachable port for quick probe
                    timeout_sec=0.1,
                    environ={"LLM_API_KEY": fake_env_secret},
                )
                rendered = format_check_table(results, tmp_root)
                self.assertNotIn(fake_file_secret, rendered)
                self.assertNotIn(fake_env_secret, rendered)
                self.assertIn("OK", rendered)
                self.assertIn("non-empty", rendered)
                self.assertIn("env_var=set(redacted)", rendered)

        def test_print_mcp_config_valid_json(self) -> None:
            cfg = build_mcp_config(DEFAULT_REPO_ROOT)
            serialized = json.dumps(cfg, ensure_ascii=False, indent=2)
            parsed = json.loads(serialized)
            self.assertIn("mcpServers", parsed)
            self.assertIn("ygo-duel-ai", parsed["mcpServers"])
            entry = parsed["mcpServers"]["ygo-duel-ai"]
            self.assertIsInstance(entry["command"], str)
            self.assertTrue(len(entry["command"]) > 0)
            self.assertIsInstance(entry["args"], list)
            self.assertEqual(len(entry["args"]), 1)
            self.assertTrue(entry["args"][0].endswith("mcp_diplomat_server.py"))
            self.assertEqual(entry["env"]["PYTHONUTF8"], "1")

        def test_cli_modes_emit_clean_output(self) -> None:
            buf_cfg = io.StringIO()
            with redirect_stdout(buf_cfg):
                code = main(["--print-mcp-config"])
            self.assertEqual(code, 0)
            parsed = json.loads(buf_cfg.getvalue())
            self.assertIn("ygo-duel-ai", parsed["mcpServers"])

            buf_chk = io.StringIO()
            with redirect_stdout(buf_chk):
                chk_code = main(["--check"])
            self.assertIn(chk_code, (0, 1))
            out = buf_chk.getvalue()
            self.assertIn("STATUS", out)
            self.assertIn("Summary:", out)
            self.assertNotIn("sk-", out)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(KitSetupTest)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="ygo-duel-ai M20 Dual-Mode Kit Checker & MCP Config Generator (stdlib only)"
    )
    parser.add_argument("--check", action="store_true", help="Run read-only environment health check (no secrets read)")
    parser.add_argument(
        "--print-mcp-config",
        action="store_true",
        help="Print ready-to-paste mcpServers JSON for Antigravity / Gemini CLI / Claude Desktop / Cursor",
    )
    parser.add_argument("--host", default=DEFAULT_LOBBY_HOST, help="Lobby host for TCP probe (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_LOBBY_PORT, help="Lobby port for TCP probe (default: 7911)")
    parser.add_argument(
        "--repo-root",
        default="",
        help="Override repository root path (defaults to parent of scripts/)",
    )
    parser.add_argument("--self-test", action="store_true", help="Run isolated self-tests")

    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if not args.check and not args.print_mcp_config:
        parser.print_help()
        return 0

    root = Path(args.repo_root).resolve() if args.repo_root else DEFAULT_REPO_ROOT

    if args.print_mcp_config:
        cfg = build_mcp_config(root)
        print(json.dumps(cfg, ensure_ascii=False, indent=2))

    if args.check:
        if args.print_mcp_config:
            print()
        results = run_env_checks(root, host=args.host, port=args.port)
        print(format_check_table(results, root))
        has_missing = any(r.status == "MISSING" for r in results)
        return 1 if has_missing else 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
