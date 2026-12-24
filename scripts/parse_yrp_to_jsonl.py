#!/usr/bin/env python3
"""Plug-and-play YGOPro .yrp replay parser -> BC JSONL pipeline (stdlib only).

Parses the standard YGOPro .yrp container:
  - 32-byte ReplayHeader: <IIIIII8s>:
      id       uint32 (0x31707279 'yrp1')
      version  uint32
      flag     uint32 (bit 0x1 = REPLAY_COMPRESSED, 0x2 = REPLAY_TAG, ...)
      seed     uint32
      datasize uint32 (uncompressed payload length)
      hash     uint32
      props    8 bytes (LZMA properties: lc/lp/pb + dict_size + 3 reserved bytes)
  - Payload: raw LZMA1 stream (when flag & 0x1) or uncompressed bytes.
  - Inside payload:
      host name (UTF-16LE, 40 bytes)
      client name (UTF-16LE, 40 bytes)
      [if TAG: 2 more UTF-16LE 40-byte names]
      start_lp (uint32), start_hand (uint32), draw_count (uint32), opt (uint32)
      for each player:
        main_count (uint32), main_codes[main_count] (uint32)
        extra_count (uint32), extra_codes[extra_count] (uint32)
      remaining bytes: encoded response stream ([len:u8][payload:len bytes]...)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

YRP_MAGIC = 0x31707279  # 'yrp1' little-endian
REPLAY_COMPRESSED = 0x1
REPLAY_TAG = 0x2
HEADER_FMT = "<IIIIII8s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 32 bytes


def _read_u32(buf: bytes, off: int) -> Tuple[int, int]:
    if off + 4 > len(buf):
        raise ValueError(f"Unexpected EOF reading uint32 at offset {off}/{len(buf)}")
    return struct.unpack_from("<I", buf, off)[0], off + 4


def _read_name_utf16(buf: bytes, off: int, byte_len: int = 40) -> Tuple[str, int]:
    if off + byte_len > len(buf):
        raise ValueError(f"Unexpected EOF reading player name at offset {off}/{len(buf)}")
    raw = buf[off : off + byte_len]
    text = raw.decode("utf-16-le", errors="replace").split("\x00", 1)[0]
    return text, off + byte_len


def _decompress_yrp_payload(payload: bytes, props: bytes, datasize: int) -> bytes:
    """Decompress raw LZMA1 stream using the 5-byte props prefix from YRP header."""
    if len(props) < 5:
        raise ValueError("Invalid YRP LZMA props (< 5 bytes)")
    # Standard LZMA-alone container header: 5-byte props + 8-byte little-endian uncompressed size
    lzma_header = props[:5] + struct.pack("<Q", int(datasize))
    data = lzma.decompress(lzma_header + payload, format=lzma.FORMAT_ALONE)
    if datasize > 0 and len(data) != datasize:
        raise ValueError(f"Decompressed size mismatch: got {len(data)}, expected {datasize}")
    return data


def _parse_response_stream(buf: bytes, off: int) -> List[bytes]:
    responses: List[bytes] = []
    n = len(buf)
    while off < n:
        rlen = buf[off]
        off += 1
        if rlen == 0:
            continue
        if off + rlen > n:
            # Truncated tail packet in some replays: stop cleanly
            break
        responses.append(buf[off : off + rlen])
        off += rlen
    return responses


def parse_yrp_bytes(raw: bytes, source_name: str = "<memory>") -> Dict:
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"YRP too short: {len(raw)} < {HEADER_SIZE}")
    magic, version, flag, seed, datasize, rhash, props = struct.unpack_from(HEADER_FMT, raw, 0)
    if magic != YRP_MAGIC:
        raise ValueError(f"Invalid YRP magic 0x{magic:08x} (expected 0x{YRP_MAGIC:08x})")

    compressed = bool(flag & REPLAY_COMPRESSED)
    is_tag = bool(flag & REPLAY_TAG)
    body = raw[HEADER_SIZE:]
    if compressed:
        payload = _decompress_yrp_payload(body, props, datasize)
    else:
        payload = body

    off = 0
    num_players = 4 if is_tag else 2
    players: List[str] = []
    for _ in range(num_players):
        name, off = _read_name_utf16(payload, off, 40)
        players.append(name)

    start_lp, off = _read_u32(payload, off)
    start_hand, off = _read_u32(payload, off)
    draw_count, off = _read_u32(payload, off)
    opt, off = _read_u32(payload, off)

    decks: List[Dict[str, List[int]]] = []
    for _ in range(num_players):
        main_cnt, off = _read_u32(payload, off)
        if main_cnt > 200:
            raise ValueError(f"Unreasonable main deck size: {main_cnt}")
        main_codes = list(struct.unpack_from(f"<{main_cnt}I", payload, off))
        off += 4 * main_cnt

        extra_cnt, off = _read_u32(payload, off)
        if extra_cnt > 100:
            raise ValueError(f"Unreasonable extra deck size: {extra_cnt}")
        extra_codes = list(struct.unpack_from(f"<{extra_cnt}I", payload, off))
        off += 4 * extra_cnt

        decks.append({"main": main_codes, "extra": extra_codes})

    responses = _parse_response_stream(payload, off)
    match_id_int = int(hashlib.sha256(f"{source_name}:{seed}:{rhash}".encode("utf-8")).hexdigest()[:16], 16)

    return {
        "source": source_name,
        "match_id": match_id_int,
        "version": version,
        "flag": flag,
        "compressed": compressed,
        "is_tag": is_tag,
        "seed": seed,
        "hash": rhash,
        "start_lp": start_lp,
        "start_hand": start_hand,
        "draw_count": draw_count,
        "opt": opt,
        "players": players,
        "decks": decks,
        "num_responses": len(responses),
        "responses_hex": [r.hex() for r in responses],
    }


def _to_bc_jsonl_skeleton(parsed: Dict) -> List[Dict]:
    """Convert parsed replay metadata & response stream into BC JSONL skeleton rows.

    Full tensorized features (global[48], entities[*,48], actions[*,32], history[*,24])
    are populated when replayed through headless_harness.
    """
    rows: List[Dict] = []
    for step, rhex in enumerate(parsed["responses_hex"]):
        rows.append(
            {
                "format": "yrp_bc_skeleton_v1",
                "source": parsed["source"],
                "match_id": parsed["match_id"],
                "seed": parsed["seed"],
                "step": step,
                "total_steps": parsed["num_responses"],
                "response_hex": rhex,
                "decks_sizes": [
                    {"main": len(d["main"]), "extra": len(d["extra"])}
                    for d in parsed["decks"]
                ],
            }
        )
    return rows


def build_synthetic_yrp(
    seed: int = 20261299,
    host_name: str = "TeacherHost",
    client_name: str = "MetaClient",
    deck0_main: List[int] | None = None,
    deck1_main: List[int] | None = None,
    responses: List[bytes] | None = None,
) -> bytes:
    """Construct a valid compressed YGOPro .yrp byte stream in memory for self-testing."""
    d0 = deck0_main if deck0_main is not None else [14558127, 23434538, 10045474, 89631139]
    d1 = deck1_main if deck1_main is not None else [46986414, 74677422, 14558127, 59438930]
    extra0 = [65741786]
    extra1 = [42015635]
    resps = responses if responses is not None else [b"\x01\x00\x00\x00", b"\x00\x00\x00\x00", b"\x02\x00"]

    def _pack_name(s: str) -> bytes:
        b = s.encode("utf-16-le")[:38]
        return b + b"\x00" * (40 - len(b))

    parts: List[bytes] = [
        _pack_name(host_name),
        _pack_name(client_name),
        struct.pack("<IIII", 8000, 5, 1, 0x5 << 16),
    ]
    for main, extra in ((d0, extra0), (d1, extra1)):
        parts.append(struct.pack("<I", len(main)))
        parts.append(struct.pack(f"<{len(main)}I", *main))
        parts.append(struct.pack("<I", len(extra)))
        parts.append(struct.pack(f"<{len(extra)}I", *extra))
    for resp in resps:
        parts.append(struct.pack("<B", len(resp)) + resp)
    payload = b"".join(parts)

    alone_blob = lzma.compress(payload, format=lzma.FORMAT_ALONE)
    props_5 = alone_blob[:5]
    lzma_body = alone_blob[13:]  # strip 5-byte props + 8-byte uncompressed size
    props_8 = props_5 + b"\x00\x00\x00"

    rhash = int(hashlib.md5(payload).hexdigest()[:8], 16)
    header = struct.pack(
        HEADER_FMT,
        YRP_MAGIC,
        0x1360,
        REPLAY_COMPRESSED,
        seed,
        len(payload),
        rhash,
        props_8,
    )
    return header + lzma_body


def run_self_test() -> int:
    raw = build_synthetic_yrp()
    parsed = parse_yrp_bytes(raw, source_name="synthetic_self_test.yrp")
    assert parsed["compressed"] is True, "expected compressed=True"
    assert parsed["seed"] == 20261299, f"seed mismatch: {parsed['seed']}"
    assert parsed["players"] == ["TeacherHost", "MetaClient"], f"players mismatch: {parsed['players']}"
    assert parsed["start_lp"] == 8000
    assert parsed["decks"][0]["main"] == [14558127, 23434538, 10045474, 89631139]
    assert parsed["decks"][1]["main"] == [46986414, 74677422, 14558127, 59438930]
    assert parsed["num_responses"] == 3, f"expected 3 responses, got {parsed['num_responses']}"
    rows = _to_bc_jsonl_skeleton(parsed)
    assert len(rows) == 3 and rows[0]["format"] == "yrp_bc_skeleton_v1"
    report = {
        "self_test": "PASS",
        "compressed_bytes": len(raw),
        "seed": parsed["seed"],
        "players": parsed["players"],
        "deck_sizes": [(len(d["main"]), len(d["extra"])) for d in parsed["decks"]],
        "num_responses": parsed["num_responses"],
        "jsonl_rows": len(rows),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse YGOPro .yrp replays into BC JSONL skeletons.")
    parser.add_argument("--input", type=str, default="", help="Single .yrp file path")
    parser.add_argument("--dir", type=str, default="", help="Directory of .yrp files")
    parser.add_argument("--out", type=str, default="", help="Output JSONL path")
    parser.add_argument("--report", type=str, default="", help="Optional JSON summary report path")
    parser.add_argument("--self-test", action="store_true", help="Run in-memory synthetic .yrp self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    files: List[Path] = []
    if args.input:
        files.append(Path(args.input))
    if args.dir:
        d = Path(args.dir)
        if not d.exists():
            raise FileNotFoundError(f"Replay dir not found: {d}")
        files.extend(sorted(d.glob("*.yrp")))
    if not files:
        parser.error("Provide --input, --dir, or --self-test.")

    all_rows: List[Dict] = []
    summaries: List[Dict] = []
    for fp in files:
        parsed = parse_yrp_bytes(fp.read_bytes(), source_name=fp.name)
        rows = _to_bc_jsonl_skeleton(parsed)
        all_rows.extend(rows)
        summaries.append(
            {
                "file": str(fp),
                "seed": parsed["seed"],
                "players": parsed["players"],
                "deck_sizes": [{"main": len(d["main"]), "extra": len(d["extra"])} for d in parsed["decks"]],
                "num_responses": parsed["num_responses"],
            }
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {"files_parsed": len(summaries), "total_rows": len(all_rows), "replays": summaries}
    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
