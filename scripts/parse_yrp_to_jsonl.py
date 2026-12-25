#!/usr/bin/env python3
"""Plug-and-play YGOPro .yrp / .yrp2 / MDPro3 .yrp3d replay parser -> BC JSONL pipeline (stdlib only).

Supported containers (auto-detected by binary magic / framing):
  1. yrp1 (0x31707279 'yrp1'): 32-byte ReplayHeader <IIIIII8s> + raw LZMA1/uncompressed payload.
  2. yrp2 (0x32707279 'yrp2'): 80-byte ExtendedReplayHeader (legacy 64-byte fallback supported)
     containing 8x uint32 seed_sequence + header_version + 3 values + raw LZMA1/uncompressed payload.
  3. yrp3d (MDPro3 / YGOPro2 3D replay stream): sequential binary Package records
     [func: uint8][length: uint32 LE][payload: length bytes], carrying:
       - 0x04 MSG_START       : player_type, duel_rule, lp0, lp1, deck0, extra0, deck1, extra1
       - 0xEB sibylName (604B): 6 x 100B UTF-16LE name slots + uint32 rule/version tail
       - 0x05 MSG_WIN (2B)    : winner_player, win_reason
       - 0x03 MSG_WAITING     : opponent turn/response wait marker
       - 0x0A..0x8F MSG_*     : live FoW-filtered YGOPro GameMessage stream
       - 0xE7 Replay          : embedded standard yrp1 or yrp2 binary blob (players, decks, seeds, responses)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

YRP_MAGIC = 0x31707279  # 'yrp1' little-endian (backward-compat alias)
YRP1_MAGIC = 0x31707279  # 'yrp1' little-endian
YRP2_MAGIC = 0x32707279  # 'yrp2' little-endian
REPLAY_COMPRESSED = 0x1
REPLAY_TAG = 0x2
REPLAY_UNIFORM = 0x10
HEADER_FMT = "<IIIIII8s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 32 bytes
YRP2_SEED_SEQ_FMT = "<8I"
YRP2_SEED_SEQ_SIZE = struct.calcsize(YRP2_SEED_SEQ_FMT)  # 32 bytes
YRP2_HEADER_64_SIZE = HEADER_SIZE + YRP2_SEED_SEQ_SIZE  # 64 bytes
YRP2_EXT_TAIL_FMT = "<4I"
YRP2_EXT_HEADER_SIZE = YRP2_HEADER_64_SIZE + struct.calcsize(YRP2_EXT_TAIL_FMT)  # 80 bytes

# MDPro3 / YGOPro2 .yrp3d packet IDs
YRP3D_MSG_RETRY = 0x01
YRP3D_MSG_WAITING = 0x03
YRP3D_MSG_START = 0x04
YRP3D_MSG_WIN = 0x05
YRP3D_MSG_NEW_TURN = 0x28
YRP3D_MSG_NEW_PHASE = 0x29
YRP3D_MSG_DRAW = 0x5A
YRP3D_MSG_SELECT_IDLECMD = 0x0B
YRP3D_MSG_REPLAY = 0xE7  # 231: embedded yrp1 / yrp2 blob
YRP3D_MSG_SIBYL_NAME = 0xEB  # 235: 6 x 100B UTF-16LE names + 4B version/rule

YRP3D_DECISION_MSGS = frozenset(
    {
        10,  # MSG_SELECT_BATTLECMD
        11,  # MSG_SELECT_IDLECMD
        12,  # MSG_SELECT_EFFECTYN
        13,  # MSG_SELECT_YESNO
        14,  # MSG_SELECT_OPTION
        15,  # MSG_SELECT_CARD
        16,  # MSG_SELECT_CHAIN
        18,  # MSG_SELECT_PLACE
        19,  # MSG_SELECT_POSITION
        20,  # MSG_SELECT_TRIBUTE
        22,  # MSG_SELECT_COUNTER
        23,  # MSG_SELECT_SUM
        24,  # MSG_SELECT_DISFIELD
        25,  # MSG_SORT_CARD
        26,  # MSG_SELECT_UNSELECT_CARD
        132,  # MSG_ROCK_PAPER_SCISSORS
        140,  # MSG_ANNOUNCE_RACE
        141,  # MSG_ANNOUNCE_ATTRIB
        142,  # MSG_ANNOUNCE_CARD
        143,  # MSG_ANNOUNCE_NUMBER
    }
)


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


def iter_yrp3d_packets(raw: bytes) -> Tuple[List[Tuple[int, bytes]], int, bool]:
    """Decode a MDPro3/YGOPro2 .yrp3d binary Package stream.

    Each packet is encoded as: [func: uint8][length: uint32 LE][payload: length bytes].
    Returns (packets, consumed_bytes, truncated).
    """
    n = len(raw)
    off = 0
    packets: List[Tuple[int, bytes]] = []
    truncated = False
    while off < n:
        if off + 5 > n:
            truncated = True
            break
        func = raw[off]
        plen = struct.unpack_from("<I", raw, off + 1)[0]
        if off + 5 + plen > n:
            truncated = True
            break
        payload = raw[off + 5 : off + 5 + plen]
        packets.append((func, payload))
        off += 5 + plen
    return packets, off, truncated


def is_yrp3d_bytes(raw: bytes) -> bool:
    """Heuristically validate whether raw bytes form a MDPro3 .yrp3d packet stream."""
    if len(raw) < 5:
        return False
    magic4 = struct.unpack_from("<I", raw, 0)[0]
    if magic4 in (YRP1_MAGIC, YRP2_MAGIC):
        return False
    first_func = raw[0]
    first_len = struct.unpack_from("<I", raw, 1)[0]
    if 5 + first_len > len(raw):
        return False
    if first_func == YRP3D_MSG_START:
        if first_len < 17 or first_len > 64:
            return False
    elif first_func == YRP3D_MSG_SIBYL_NAME:
        if first_len < 600 or first_len > 4096:
            return False
    elif first_func == YRP3D_MSG_REPLAY:
        if first_len < HEADER_SIZE:
            return False
        emb_magic = struct.unpack_from("<I", raw, 5)[0]
        if emb_magic not in (YRP1_MAGIC, YRP2_MAGIC):
            return False
    else:
        return False

    packets, consumed, truncated = iter_yrp3d_packets(raw)
    if not packets:
        return False
    # Require clean framing across the stream (or at least 2 valid packets with >=90% consumption)
    if not truncated and consumed == len(raw):
        return True
    return len(packets) >= 2 and consumed >= int(len(raw) * 0.90)


def _parse_yrp3d_sibyl_name(payload: bytes) -> Tuple[List[str], Optional[int]]:
    """Parse MDPro3 0xEB (sibylName) 604-byte payload: 6 x 100B UTF-16LE names + uint32 tail."""
    names: List[str] = []
    limit = min(len(payload), 600)
    for slot_off in range(0, limit, 100):
        if slot_off + 100 > limit:
            break
        raw_slot = payload[slot_off : slot_off + 100]
        text = raw_slot.decode("utf-16-le", errors="replace").split("\x00", 1)[0]
        names.append(text)
    tail: Optional[int] = None
    if len(payload) >= 604:
        tail = int(struct.unpack_from("<I", payload, 600)[0])
    return names, tail


def _parse_yrp3d_msg_start(payload: bytes) -> Dict[str, Any]:
    """Parse 0x04 MSG_START payload (18 bytes)."""
    if len(payload) < 17:
        return {}
    ptype = payload[0]
    duel_rule = payload[1]
    lp0, lp1 = struct.unpack_from("<ii", payload, 2)
    d0, e0, d1, e1 = struct.unpack_from("<HHHH", payload, 10) if len(payload) >= 18 else (0, 0, 0, 0)
    return {
        "player_type": int(ptype),
        "perspective_player": int(ptype & 1),
        "is_observer": bool((ptype & 0xF0) != 0),
        "duel_rule": int(duel_rule),
        "start_lp_pair": [int(lp0), int(lp1)],
        "start_deck_counts": [int(d0), int(d1)],
        "start_extra_counts": [int(e0), int(e1)],
    }


def parse_yrp3d_bytes(raw: bytes, source_name: str = "<memory>") -> Dict[str, Any]:
    """Parse a MDPro3 / YGOPro2 .yrp3d replay packet stream into a unified replay dict.

    When an embedded 0xE7 (yrp1/yrp2) packet is present (standard for MDPro3 replays),
    its players/decks/seeds/responses are extracted and promoted to top-level fields
    so the returned object is directly compatible with `--analyze-yrp-json` and BC pipelines.
    """
    packets, consumed, truncated = iter_yrp3d_packets(raw)
    if not packets:
        raise ValueError(f"Invalid or empty .yrp3d stream ({source_name})")

    start_info: Dict[str, Any] = {}
    sibyl_names: List[str] = []
    sibyl_version: Optional[int] = None
    win_events: List[Dict[str, int]] = []
    embedded_blobs: List[Tuple[int, bytes]] = []
    decision_packets = 0
    waiting_packets = 0
    retry_packets = 0
    msg_counts: Dict[int, int] = {}

    for idx, (func, payload) in enumerate(packets):
        msg_counts[func] = msg_counts.get(func, 0) + 1
        if func == YRP3D_MSG_START and not start_info:
            start_info = _parse_yrp3d_msg_start(payload)
        elif func == YRP3D_MSG_SIBYL_NAME and not sibyl_names:
            sibyl_names, sibyl_version = _parse_yrp3d_sibyl_name(payload)
        elif func == YRP3D_MSG_WIN and len(payload) >= 2:
            win_events.append(
                {
                    "packet_index": idx,
                    "winner": int(payload[0]),
                    "reason": int(payload[1]),
                }
            )
        elif func == YRP3D_MSG_REPLAY:
            embedded_blobs.append((idx, payload))
        elif func == YRP3D_MSG_WAITING:
            waiting_packets += 1
        elif func == YRP3D_MSG_RETRY:
            retry_packets += 1
        elif func in YRP3D_DECISION_MSGS:
            decision_packets += 1

    # Primary winner: prefer the last MSG_WIN occurring before the first embedded 0xE7 replay
    # (MDPro3 sometimes appends a trailing disconnect/match-end MSG_WIN after 0xE7).
    primary_winner: Optional[int] = None
    primary_win_reason: Optional[int] = None
    first_e7_idx = embedded_blobs[0][0] if embedded_blobs else len(packets)
    pre_e7_wins = [w for w in win_events if w["packet_index"] < first_e7_idx]
    chosen_win = pre_e7_wins[-1] if pre_e7_wins else (win_events[0] if win_events else None)
    if chosen_win is not None and chosen_win["winner"] in (0, 1):
        primary_winner = chosen_win["winner"]
        primary_win_reason = chosen_win["reason"]

    embedded_parsed: Optional[Dict[str, Any]] = None
    embedded_parse_errors: List[str] = []
    for emb_idx, emb_blob in embedded_blobs:
        try:
            embedded_parsed = _parse_standard_yrp_bytes(emb_blob, source_name=f"{source_name}#e7_{emb_idx}")
            break
        except Exception as exc:
            embedded_parse_errors.append(f"pkt[{emb_idx}]: {exc}")

    if embedded_parsed is not None:
        num_responses = int(embedded_parsed["num_responses"])
        # Exact alignment check: in client-perspective recordings, decision_packets + waiting_packets == num_responses
        # (with possible retry packets when a response was retried).
        aligned = (
            decision_packets > 0
            and (decision_packets + waiting_packets == num_responses)
        )
        seed_sig = (
            ",".join(str(x) for x in embedded_parsed["seed_sequence"])
            if embedded_parsed["seed_sequence"]
            else str(embedded_parsed["seed"])
        )
        match_id_int = int(
            hashlib.sha256(
                f"{source_name}:{seed_sig}:{embedded_parsed['hash']}:yrp3d".encode("utf-8")
            ).hexdigest()[:16],
            16,
        )
        result: Dict[str, Any] = dict(embedded_parsed)
        result["source"] = source_name
        result["format"] = "yrp3d"
        result["embedded_format"] = embedded_parsed["format"]
        result["match_id"] = match_id_int
    else:
        # Fallback when .yrp3d has no 0xE7 embedded replay (e.g. interrupted recording)
        players_fb: List[str] = []
        if len(sibyl_names) >= 4:
            players_fb = [sibyl_names[0], sibyl_names[3]]
        elif sibyl_names:
            players_fb = [sibyl_names[0], ""]
        else:
            players_fb = ["Player0", "Player1"]

        lp_pair = start_info.get("start_lp_pair", [8000, 8000])
        start_lp_fb = int(lp_pair[0]) if lp_pair else 8000
        duel_rule_fb = int(start_info.get("duel_rule", 5))
        rhash_fb = int(hashlib.md5(raw).hexdigest()[:8], 16)
        match_id_int = int(
            hashlib.sha256(f"{source_name}:{rhash_fb}:yrp3d_stream_only".encode("utf-8")).hexdigest()[:16],
            16,
        )
        aligned = False
        result = {
            "source": source_name,
            "format": "yrp3d",
            "embedded_format": None,
            "match_id": match_id_int,
            "version": 0,
            "flag": 0,
            "compressed": False,
            "is_tag": False,
            "seed": 0,
            "seed_sequence": [],
            "header_version": 0,
            "header_values": [],
            "hash": rhash_fb,
            "start_lp": start_lp_fb,
            "start_hand": 5,
            "draw_count": 1,
            "opt": duel_rule_fb << 16,
            "players": players_fb,
            "decks": [{"main": [], "extra": []}, {"main": [], "extra": []}],
            "num_responses": 0,
            "responses_hex": [],
        }

    result["yrp3d_meta"] = {
        "packet_count": len(packets),
        "stream_consumed_bytes": consumed,
        "total_bytes": len(raw),
        "truncated": truncated,
        "player_type": start_info.get("player_type", 0),
        "perspective_player": start_info.get("perspective_player", 0),
        "is_observer": start_info.get("is_observer", False),
        "duel_rule": start_info.get("duel_rule", 5),
        "start_lp_pair": start_info.get("start_lp_pair", [result["start_lp"], result["start_lp"]]),
        "start_deck_counts": start_info.get("start_deck_counts", []),
        "start_extra_counts": start_info.get("start_extra_counts", []),
        "sibyl_names": sibyl_names,
        "sibyl_version": sibyl_version,
        "win_events": win_events,
        "winner": primary_winner,
        "win_reason": primary_win_reason,
        "decision_packets": decision_packets,
        "waiting_packets": waiting_packets,
        "retry_packets": retry_packets,
        "has_embedded_yrp": embedded_parsed is not None,
        "embedded_yrp_count": len(embedded_blobs),
        "embedded_parse_errors": embedded_parse_errors,
        "responses_aligned_with_stream": aligned,
        "msg_counts": {str(k): v for k, v in sorted(msg_counts.items())},
    }
    return result


def _parse_standard_yrp_bytes(raw: bytes, source_name: str = "<memory>") -> Dict[str, Any]:
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"YRP too short: {len(raw)} < {HEADER_SIZE}")
    magic, version, flag, seed, datasize, rhash, props = struct.unpack_from(HEADER_FMT, raw, 0)
    if magic not in (YRP1_MAGIC, YRP2_MAGIC):
        raise ValueError(
            f"Invalid YRP magic 0x{magic:08x} (expected 0x{YRP1_MAGIC:08x} or 0x{YRP2_MAGIC:08x})"
        )

    compressed = bool(flag & REPLAY_COMPRESSED)
    is_tag = bool(flag & REPLAY_TAG)
    is_yrp2 = magic == YRP2_MAGIC
    fmt_name = "yrp2" if is_yrp2 else "yrp1"
    seed_sequence: List[int] = []
    header_version = 0
    header_values: List[int] = []

    if is_yrp2:
        if len(raw) < YRP2_HEADER_64_SIZE:
            raise ValueError(f"YRP2 too short: {len(raw)} < {YRP2_HEADER_64_SIZE}")
        seed_sequence = list(struct.unpack_from(YRP2_SEED_SEQ_FMT, raw, HEADER_SIZE))
        has_full_ext = len(raw) >= YRP2_EXT_HEADER_SIZE
        if has_full_ext:
            hv, v1, v2, v3 = struct.unpack_from(YRP2_EXT_TAIL_FMT, raw, YRP2_HEADER_64_SIZE)
            header_version = int(hv)
            header_values = [int(v1), int(v2), int(v3)]
        if compressed:
            offsets = (YRP2_EXT_HEADER_SIZE, YRP2_HEADER_64_SIZE) if has_full_ext else (YRP2_HEADER_64_SIZE,)
            payload = None
            last_err: Optional[Exception] = None
            for body_off in offsets:
                try:
                    payload = _decompress_yrp_payload(raw[body_off:], props, datasize)
                    if body_off == YRP2_HEADER_64_SIZE and has_full_ext:
                        header_version = 0
                        header_values = []
                    break
                except Exception as exc:
                    last_err = exc
            if payload is None:
                raise ValueError(f"Failed to decompress YRP2 payload ({source_name}): {last_err}")
        else:
            body_off = YRP2_EXT_HEADER_SIZE if has_full_ext else YRP2_HEADER_64_SIZE
            payload = raw[body_off:]
    else:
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
    match_id_int = int(hashlib.sha256(f"{source_name}:{seed}:{rhash}:{fmt_name}".encode("utf-8")).hexdigest()[:16], 16)

    return {
        "source": source_name,
        "format": fmt_name,
        "match_id": match_id_int,
        "version": version,
        "flag": flag,
        "compressed": compressed,
        "is_tag": is_tag,
        "seed": seed,
        "seed_sequence": seed_sequence,
        "header_version": header_version,
        "header_values": header_values,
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


def parse_yrp_bytes(raw: bytes, source_name: str = "<memory>") -> Dict[str, Any]:
    """Auto-detect and parse .yrp (yrp1), .yrp2 (yrp2), or MDPro3 .yrp3d replay bytes."""
    if len(raw) >= 4:
        magic = struct.unpack_from("<I", raw, 0)[0]
        if magic in (YRP1_MAGIC, YRP2_MAGIC):
            return _parse_standard_yrp_bytes(raw, source_name=source_name)
    if is_yrp3d_bytes(raw):
        return parse_yrp3d_bytes(raw, source_name=source_name)
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"YRP too short: {len(raw)} < {HEADER_SIZE}")
    magic = struct.unpack_from("<I", raw, 0)[0]
    raise ValueError(
        f"Unrecognized replay format for {source_name}: magic=0x{magic:08x} "
        f"(expected yrp1 0x{YRP1_MAGIC:08x}, yrp2 0x{YRP2_MAGIC:08x}, or valid .yrp3d packet stream)"
    )


def _to_bc_jsonl_skeleton(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert parsed replay metadata & response stream into BC JSONL skeleton rows.

    Full tensorized features (global[48], entities[*,48], actions[*,32], history[*,24])
    are populated when replayed through headless_harness or yrp_to_shard.py.
    """
    rows: List[Dict[str, Any]] = []
    for step, rhex in enumerate(parsed["responses_hex"]):
        rows.append(
            {
                "format": "yrp_bc_skeleton_v1",
                "container_format": parsed.get("format", "yrp1"),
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
    deck0_main: Optional[List[int]] = None,
    deck1_main: Optional[List[int]] = None,
    responses: Optional[List[bytes]] = None,
    yrp2: bool = False,
    seed_sequence: Optional[List[int]] = None,
    header_version: int = 1,
) -> bytes:
    """Construct a valid compressed YGOPro .yrp (yrp1 or yrp2) byte stream for self-testing."""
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
    magic = YRP2_MAGIC if yrp2 else YRP1_MAGIC
    flag = (REPLAY_COMPRESSED | REPLAY_UNIFORM) if yrp2 else REPLAY_COMPRESSED
    header = struct.pack(
        HEADER_FMT,
        magic,
        0x1362 if yrp2 else 0x1360,
        flag,
        0 if yrp2 else seed,
        len(payload),
        rhash,
        props_8,
    )
    if yrp2:
        seq = list(seed_sequence) if seed_sequence is not None else [seed + i for i in range(8)]
        if len(seq) != 8:
            raise ValueError("seed_sequence must contain exactly 8 uint32 values")
        header += struct.pack(YRP2_SEED_SEQ_FMT, *seq)
        header += struct.pack(YRP2_EXT_TAIL_FMT, header_version, 0, 0, 0)
    return header + lzma_body


def _pack_yrp3d_packet(func: int, payload: bytes) -> bytes:
    return struct.pack("<BI", func & 0xFF, len(payload)) + payload


def build_synthetic_yrp3d(
    seed: int = 20261299,
    host_name: str = "HumanP0",
    client_name: str = "YGO_AI",
    deck0_main: Optional[List[int]] = None,
    deck1_main: Optional[List[int]] = None,
    winner: int = 0,
    win_reason: int = 1,
    embed_yrp2: bool = True,
    include_embedded_yrp: bool = True,
) -> bytes:
    """Construct a valid MDPro3 .yrp3d binary packet stream with aligned live decisions + embedded yrp."""
    d0 = deck0_main if deck0_main is not None else [89631139, 14558127, 23434538, 10045474, 46986414] * 8
    d1 = deck1_main if deck1_main is not None else [74677422, 59438930, 14558127, 23434538, 89631139] * 8

    # Construct 3 aligned steps:
    #   step 0 (p0 IdleCmd): summon card0 (raw_responsei = 0) vs to_ep (raw_responsei = 7) -> choose summon (0)
    #   step 1 (p1 Waiting): opponent response -> b"\x07\x00\x00\x00"
    #   step 2 (p0 IdleCmd): activate card1 (raw_responsei = 5) vs to_ep (raw_responsei = 7) -> choose to_ep (7)
    responses = [
        struct.pack("<I", 0),  # summon index 0: (0 << 16) | 0
        struct.pack("<I", 7),  # opponent waiting step
        struct.pack("<I", 7),  # to_ep
    ]

    def _pack_sibyl_slot(s: str) -> bytes:
        b = s.encode("utf-16-le")[:98]
        return b + b"\x00" * (100 - len(b))

    sibyl_payload = (
        _pack_sibyl_slot(host_name)
        + _pack_sibyl_slot("---")
        + _pack_sibyl_slot(host_name)
        + _pack_sibyl_slot(client_name)
        + _pack_sibyl_slot("---")
        + _pack_sibyl_slot(client_name)
        + struct.pack("<I", 6)
    )

    msg_start = struct.pack("<BBiiHHHH", 0, 5, 8000, 8000, len(d0), 1, len(d1), 1)
    # MSG_DRAW for p0 (5 cards visible) and p1 (5 masked cards = 0)
    msg_draw_p0 = struct.pack("<BB5I", 0, 5, *d0[:5])
    msg_draw_p1 = struct.pack("<BB5I", 1, 5, 0, 0, 0, 0, 0)
    msg_turn1 = struct.pack("<B", 0)
    msg_phase_m1 = struct.pack("<H", 0x0004)

    # MSG_SELECT_IDLECMD (player=0):
    # summon=[d0[0] @ HAND seq 0], spsummon=[], repos=[], mset=[], sset=[], activate=[], to_bp=0, to_ep=1, shuffle=0
    idle1 = bytearray([0])
    idle1 += struct.pack("<B", 1) + struct.pack("<IBBB", d0[0], 0, 0x02, 0)  # summon
    idle1 += bytes([0, 0, 0, 0, 0])  # spsummon, repos, mset, sset, activate
    idle1 += bytes([0, 1, 0])  # to_bp=0, to_ep=1, shuffle=0

    # MSG_SELECT_IDLECMD #2 (player=0):
    # summon=[], spsummon=[], repos=[], mset=[], sset=[], activate=[d0[1] @ HAND seq 1, desc=0], to_bp=1, to_ep=1, shuffle=0
    idle2 = bytearray([0])
    idle2 += bytes([0, 0, 0, 0, 0])  # summon..sset
    idle2 += struct.pack("<B", 1) + struct.pack("<IBBBI", d0[1], 0, 0x02, 1, 0)  # activate
    idle2 += bytes([1, 1, 0])  # to_bp=1, to_ep=1, shuffle=0

    msg_win = struct.pack("<BB", winner & 1, win_reason & 0xFF)

    pkts: List[bytes] = [
        _pack_yrp3d_packet(YRP3D_MSG_START, msg_start),
        _pack_yrp3d_packet(YRP3D_MSG_SIBYL_NAME, sibyl_payload),
        _pack_yrp3d_packet(YRP3D_MSG_DRAW, msg_draw_p0),
        _pack_yrp3d_packet(YRP3D_MSG_DRAW, msg_draw_p1),
        _pack_yrp3d_packet(YRP3D_MSG_NEW_TURN, msg_turn1),
        _pack_yrp3d_packet(YRP3D_MSG_NEW_PHASE, msg_phase_m1),
        _pack_yrp3d_packet(YRP3D_MSG_SELECT_IDLECMD, bytes(idle1)),
        _pack_yrp3d_packet(YRP3D_MSG_WAITING, b""),
        _pack_yrp3d_packet(YRP3D_MSG_SELECT_IDLECMD, bytes(idle2)),
        _pack_yrp3d_packet(YRP3D_MSG_WIN, msg_win),
    ]
    if include_embedded_yrp:
        embedded = build_synthetic_yrp(
            seed=seed,
            host_name=host_name,
            client_name=client_name,
            deck0_main=d0,
            deck1_main=d1,
            responses=responses,
            yrp2=embed_yrp2,
        )
        pkts.append(_pack_yrp3d_packet(YRP3D_MSG_REPLAY, embedded))
    return b"".join(pkts)


def run_self_test() -> int:
    raw = build_synthetic_yrp()
    parsed = parse_yrp_bytes(raw, source_name="synthetic_self_test.yrp")
    assert parsed["format"] == "yrp1"
    assert parsed["compressed"] is True, "expected compressed=True"
    assert parsed["seed"] == 20261299, f"seed mismatch: {parsed['seed']}"
    assert parsed["players"] == ["TeacherHost", "MetaClient"], f"players mismatch: {parsed['players']}"
    assert parsed["start_lp"] == 8000
    assert parsed["decks"][0]["main"] == [14558127, 23434538, 10045474, 89631139]
    assert parsed["decks"][1]["main"] == [46986414, 74677422, 14558127, 59438930]
    assert parsed["num_responses"] == 3, f"expected 3 responses, got {parsed['num_responses']}"
    rows = _to_bc_jsonl_skeleton(parsed)
    assert len(rows) == 3 and rows[0]["format"] == "yrp_bc_skeleton_v1"

    raw2 = build_synthetic_yrp(yrp2=True)
    parsed2 = parse_yrp_bytes(raw2, source_name="synthetic_self_test_v2.yrp2")
    assert parsed2["format"] == "yrp2"
    assert parsed2["compressed"] is True
    assert parsed2["header_version"] == 1
    assert len(parsed2["seed_sequence"]) == 8 and parsed2["seed_sequence"][0] == 20261299
    assert parsed2["players"] == ["TeacherHost", "MetaClient"]
    assert parsed2["num_responses"] == 3

    raw3d = build_synthetic_yrp3d(embed_yrp2=True)
    parsed3d = parse_yrp_bytes(raw3d, source_name="synthetic_self_test.yrp3d")
    assert parsed3d["format"] == "yrp3d"
    assert parsed3d["embedded_format"] == "yrp2"
    assert parsed3d["players"] == ["HumanP0", "YGO_AI"]
    assert parsed3d["num_responses"] == 3
    meta3d = parsed3d["yrp3d_meta"]
    assert meta3d["has_embedded_yrp"] is True
    assert meta3d["winner"] == 0 and meta3d["win_reason"] == 1
    assert meta3d["decision_packets"] == 2 and meta3d["waiting_packets"] == 1
    assert meta3d["responses_aligned_with_stream"] is True
    assert meta3d["truncated"] is False

    raw3d_no_e7 = build_synthetic_yrp3d(include_embedded_yrp=False)
    parsed3d_no_e7 = parse_yrp_bytes(raw3d_no_e7, source_name="synthetic_stream_only.yrp3d")
    assert parsed3d_no_e7["format"] == "yrp3d"
    assert parsed3d_no_e7["embedded_format"] is None
    assert parsed3d_no_e7["players"] == ["HumanP0", "YGO_AI"]
    assert parsed3d_no_e7["yrp3d_meta"]["has_embedded_yrp"] is False
    assert parsed3d_no_e7["yrp3d_meta"]["winner"] == 0

    report = {
        "self_test": "PASS",
        "yrp1": {
            "compressed_bytes": len(raw),
            "seed": parsed["seed"],
            "players": parsed["players"],
            "deck_sizes": [(len(d["main"]), len(d["extra"])) for d in parsed["decks"]],
            "num_responses": parsed["num_responses"],
            "jsonl_rows": len(rows),
        },
        "yrp2": {
            "compressed_bytes": len(raw2),
            "header_version": parsed2["header_version"],
            "seed_sequence_len": len(parsed2["seed_sequence"]),
            "players": parsed2["players"],
            "deck_sizes": [(len(d["main"]), len(d["extra"])) for d in parsed2["decks"]],
            "num_responses": parsed2["num_responses"],
        },
        "yrp3d": {
            "bytes": len(raw3d),
            "embedded_format": parsed3d["embedded_format"],
            "players": parsed3d["players"],
            "deck_sizes": [(len(d["main"]), len(d["extra"])) for d in parsed3d["decks"]],
            "num_responses": parsed3d["num_responses"],
            "decision_packets": meta3d["decision_packets"],
            "waiting_packets": meta3d["waiting_packets"],
            "responses_aligned_with_stream": meta3d["responses_aligned_with_stream"],
            "winner": meta3d["winner"],
            "stream_only_fallback_ok": parsed3d_no_e7["yrp3d_meta"]["has_embedded_yrp"] is False,
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _collect_replay_files(dir_path: Path) -> List[Path]:
    found: List[Path] = []
    for pattern in ("*.yrp", "*.yrp2", "*.yrp3d"):
        found.extend(dir_path.glob(pattern))
    return sorted({p.resolve(): p for p in found}.values(), key=lambda p: p.name.lower())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse YGOPro .yrp / .yrp2 / MDPro3 .yrp3d replays into BC JSONL skeletons."
    )
    parser.add_argument("--input", type=str, default="", help="Single .yrp / .yrp2 / .yrp3d file path")
    parser.add_argument("--dir", type=str, default="", help="Directory of .yrp / .yrp2 / .yrp3d files")
    parser.add_argument("--out", type=str, default="", help="Output JSONL path")
    parser.add_argument("--report", type=str, default="", help="Optional JSON summary report path")
    parser.add_argument(
        "--dump-parsed-json",
        type=str,
        default="",
        help="Optional path to dump full parsed replay JSON (single input, compatible with --analyze-yrp-json)",
    )
    parser.add_argument("--self-test", action="store_true", help="Run in-memory synthetic .yrp/.yrp2/.yrp3d self-test")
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
        files.extend(_collect_replay_files(d))
    if not files:
        parser.error("Provide --input, --dir, or --self-test.")

    all_rows: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    last_parsed: Optional[Dict[str, Any]] = None
    for fp in files:
        parsed = parse_yrp_bytes(fp.read_bytes(), source_name=fp.name)
        last_parsed = parsed
        rows = _to_bc_jsonl_skeleton(parsed)
        all_rows.extend(rows)
        item: Dict[str, Any] = {
            "file": str(fp),
            "format": parsed["format"],
            "seed": parsed["seed"],
            "seed_sequence_len": len(parsed["seed_sequence"]),
            "players": parsed["players"],
            "deck_sizes": [{"main": len(d["main"]), "extra": len(d["extra"])} for d in parsed["decks"]],
            "num_responses": parsed["num_responses"],
        }
        if parsed["format"] == "yrp3d":
            meta = parsed.get("yrp3d_meta", {})
            item["embedded_format"] = parsed.get("embedded_format")
            item["winner"] = meta.get("winner")
            item["win_reason"] = meta.get("win_reason")
            item["decision_packets"] = meta.get("decision_packets", 0)
            item["waiting_packets"] = meta.get("waiting_packets", 0)
            item["responses_aligned_with_stream"] = meta.get("responses_aligned_with_stream", False)
            item["is_observer"] = meta.get("is_observer", False)
        summaries.append(item)

    if args.dump_parsed_json and last_parsed is not None:
        dp = Path(args.dump_parsed_json)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text(json.dumps(last_parsed, ensure_ascii=False, indent=2), encoding="utf-8")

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
