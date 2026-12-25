#!/usr/bin/env python3
"""PFSP League Manager for decoupled YGO self-play training (Phase 2).

Maintains a persistent pool of model snapshots (league_pool.json) with:
  - 4:4:2 stratified opponent sampling (self / PFSP hard historical / baseline anchor)
  - Smooth cold-start fallback when historical or baseline snapshots are insufficient
  - EMA winrate_vs_latest tracking and lightweight Elo rating
  - Bounded pool capacity with milestone anchor protection
  - Backward-compatible import from legacy state.json ("pool" / "pfsp_stats")
"""

from __future__ import annotations

import datetime as dt
import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _utc_iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def pfsp_weight(winrate_vs_latest: float, power: float = 2.0, eps: float = 0.05) -> float:
    """Compute PFSP sampling weight w_i ~ (1 - wr_i + eps)^p."""
    wr = max(0.0, min(1.0, float(winrate_vs_latest)))
    e = max(1e-6, float(eps))
    p = max(0.0, float(power))
    return (1.0 - wr + e) ** p


@dataclass
class LeagueEntry:
    checkpoint_id: str
    path: str
    iter: int = 0
    elo: float = 1000.0
    games_played: int = 0
    winrate_vs_latest: float = 0.5
    tag: str = "historical"  # champion | baseline | historical
    created_at: str = field(default_factory=_utc_iso_now)
    updated_at: str = field(default_factory=_utc_iso_now)
    agent_kind: str = "onnx_pv"  # onnx_pv | ir_heuristic

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LeagueEntry":
        return cls(
            checkpoint_id=str(data.get("checkpoint_id", "")),
            path=str(data.get("path", "")),
            iter=int(data.get("iter", 0) or 0),
            elo=float(data.get("elo", 1000.0) if data.get("elo") is not None else 1000.0),
            games_played=max(0, int(data.get("games_played", 0) or 0)),
            winrate_vs_latest=max(0.0, min(1.0, float(data.get("winrate_vs_latest", 0.5) if data.get("winrate_vs_latest") is not None else 0.5))),
            tag=str(data.get("tag", "historical") or "historical"),
            created_at=str(data.get("created_at") or _utc_iso_now()),
            updated_at=str(data.get("updated_at") or _utc_iso_now()),
            agent_kind=str(data.get("agent_kind", "onnx_pv") or "onnx_pv"),
        )


@dataclass
class OpponentPick:
    opponent_type: str  # self | pfsp | baseline
    checkpoint_id: str
    agent_kind: str  # onnx_pv | ir_heuristic
    onnx_path: Optional[Path]
    entry: Optional[LeagueEntry] = None


class LeagueManager:
    """Persistent PFSP opponent league with 4:4:2 stratified sampling."""

    DEFAULT_SELF_RATIO = 0.40
    DEFAULT_PFSP_RATIO = 0.40
    DEFAULT_BASELINE_RATIO = 0.20
    DEFAULT_PFSP_POWER = 2.0
    DEFAULT_PFSP_EPS = 0.05
    DEFAULT_EMA_ALPHA = 0.20
    DEFAULT_MAX_POOL_SIZE = 24
    DEFAULT_ANCHOR_INTERVAL = 10

    def __init__(
        self,
        pool_file: Path | str,
        work_dir: Optional[Path | str] = None,
        self_ratio: float = DEFAULT_SELF_RATIO,
        pfsp_ratio: float = DEFAULT_PFSP_RATIO,
        baseline_ratio: float = DEFAULT_BASELINE_RATIO,
        pfsp_power: float = DEFAULT_PFSP_POWER,
        pfsp_eps: float = DEFAULT_PFSP_EPS,
        ema_alpha: float = DEFAULT_EMA_ALPHA,
        max_pool_size: int = DEFAULT_MAX_POOL_SIZE,
        anchor_interval: int = DEFAULT_ANCHOR_INTERVAL,
    ) -> None:
        self.pool_file = Path(pool_file)
        self.work_dir = Path(work_dir) if work_dir is not None else self.pool_file.parent
        self.self_ratio = max(0.0, float(self_ratio))
        self.pfsp_ratio = max(0.0, float(pfsp_ratio))
        self.baseline_ratio = max(0.0, float(baseline_ratio))
        total_r = self.self_ratio + self.pfsp_ratio + self.baseline_ratio
        if total_r <= 0.0:
            self.self_ratio, self.pfsp_ratio, self.baseline_ratio = 0.40, 0.40, 0.20
        else:
            self.self_ratio /= total_r
            self.pfsp_ratio /= total_r
            self.baseline_ratio /= total_r

        self.pfsp_power = max(0.0, float(pfsp_power))
        self.pfsp_eps = max(1e-6, float(pfsp_eps))
        self.ema_alpha = max(0.01, min(1.0, float(ema_alpha)))
        self.max_pool_size = max(2, int(max_pool_size))
        self.anchor_interval = max(1, int(anchor_interval))
        self.entries: Dict[str, LeagueEntry] = {}
        self.latest_elo: float = 1000.0
        self.load()

    def _resolve_entry_path(self, rel_or_abs: str) -> Optional[Path]:
        if not rel_or_abs:
            return None
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        cand = self.work_dir / p
        if cand.exists():
            return cand
        if p.exists():
            return p
        return cand

    def _to_stored_path(self, path: Path | str) -> str:
        p = Path(path)
        try:
            return p.resolve().relative_to(self.work_dir.resolve()).as_posix()
        except Exception:
            return p.as_posix()

    def load(self) -> None:
        if not self.pool_file.exists():
            return
        try:
            data = json.loads(self.pool_file.read_text(encoding="utf-8"))
        except Exception:
            return
        self.latest_elo = float(data.get("latest_elo", 1000.0) if data.get("latest_elo") is not None else 1000.0)
        raw_entries = data.get("entries", [])
        self.entries = {}
        if isinstance(raw_entries, list):
            for item in raw_entries:
                if isinstance(item, dict) and item.get("checkpoint_id"):
                    e = LeagueEntry.from_dict(item)
                    self.entries[e.checkpoint_id] = e
        elif isinstance(raw_entries, dict):
            for cid, item in raw_entries.items():
                if isinstance(item, dict):
                    item_copy = dict(item)
                    item_copy.setdefault("checkpoint_id", cid)
                    e = LeagueEntry.from_dict(item_copy)
                    self.entries[e.checkpoint_id] = e

    def save(self) -> None:
        self.pool_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": _utc_iso_now(),
            "latest_elo": round(self.latest_elo, 2),
            "config": {
                "self_ratio": round(self.self_ratio, 4),
                "pfsp_ratio": round(self.pfsp_ratio, 4),
                "baseline_ratio": round(self.baseline_ratio, 4),
                "pfsp_power": self.pfsp_power,
                "pfsp_eps": self.pfsp_eps,
                "ema_alpha": self.ema_alpha,
                "max_pool_size": self.max_pool_size,
                "anchor_interval": self.anchor_interval,
            },
            "entries": [e.to_dict() for e in sorted(self.entries.values(), key=lambda x: (x.iter, x.checkpoint_id))],
        }
        tmp = self.pool_file.with_suffix(self.pool_file.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.pool_file)

    def import_legacy_state(self, state: Dict[str, Any]) -> int:
        """Populate league pool from legacy state.json ('pool' and 'pfsp_stats') if missing."""
        added = 0
        pfsp_stats = state.get("pfsp_stats") if isinstance(state.get("pfsp_stats"), dict) else {}
        raw_pool = state.get("pool") if isinstance(state.get("pool"), list) else []
        champ_iter = int(state.get("champion_iter", 0) or 0)

        for rel in raw_pool:
            p = self._resolve_entry_path(str(rel))
            if p is None or not p.exists():
                continue
            cid = p.stem
            if cid in self.entries:
                continue
            # Extract iter number from champ_iter_XXXX naming when available
            it_num = 0
            digits = "".join(ch for ch in cid if ch.isdigit())
            if digits:
                it_num = int(digits[-4:])
            st = pfsp_stats.get(p.name) if isinstance(pfsp_stats.get(p.name), dict) else {}
            g = int(st.get("games", 0) or 0)
            w = float(st.get("wins", 0.0) or 0.0)
            wr = (w / g) if g > 0 else 0.5
            tag = "champion" if (it_num == champ_iter and champ_iter > 0) else "historical"
            self.entries[cid] = LeagueEntry(
                checkpoint_id=cid,
                path=self._to_stored_path(p),
                iter=it_num,
                elo=1000.0 + it_num * 5.0,
                games_played=g,
                winrate_vs_latest=max(0.0, min(1.0, wr)),
                tag=tag,
                agent_kind="onnx_pv",
            )
            added += 1

        # Always ensure ir_heuristic baseline exists as a fixed anchor
        if "ir_heuristic" not in self.entries:
            hstat = pfsp_stats.get("ir_heuristic") if isinstance(pfsp_stats.get("ir_heuristic"), dict) else {}
            hg = int(hstat.get("games", 0) or 0)
            hw = float(hstat.get("wins", 0.0) or 0.0)
            hwr = (hw / hg) if hg > 0 else 0.5
            self.entries["ir_heuristic"] = LeagueEntry(
                checkpoint_id="ir_heuristic",
                path="",
                iter=0,
                elo=1000.0,
                games_played=hg,
                winrate_vs_latest=max(0.0, min(1.0, hwr)),
                tag="baseline",
                agent_kind="ir_heuristic",
            )
            added += 1

        # Ensure at least one baseline ONNX anchor if we imported historical ONNX models
        onnx_entries = sorted(
            [e for e in self.entries.values() if e.agent_kind == "onnx_pv"],
            key=lambda x: x.iter,
        )
        if onnx_entries and not any(e.tag == "baseline" and e.agent_kind == "onnx_pv" for e in onnx_entries):
            onnx_entries[0].tag = "baseline"

        if added > 0:
            self.save()
        return added

    def register_checkpoint(
        self,
        checkpoint_id: str,
        path: Path | str,
        iter_idx: int,
        tag: str = "historical",
        elo: Optional[float] = None,
        agent_kind: str = "onnx_pv",
        winrate_vs_latest: float = 0.5,
    ) -> LeagueEntry:
        stored = self._to_stored_path(path) if path else ""
        if tag == "champion":
            for e in self.entries.values():
                if e.tag == "champion" and e.checkpoint_id != checkpoint_id:
                    e.tag = "historical"
        if checkpoint_id in self.entries:
            e = self.entries[checkpoint_id]
            e.path = stored
            e.iter = int(iter_idx)
            e.tag = tag
            e.agent_kind = agent_kind
            if elo is not None:
                e.elo = float(elo)
            e.updated_at = _utc_iso_now()
        else:
            e = LeagueEntry(
                checkpoint_id=checkpoint_id,
                path=stored,
                iter=int(iter_idx),
                elo=float(elo if elo is not None else self.latest_elo),
                games_played=0,
                winrate_vs_latest=max(0.0, min(1.0, float(winrate_vs_latest))),
                tag=tag,
                agent_kind=agent_kind,
            )
            self.entries[checkpoint_id] = e
        self._enforce_capacity(delete_files=False)
        self.save()
        return e

    def _is_protected_anchor(self, entry: LeagueEntry) -> bool:
        if entry.tag in ("champion", "baseline"):
            return True
        if entry.agent_kind != "onnx_pv":
            return True
        if entry.iter > 0 and (entry.iter % self.anchor_interval == 0):
            return True
        return False

    def _enforce_capacity(self, delete_files: bool = False) -> List[str]:
        """Trim non-anchor historical snapshots when pool exceeds max_pool_size."""
        onnx_entries = [e for e in self.entries.values() if e.agent_kind == "onnx_pv"]
        if len(onnx_entries) <= self.max_pool_size:
            return []
        evictable = sorted(
            [e for e in onnx_entries if not self._is_protected_anchor(e)],
            key=lambda x: (x.iter, x.updated_at, x.checkpoint_id),
        )
        # If anchors alone exceed cap, still allow oldest non-champion/non-baseline to trim
        if not evictable:
            evictable = sorted(
                [e for e in onnx_entries if e.tag not in ("champion", "baseline")],
                key=lambda x: (x.iter, x.updated_at, x.checkpoint_id),
            )
        removed: List[str] = []
        excess = len(onnx_entries) - self.max_pool_size
        for victim in evictable[: max(0, excess)]:
            self.entries.pop(victim.checkpoint_id, None)
            removed.append(victim.checkpoint_id)
            if delete_files and victim.path:
                vp = self._resolve_entry_path(victim.path)
                if vp is not None and vp.exists():
                    try:
                        vp.unlink()
                    except OSError:
                        pass
        return removed

    def _valid_onnx_entries(self, tags: Optional[Tuple[str, ...]] = None) -> List[LeagueEntry]:
        out: List[LeagueEntry] = []
        for e in self.entries.values():
            if e.agent_kind != "onnx_pv":
                continue
            if tags is not None and e.tag not in tags:
                continue
            p = self._resolve_entry_path(e.path)
            if p is not None and p.exists():
                out.append(e)
        return out

    def _pfsp_choice(self, pool: List[LeagueEntry], rng: random.Random) -> LeagueEntry:
        if len(pool) == 1:
            return pool[0]
        weights = [
            pfsp_weight(e.winrate_vs_latest, power=self.pfsp_power, eps=self.pfsp_eps)
            for e in pool
        ]
        total = sum(weights)
        if total <= 0.0:
            return rng.choice(pool)
        return rng.choices(pool, weights=weights, k=1)[0]

    def sample_opponent(self, latest_onnx: Path, rng: random.Random) -> OpponentPick:
        """Sample an opponent using 4:4:2 stratified ratios with smooth cold-start fallback."""
        hist_pool = self._valid_onnx_entries(tags=("historical",))
        if not hist_pool:
            hist_pool = [
                e for e in self._valid_onnx_entries()
                if self._resolve_entry_path(e.path) != latest_onnx
            ]
        baseline_pool: List[LeagueEntry] = [
            e for e in self.entries.values()
            if e.tag == "baseline" and (
                e.agent_kind == "ir_heuristic"
                or ((self._resolve_entry_path(e.path) is not None) and self._resolve_entry_path(e.path).exists())
            )
        ]

        r_self = self.self_ratio
        r_pfsp = self.pfsp_ratio if hist_pool else 0.0
        r_base = self.baseline_ratio if baseline_pool else 0.0

        # Cold-start redistribution: never divide by zero or crash when pool is sparse
        missing = 1.0 - (r_self + r_pfsp + r_base)
        if missing > 0.0:
            if baseline_pool and not hist_pool:
                r_self += missing * 0.65
                r_base += missing * 0.35
            elif hist_pool and not baseline_pool:
                r_self += missing * 0.50
                r_pfsp += missing * 0.50
            else:
                r_self += missing

        u = rng.random() * max(1e-12, r_self + r_pfsp + r_base)
        if u < r_self:
            return OpponentPick(
                opponent_type="self",
                checkpoint_id="latest_champion",
                agent_kind="onnx_pv",
                onnx_path=latest_onnx,
                entry=None,
            )
        if u < r_self + r_pfsp and hist_pool:
            picked = self._pfsp_choice(hist_pool, rng)
            return OpponentPick(
                opponent_type="pfsp",
                checkpoint_id=picked.checkpoint_id,
                agent_kind=picked.agent_kind,
                onnx_path=self._resolve_entry_path(picked.path),
                entry=picked,
            )
        if baseline_pool:
            picked = rng.choice(baseline_pool)
            return OpponentPick(
                opponent_type="baseline",
                checkpoint_id=picked.checkpoint_id,
                agent_kind=picked.agent_kind,
                onnx_path=None if picked.agent_kind == "ir_heuristic" else self._resolve_entry_path(picked.path),
                entry=picked,
            )
        # Final fallback: ir_heuristic baseline if no ONNX pool exists, else latest self
        return OpponentPick(
            opponent_type="self",
            checkpoint_id="latest_champion",
            agent_kind="onnx_pv",
            onnx_path=latest_onnx,
            entry=None,
        )

    def update_match_result(
        self,
        checkpoint_id: str,
        latest_wins: float,
        games: int,
        k_factor: float = 16.0,
    ) -> Optional[LeagueEntry]:
        """Update EMA winrate_vs_latest and Elo after games between latest and opponent."""
        if games <= 0 or checkpoint_id not in self.entries:
            return None
        e = self.entries[checkpoint_id]
        obs_wr = max(0.0, min(1.0, float(latest_wins) / float(games)))
        if e.games_played <= 0:
            e.winrate_vs_latest = obs_wr
        else:
            e.winrate_vs_latest = (1.0 - self.ema_alpha) * e.winrate_vs_latest + self.ema_alpha * obs_wr
        e.winrate_vs_latest = max(0.0, min(1.0, e.winrate_vs_latest))
        e.games_played += int(games)

        # Lightweight Elo update (latest vs opponent)
        exp_latest = 1.0 / (1.0 + 10.0 ** ((e.elo - self.latest_elo) / 400.0))
        delta = k_factor * (obs_wr - exp_latest)
        self.latest_elo += delta
        e.elo -= delta
        e.updated_at = _utc_iso_now()
        return e

    def summary(self, top_k_hardest: int = 3) -> Dict[str, Any]:
        entries = list(self.entries.values())
        by_tag: Dict[str, int] = {"champion": 0, "baseline": 0, "historical": 0}
        for e in entries:
            by_tag[e.tag] = by_tag.get(e.tag, 0) + 1
        ranked = sorted(
            [e for e in entries if e.games_played > 0 or e.tag != "champion"],
            key=lambda x: (x.winrate_vs_latest, -x.games_played, -x.elo),
        )
        hardest = [
            {
                "checkpoint_id": e.checkpoint_id,
                "tag": e.tag,
                "iter": e.iter,
                "elo": round(e.elo, 1),
                "games_played": e.games_played,
                "winrate_vs_latest": round(e.winrate_vs_latest, 4),
                "pfsp_weight": round(pfsp_weight(e.winrate_vs_latest, self.pfsp_power, self.pfsp_eps), 4),
            }
            for e in ranked[: max(0, int(top_k_hardest))]
        ]
        return {
            "pool_size": len(entries),
            "onnx_pool_size": sum(1 for e in entries if e.agent_kind == "onnx_pv"),
            "latest_elo": round(self.latest_elo, 1),
            "by_tag": by_tag,
            "hardest_opponents": hardest,
        }
