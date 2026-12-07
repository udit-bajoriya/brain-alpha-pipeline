"""Discounted Factorized LinUCB Bandit with episode-level unbiased updates (Phase 3, FIX-10)."""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.config import PipelineSettings
from src.db.pnl_store import PnLStore
from src.db.postgres import Database


def canonical_dataset_pair_key(dataset_ids: Sequence[str]) -> tuple[str, ...]:
    """Order-invariant canonical dataset signature covering 1..3 datasets (FIX-10)."""
    return tuple(sorted({str(d) for d in dataset_ids if d}))


def build_feature_dict(
    *,
    region: str,
    template_family: str,
    dataset_ids: Sequence[str],
    current_submitted_count: int = 0,
) -> dict[str, float]:
    """Construct additive + factorized interaction feature weights for LinUCB."""
    ds_sorted = canonical_dataset_pair_key(dataset_ids)[:3]
    feats: dict[str, float] = {
        "bias": 1.0,
        f"region:{region}": 1.0,
        f"template:{template_family}": 1.0,
        f"rx_tpl:{region}|{template_family}": 1.0,
        "submitted_cnt_norm": min(1.0, max(0.0, float(current_submitted_count)) / 20.0),
    }
    for ds in ds_sorted:
        feats[f"ds:{ds}"] = 1.0
        feats[f"rx_ds:{region}|{ds}"] = 1.0
    for d1, d2 in itertools.combinations(ds_sorted, 2):
        feats[f"ds_pair:{d1}|{d2}"] = 1.0
    return feats


def compute_schema_hash(feature_names: Sequence[str]) -> str:
    return hashlib.sha256("|".join(feature_names).encode("utf-8")).hexdigest()[:16]


def compute_regular_reward(
    *,
    fitness: float,
    two_year_sharpe: float,
    is_sharpe: float,
    max_local_sc: float,
    crowding_prior: float,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Section 5.6 Regular Episode Reward (no PC_Bonus survivorship bias)."""
    w = weights or {}
    w1 = float(w.get("w1_fitness", 0.40))
    w2 = float(w.get("w2_stability", 0.30))
    w3 = float(w.get("w3_uniqueness", 0.20))
    w4 = float(w.get("w4_crowding", 0.10))

    clipped_fit = float(np.clip(fitness, -1.0, 3.0))
    stab = (
        float(np.clip(two_year_sharpe, -1.0, 2.5)) / max(abs(is_sharpe), 0.5)
        if is_sharpe > 0.0
        else 0.0
    )
    uniq = 1.0 - float(np.clip(max_local_sc, -1.0, 1.0))
    crowd = float(np.clip(crowding_prior, 0.0, 1.0))
    return float(w1 * clipped_fit + w2 * stab + w3 * uniq - w4 * crowd)


def compute_power_pool_reward(
    *,
    delta_ac_combo_ir: float,
    max_theme_corr: float,
    drawdown_overlap_penalty: float,
    turnover: float,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Section 5.6 Power Pool Episode Reward."""
    v = weights or {}
    v1 = float(v.get("v1_delta_combo_ir", 0.45))
    v2 = float(v.get("v2_uniqueness", 0.25))
    v3 = float(v.get("v3_dd_overlap", 0.15))
    v4 = float(v.get("v4_turnover", 0.15))

    uniq = 1.0 - float(np.clip(max_theme_corr, -1.0, 1.0))
    dd_pen = float(np.clip(drawdown_overlap_penalty, 0.0, 1.0))
    to_pen = float(np.clip(turnover / 0.70, 0.0, 1.0))
    return float(v1 * delta_ac_combo_ir + v2 * uniq - v3 * dd_pen - v4 * to_pen)


def compute_crowding_prior(crowding_map: Mapping[str, Mapping[str, float | None]]) -> float:
    if not crowding_map:
        return 0.25
    scores: list[float] = []
    for info in crowding_map.values():
        pc_rate = info.get("dataset_pc_pass_rate")
        if pc_rate is not None:
            scores.append(float(np.clip(1.0 - float(pc_rate), 0.0, 1.0)))
        else:
            uc = float(info.get("user_count") or 0.0)
            scores.append(float(np.clip(math.log1p(uc) / math.log1p(10000.0), 0.0, 1.0)))
    return float(sum(scores) / len(scores))


def compute_drawdown_overlap(
    cand_returns: pd.Series | None,
    pool_df: pd.DataFrame,
    active_combo_ids: Sequence[str],
) -> float:
    if cand_returns is None or cand_returns.empty or pool_df.empty:
        return 0.0
    cols = [c for c in active_combo_ids if c in pool_df.columns]
    if not cols:
        return 0.0

    combo = pool_df[cols].mean(axis=1, skipna=True).dropna()
    cand = cand_returns.dropna()
    common = combo.index.intersection(cand.index)
    if len(common) < 20:
        return 0.0

    c_cum = cand.loc[common].cumsum()
    p_cum = combo.loc[common].cumsum()
    c_dd = c_cum < c_cum.cummax()
    p_dd = p_cum < p_cum.cummax()
    return float((c_dd & p_dd).mean())


@dataclass
class TrackBanditModel:
    track: str
    feature_names: list[str]
    a_matrix: np.ndarray
    b_vector: np.ndarray
    gamma: float = 0.99
    episode_count: int = 0

    @classmethod
    def empty(cls, track: str, gamma: float = 0.99) -> "TrackBanditModel":
        return cls(
            track=track,
            feature_names=["bias"],
            a_matrix=np.eye(1, dtype="float64"),
            b_vector=np.zeros(1, dtype="float64"),
            gamma=gamma,
            episode_count=0,
        )

    def ensure_features(self, feats: Mapping[str, float]) -> np.ndarray:
        missing = sorted(k for k in feats if k not in self.feature_names)
        if missing:
            old_n = len(self.feature_names)
            new_n = old_n + len(missing)
            new_a = np.eye(new_n, dtype="float64")
            new_a[:old_n, :old_n] = self.a_matrix
            new_b = np.zeros(new_n, dtype="float64")
            new_b[:old_n] = self.b_vector
            self.feature_names.extend(missing)
            self.a_matrix = new_a
            self.b_vector = new_b

        idx_map = {name: i for i, name in enumerate(self.feature_names)}
        x = np.zeros(len(self.feature_names), dtype="float64")
        for k, v in feats.items():
            x[idx_map[k]] = float(v)
        return x

    def score(self, feats: Mapping[str, float], alpha_ucb: float = 0.35) -> tuple[float, float]:
        """Return (ucb_score, uncertainty_bonus) without mutating stored A/b."""
        n = len(self.feature_names)
        extra = sorted(k for k in feats if k not in self.feature_names)
        if extra:
            total = n + len(extra)
            a_mat = np.eye(total, dtype="float64")
            a_mat[:n, :n] = self.a_matrix
            b_vec = np.zeros(total, dtype="float64")
            b_vec[:n] = self.b_vector
            names = self.feature_names + extra
        else:
            a_mat = self.a_matrix
            b_vec = self.b_vector
            names = self.feature_names

        idx_map = {name: i for i, name in enumerate(names)}
        x = np.zeros(len(names), dtype="float64")
        for k, v in feats.items():
            x[idx_map[k]] = float(v)

        theta = np.linalg.solve(a_mat, b_vec)
        a_inv_x = np.linalg.solve(a_mat, x)
        unc = float(np.sqrt(max(0.0, float(np.dot(x, a_inv_x)))))
        mean = float(np.dot(theta, x))
        return mean + alpha_ucb * unc, unc

    def update(self, feats: Mapping[str, float], reward: float) -> None:
        x = self.ensure_features(feats)
        self.a_matrix = self.gamma * self.a_matrix + np.outer(x, x)
        self.b_vector = self.gamma * self.b_vector + float(reward) * x
        self.episode_count += 1


class BanditEngine:
    """Manages per-track Discounted Factorized LinUCB models in PostgreSQL."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        pnl_store: PnLStore,
    ) -> None:
        self.settings = settings
        self.db = db
        self.pnl_store = pnl_store
        self.gamma = float(settings.bandit.get("gamma", 0.99))
        self.exploration_ratio = float(settings.bandit.get("exploration_ratio", 0.15))

    async def load_model(self, track: str) -> TrackBanditModel:
        row = await self.db.get_latest_bandit_state(track)
        if not row:
            return TrackBanditModel.empty(track, gamma=self.gamma)
        return TrackBanditModel(
            track=track,
            feature_names=list(row["feature_names"]),
            a_matrix=np.array(row["a_matrix"], dtype="float64"),
            b_vector=np.array(row["b_vector"], dtype="float64"),
            gamma=float(row.get("gamma", self.gamma)),
            episode_count=int(row.get("episode_count", 0)),
        )

    async def save_model(self, model: TrackBanditModel) -> None:
        await self.db.save_bandit_state(
            track=model.track,
            feature_schema_hash=compute_schema_hash(model.feature_names),
            feature_names=model.feature_names,
            a_matrix=model.a_matrix.tolist(),
            b_vector=model.b_vector.tolist(),
            gamma=model.gamma,
            episode_count=model.episode_count,
        )

    async def rank_blueprints(
        self,
        blueprints: Sequence[dict[str, Any]],
        *,
        track: str,
    ) -> list[dict[str, Any]]:
        if len(blueprints) <= 1:
            return list(blueprints)
        model = await self.load_model(track)
        scored: list[tuple[float, float, dict[str, Any]]] = []
        for bp in blueprints:
            region = str(bp.get("region", "USA"))
            ds_ids = bp.get("dataset_ids") or []
            sub_cnt = await self.db.count_submitted_in_datasets(region, ds_ids)
            feats = build_feature_dict(
                region=region,
                template_family=str(bp.get("template_family", "unknown")),
                dataset_ids=ds_ids,
                current_submitted_count=sub_cnt,
            )
            ucb, unc = model.score(feats)
            scored.append((ucb, unc, bp))

        n_explore = max(1, int(round(len(scored) * self.exploration_ratio)))
        by_unc = sorted(scored, key=lambda x: x[1], reverse=True)
        explore_items = [x[2] for x in by_unc[:n_explore]]
        explore_ids = {id(item) for item in explore_items}

        exploit_items = [
            x[2]
            for x in sorted(scored, key=lambda x: x[0], reverse=True)
            if id(x[2]) not in explore_ids
        ]
        return explore_items + exploit_items

    async def update_completed_episodes(self, limit: int = 20) -> int:
        ready_bps = await self.db.get_blueprints_ready_for_bandit_update(limit=limit)
        if not ready_bps:
            return 0

        models: dict[str, TrackBanditModel] = {}
        updated = 0
        reg_weights = self.settings.bandit.get("regular_weights", {})
        pp_weights = self.settings.bandit.get("power_pool_weights", {})
        cost_bps = float(self.settings.funnel.get("combo_ir", {}).get("turnover_cost_bps", 10.0))

        for bp in ready_bps:
            sims = await self.db.get_blueprint_episode_simulations(bp["blueprint_id"])
            if not sims:
                continue

            track = bp["track"]
            region = bp["region"]
            ds_ids = bp.get("dataset_ids") or []
            if track not in models:
                models[track] = await self.load_model(track)

            # Use top-performing episode outcome across the blueprint's Stage 1..3 runs
            best = max(sims, key=lambda s: float(s.get("fitness") or s.get("sharpe") or -999.0))
            cand_df = self.pnl_store.load_region(region, candidate=True)
            aid = best.get("brain_alpha_id")
            cand_series = cand_df[aid] if (aid and aid in cand_df.columns) else None

            submitted = await self.db.list_submitted_alphas(region=region)
            sc_ids = [s["brain_alpha_id"] for s in submitted if s["in_sc_pool"]]
            local_sc = best.get("max_local_sc")
            if local_sc is None and cand_series is not None and sc_ids:
                local_sc = self.pnl_store.max_local_self_correlation(region, cand_series, sc_ids)
            sc_val = float(local_sc) if local_sc is not None else 0.0

            if track == "POWER_POOL":
                combo_ids = [
                    s["brain_alpha_id"]
                    for s in submitted
                    if s["in_active_combo"]
                    and (bp.get("theme_id") is None or s.get("theme_id") == bp.get("theme_id"))
                ]
                ac_delta = best.get("ac_marginal_combo_ir")
                if ac_delta is None and cand_series is not None:
                    ac_delta = self.pnl_store.compute_ac_marginal_combo_ir(
                        region,
                        cand_series,
                        candidate_turnover=float(best.get("turnover") or 0.10),
                        active_combo_ids=combo_ids,
                        turnover_cost_bps=cost_bps,
                    )
                pool_df = self.pnl_store.load_region(region, candidate=False)
                dd_overlap = compute_drawdown_overlap(cand_series, pool_df, combo_ids)
                reward = compute_power_pool_reward(
                    delta_ac_combo_ir=float(ac_delta or 0.0),
                    max_theme_corr=sc_val,
                    drawdown_overlap_penalty=dd_overlap,
                    turnover=float(best.get("turnover") or 0.10),
                    weights=pp_weights,
                )
            else:
                crowding_map = await self.db.get_dataset_crowding_priors(region, ds_ids)
                crowd = compute_crowding_prior(crowding_map)
                reward = compute_regular_reward(
                    fitness=float(best.get("fitness") or 0.0),
                    two_year_sharpe=float(best.get("two_year_sharpe") or best.get("sharpe") or 0.0),
                    is_sharpe=float(best.get("sharpe") or 0.0),
                    max_local_sc=sc_val,
                    crowding_prior=crowd,
                    weights=reg_weights,
                )

            sub_cnt = await self.db.count_submitted_in_datasets(region, ds_ids)
            feats = build_feature_dict(
                region=region,
                template_family=str(bp.get("template_family", "unknown")),
                dataset_ids=ds_ids,
                current_submitted_count=sub_cnt,
            )
            models[track].update(feats, reward)
            await self.db.mark_blueprint_bandit_updated(bp["blueprint_id"], len(sims))
            updated += 1

        for model in models.values():
            await self.save_model(model)
        return updated
