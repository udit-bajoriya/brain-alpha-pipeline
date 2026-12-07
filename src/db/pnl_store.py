"""Region-partitioned Parquet daily-return store & NaN-safe correlation engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CorrelationResult:
    alpha_id: str
    correlation: float
    overlap_days: int


def pnl_records_to_daily_returns(
    records: Sequence[tuple[str, float] | list[object] | dict[str, object]],
    *,
    mask_leading_flat_zeros: bool = True,
) -> pd.Series:
    """Convert BRAIN cumulative PnL records into daily PnL differences.

    FIX-08: Newer datasets with missing early history emit flat 0.0 cumulative PnL.
    Mask leading consecutive 0.0 values to NaN BEFORE taking .diff() so missing
    early dates never become artificial zero returns.
    """
    if not records:
        return pd.Series(dtype="float64")

    dates: list[str] = []
    values: list[float] = []
    for item in records:
        if isinstance(item, dict):
            dt = str(item.get("date"))
            val = item.get("pnl")
        else:
            dt = str(item[0])
            val = item[1]
        dates.append(dt)
        values.append(float(val) if val is not None else np.nan)

    idx = pd.to_datetime(dates)
    series = pd.Series(values, index=idx, dtype="float64").sort_index()
    series = series[~series.index.duplicated(keep="last")]

    if mask_leading_flat_zeros and not series.empty:
        arr = series.to_numpy(copy=True)
        non_zero_idx = np.flatnonzero(np.isfinite(arr) & (arr != 0.0))
        if len(non_zero_idx) == 0:
            arr[:] = np.nan
        else:
            first_active = int(non_zero_idx[0])
            if first_active > 0:
                arr[:first_active] = np.nan
        series = pd.Series(arr, index=series.index, dtype="float64")

    daily = series.diff()
    return daily.astype("float64")


def masked_pearson_corr(
    x: np.ndarray,
    y: np.ndarray,
    *,
    min_overlap_days: int = 60,
) -> tuple[float, int]:
    """Compute Pearson correlation strictly on overlapping non-NaN observations."""
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < min_overlap_days:
        return np.nan, n

    xv = x[mask]
    yv = y[mask]
    xm = xv - xv.mean()
    ym = yv - yv.mean()
    denom = float(np.sqrt(np.dot(xm, xm) * np.dot(ym, ym)))
    if denom <= 1e-12:
        return 0.0, n
    corr = float(np.clip(np.dot(xm, ym) / denom, -1.0, 1.0))
    return corr, n


class PnLStore:
    """Region-partitioned daily-return Parquet store."""

    def __init__(self, base_dir: Path, window_years: int = 4, min_overlap_days: int = 60) -> None:
        self.base_dir = Path(base_dir)
        self.window_years = window_years
        self.min_overlap_days = min_overlap_days
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _partition_path(self, region: str, *, candidate: bool = False) -> Path:
        part_dir = self.base_dir / f"region={region.upper()}"
        part_dir.mkdir(parents=True, exist_ok=True)
        filename = "candidates.parquet" if candidate else "returns.parquet"
        return part_dir / filename

    def load_region(self, region: str, *, candidate: bool = False) -> pd.DataFrame:
        path = self._partition_path(region, candidate=candidate)
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_parquet(path)
        if not isinstance(df.index, pd.DatetimeIndex):
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            else:
                df.index = pd.to_datetime(df.index)
        return df.sort_index()

    def save_region(self, region: str, df: pd.DataFrame, *, candidate: bool = False) -> Path:
        path = self._partition_path(region, candidate=candidate)
        out = df.sort_index().copy()
        out.index = pd.to_datetime(out.index)
        out.index.name = "date"
        out.to_parquet(path, engine="pyarrow")
        return path

    def upsert_returns(
        self,
        region: str,
        alpha_id: str,
        daily_returns: pd.Series,
        *,
        candidate: bool = False,
    ) -> Path:
        existing = self.load_region(region, candidate=candidate)
        s = daily_returns.copy()
        s.index = pd.to_datetime(s.index)
        s.name = alpha_id

        if existing.empty:
            merged = s.to_frame()
        else:
            merged = existing.reindex(existing.index.union(s.index)).sort_index()
            merged[alpha_id] = s.reindex(merged.index)
        return self.save_region(region, merged, candidate=candidate)

    def prune_candidates(self, region: str, keep_ids: Iterable[str]) -> None:
        df = self.load_region(region, candidate=True)
        if df.empty:
            return
        keep = [c for c in keep_ids if c in df.columns]
        self.save_region(region, df[keep], candidate=True)

    def _slice_window(
        self,
        df: pd.DataFrame,
        end_date: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        if df.empty:
            return df
        ref_end = end_date if end_date is not None else df.index.max()
        start = ref_end - pd.DateOffset(years=self.window_years)
        return df.loc[(df.index > start) & (df.index <= ref_end)]

    def compute_pairwise_correlations(
        self,
        region: str,
        candidate_returns: pd.Series,
        pool_alpha_ids: Sequence[str],
        *,
        end_date: pd.Timestamp | None = None,
    ) -> list[CorrelationResult]:
        pool_df = self.load_region(region, candidate=False)
        if pool_df.empty or candidate_returns.empty:
            return []

        cols = [aid for aid in pool_alpha_ids if aid in pool_df.columns]
        if not cols:
            return []

        cand = candidate_returns.copy()
        cand.index = pd.to_datetime(cand.index)
        cand = cand.sort_index()

        ref_end = end_date or cand.dropna().index.max()
        if pd.isna(ref_end):
            return []

        sub_pool = self._slice_window(pool_df[cols], end_date=ref_end)
        sub_cand = cand.loc[(cand.index > ref_end - pd.DateOffset(years=self.window_years)) & (cand.index <= ref_end)]

        common_idx = sub_pool.index.union(sub_cand.index).sort_values()
        x = sub_cand.reindex(common_idx).to_numpy(dtype="float64")
        y_mat = sub_pool.reindex(common_idx).to_numpy(dtype="float64")

        results: list[CorrelationResult] = []
        for idx, alpha_id in enumerate(cols):
            corr, overlap = masked_pearson_corr(
                x, y_mat[:, idx], min_overlap_days=self.min_overlap_days
            )
            if np.isfinite(corr):
                results.append(
                    CorrelationResult(alpha_id=alpha_id, correlation=corr, overlap_days=overlap)
                )
        return results

    def max_local_self_correlation(
        self,
        region: str,
        candidate_returns: pd.Series,
        sc_pool_ids: Sequence[str],
        *,
        end_date: pd.Timestamp | None = None,
    ) -> float | None:
        corrs = self.compute_pairwise_correlations(
            region, candidate_returns, sc_pool_ids, end_date=end_date
        )
        if not corrs:
            return None
        return max(c.correlation for c in corrs)

    def compute_ac_marginal_combo_ir(
        self,
        region: str,
        candidate_returns: pd.Series,
        candidate_turnover: float,
        active_combo_ids: Sequence[str],
        *,
        turnover_cost_bps: float = 10.0,
        book_size: float = 20_000_000.0,
        end_date: pd.Timestamp | None = None,
    ) -> float:
        """Compute After-Cost marginal Theme Combo IR delta (equal-weight)."""
        cand = candidate_returns.copy()
        cand.index = pd.to_datetime(cand.index)
        cand_clean = cand.dropna()
        if cand_clean.empty:
            return 0.0

        # Apply conservative daily turnover drag if gross series is provided
        daily_cost = (turnover_cost_bps / 10_000.0) * float(candidate_turnover) * book_size
        cand_ac = cand_clean - daily_cost

        pool_df = self.load_region(region, candidate=False)
        cols = [aid for aid in active_combo_ids if aid in pool_df.columns] if not pool_df.empty else []

        if not cols:
            std = float(cand_ac.std(ddof=1))
            if std <= 1e-12:
                return 0.0
            return float(np.sqrt(252.0) * cand_ac.mean() / std)

        ref_end = end_date or cand_ac.index.max()
        sub_pool = self._slice_window(pool_df[cols], end_date=ref_end)
        sub_cand = cand_ac.loc[
            (cand_ac.index > ref_end - pd.DateOffset(years=self.window_years))
            & (cand_ac.index <= ref_end)
        ]

        aligned_pool = sub_pool.reindex(sub_pool.index.union(sub_cand.index)).sort_index()
        aligned_cand = sub_cand.reindex(aligned_pool.index)

        base_combo = aligned_pool.mean(axis=1, skipna=True).dropna()
        base_std = float(base_combo.std(ddof=1)) if len(base_combo) > 1 else 0.0
        base_ir = float(np.sqrt(252.0) * base_combo.mean() / base_std) if base_std > 1e-12 else 0.0

        with_cand = pd.concat([aligned_pool, aligned_cand.rename("_cand")], axis=1).mean(
            axis=1, skipna=True
        ).dropna()
        new_std = float(with_cand.std(ddof=1)) if len(with_cand) > 1 else 0.0
        new_ir = float(np.sqrt(252.0) * with_cand.mean() / new_std) if new_std > 1e-12 else 0.0
        return new_ir - base_ir
