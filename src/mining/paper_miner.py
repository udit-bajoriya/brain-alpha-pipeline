"""Automated quantitative research paper miner (arXiv q-fin + OpenAlex -> hypothesis.md)."""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from src.ast_engine.canonicalizer import canonicalize
from src.ast_engine.validator import FastExprValidator
from src.config import PipelineSettings
from src.db.postgres import Database
from src.llm.ollama_client import OllamaClient, extract_clean_expression
from src.mining.hypothesis_sync import AUTO_START, HypothesisSyncManager


_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_OPENALEX_API_URL = "https://api.openalex.org/works"
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

BUILTIN_MARKET_FIELDS = {
    "close",
    "open",
    "high",
    "low",
    "volume",
    "returns",
    "vwap",
    "cap",
    "adv20",
    "sharesout",
    "split",
    "dividend",
}

DEFAULT_RESEARCH_QUERIES = [
    'cat:q-fin.PM AND ("cross-sectional" OR anomaly OR momentum OR factor)',
    'cat:q-fin.ST AND ("return predictability" OR sentiment OR volatility OR liquidity)',
    'cat:q-fin.TR AND ("short-term reversal" OR "order flow" OR microstructure)',
    'cat:q-fin.GN AND ("earnings surprise" OR "analyst revision" OR accrual OR "news sentiment")',
]

DEFAULT_OPENALEX_QUERIES = [
    "cross sectional stock returns anomaly factor momentum",
    "news sentiment equity return predictability international markets",
    "earnings revision drift idiosyncratic volatility short interest",
]


@dataclass(frozen=True)
class PaperRecord:
    paper_key: str
    source: str
    title: str
    url: str
    published_date: str
    abstract: str


def _reconstruct_openalex_abstract(inv_index: dict[str, list[int]] | None) -> str:
    if not inv_index or not isinstance(inv_index, dict):
        return ""
    pos_map: dict[int, str] = {}
    for word, positions in inv_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            pos_map[int(pos)] = str(word)
    if not pos_map:
        return ""
    return " ".join(pos_map[idx] for idx in sorted(pos_map.keys()))


def parse_arxiv_atom(xml_text: str) -> list[PaperRecord]:
    root = ET.fromstring(xml_text)
    papers: list[PaperRecord] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        title = re.sub(r"\s+", " ", entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").strip()
        summary = re.sub(r"\s+", " ", entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").strip()
        pub = (entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "")[:10]
        if not title or not summary:
            continue
        digest = hashlib.sha256((raw_id or title).encode("utf-8")).hexdigest()[:16]
        papers.append(
            PaperRecord(
                paper_key=f"arxiv:{digest}",
                source="arxiv",
                title=title,
                url=raw_id,
                published_date=pub,
                abstract=summary,
            )
        )
    return papers


def parse_openalex_works(payload: dict[str, Any]) -> list[PaperRecord]:
    papers: list[PaperRecord] = []
    for work in payload.get("results") or []:
        if not isinstance(work, dict):
            continue
        title = re.sub(r"\s+", " ", str(work.get("title") or "")).strip()
        abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        if not title or len(abstract) < 60:
            continue
        wid = str(work.get("id") or title)
        url = str(work.get("doi") or wid)
        pub = str(work.get("publication_date") or "")[:10]
        digest = hashlib.sha256(wid.encode("utf-8")).hexdigest()[:16]
        papers.append(
            PaperRecord(
                paper_key=f"openalex:{digest}",
                source="openalex",
                title=title,
                url=url,
                published_date=pub,
                abstract=abstract,
            )
        )
    return papers


class PaperHypothesisMiner:
    """Fetches quantitative papers, maps them to synced BRAIN fields via Ollama, and appends to hypothesis.md."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        validator: FastExprValidator,
        ollama: OllamaClient,
        *,
        hypothesis_path: Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.validator = validator
        self.ollama = ollama
        self.hypothesis_path = hypothesis_path or (settings.project_root / "hypothesis.md")
        self.transport = transport

    async def fetch_papers(
        self,
        *,
        custom_query: str | None = None,
        arxiv_max: int = 8,
        openalex_max: int = 6,
        offset: int = 0,
    ) -> list[PaperRecord]:
        results: list[PaperRecord] = []
        async with httpx.AsyncClient(timeout=20.0, transport=self.transport) as client:
            q_idx = (date.today().toordinal() + offset) % len(DEFAULT_RESEARCH_QUERIES)
            arxiv_q = (
                f'cat:q-fin.* AND "{custom_query}"'
                if custom_query
                else DEFAULT_RESEARCH_QUERIES[q_idx]
            )
            try:
                r_ax = await client.get(
                    _ARXIV_API_URL,
                    params={
                        "search_query": arxiv_q,
                        "start": (offset // len(DEFAULT_RESEARCH_QUERIES)) * arxiv_max,
                        "max_results": arxiv_max,
                        "sortBy": "submittedDate",
                        "sortOrder": "descending",
                    },
                )
                if r_ax.status_code == 200 and r_ax.text:
                    results.extend(parse_arxiv_atom(r_ax.text))
            except Exception:
                pass

            oa_idx = (date.today().toordinal() + offset) % len(DEFAULT_OPENALEX_QUERIES)
            oa_q = custom_query or DEFAULT_OPENALEX_QUERIES[oa_idx]
            try:
                r_oa = await client.get(
                    _OPENALEX_API_URL,
                    params={
                        "search": oa_q,
                        "filter": "has_abstract:true,from_publication_date:2022-01-01",
                        "sort": "cited_by_count:desc",
                        "per-page": openalex_max,
                        "page": 1 + (offset // len(DEFAULT_OPENALEX_QUERIES)),
                    },
                )
                if r_oa.status_code == 200 and r_oa.content:
                    results.extend(parse_openalex_works(r_oa.json()))
            except Exception:
                pass

        # Deduplicate by lowercase title
        seen_titles: set[str] = set()
        unique: list[PaperRecord] = []
        for p in results:
            key = p.title.lower()
            if key in seen_titles:
                continue
            seen_titles.add(key)
            unique.append(p)
        return unique

    async def _load_region_field_catalog(
        self,
    ) -> tuple[dict[tuple[str, str], dict[str, str]], dict[str, list[str]]]:
        """Build verified field types & least-used field lists for ASI (Power Pool) & USA (Regular)."""
        catalog: dict[tuple[str, str], dict[str, str]] = {}
        prompt_samples: dict[str, list[str]] = {}
        active_themes = await self.db.list_themes(statuses=["VERIFIED_ACTIVE"])
        asi_theme = next((t for t in active_themes if t.get("region") == "ASI"), None)

        targets: list[tuple[str, str, str, int, Any]] = []
        if self.settings.power_pool.enabled:
            targets.append(
                (
                    "POWER_POOL",
                    "ASI",
                    str(asi_theme["universe"]) if asi_theme else "MINVOL1M",
                    int(asi_theme["delay"]) if asi_theme else 1,
                    (asi_theme.get("eligible_datasets") or None) if asi_theme else None,
                )
            )
        if self.settings.regular.enabled:
            targets.append(
                (
                    "REGULAR",
                    "USA",
                    self.settings.regular.default_universes.get("USA", "TOP3000"),
                    1,
                    None,
                )
            )

        for track, region, universe, delay, ds_filter in targets:
            rows = await self.db.query_fields(
                region=region,
                delay=delay,
                universe=universe,
                field_types=["MATRIX", "VECTOR"],
                dataset_ids=ds_filter,
                limit=80,
            )
            if not rows and ds_filter:
                rows = await self.db.query_fields(
                    region=region,
                    delay=delay,
                    universe=universe,
                    field_types=["MATRIX", "VECTOR"],
                    limit=80,
                )
            used = await self.db.get_used_field_counts(region, delay)
            rows_sorted = sorted(
                rows,
                key=lambda r: (
                    used.get(str(r["field_id"]), 0),
                    -float(r.get("coverage") or 0.0),
                    str(r["field_id"]),
                ),
            )
            ft_map = {str(r["field_id"]): str(r["field_type"]).upper() for r in rows_sorted}
            for b in BUILTIN_MARKET_FIELDS:
                ft_map.setdefault(b, "MATRIX")
            catalog[(track, region)] = ft_map
            prompt_samples[f"{track}|{region}"] = [
                f"{r['field_id']}[{r['field_type']}:{r['dataset_id']}]"
                for r in rows_sorted[:24]
            ]

        return catalog, prompt_samples

    async def _synthesize_from_paper(
        self,
        paper: PaperRecord,
        *,
        catalog: dict[tuple[str, str], dict[str, str]],
        prompt_samples: dict[str, list[str]],
    ) -> list[dict[str, str]]:
        pp_fields = ", ".join(prompt_samples.get("POWER_POOL|ASI", [])[:18])
        reg_fields = ", ".join(prompt_samples.get("REGULAR|USA", [])[:18])
        prompt = (
            "You are a WorldQuant BRAIN quantitative researcher mining academic papers for tradable FastExpr alphas.\n"
            f"Paper Title: {paper.title}\n"
            f"Abstract: {paper.abstract[:900]}\n\n"
            "Map the core empirical mechanism of this paper onto ONLY the real fields below "
            "(plus built-in market fields: close, open, high, low, volume, returns, vwap, cap, adv20).\n"
            f"POWER_POOL | ASI fields (strictly <= 6 raw ops, <= 8 post-wrap ops, <= 3 unique fields, NO ts_backfill, wrap [VECTOR] fields in vec_avg(...)): {pp_fields}\n"
            f"REGULAR | USA fields (wrap [VECTOR] fields in vec_avg(...)): {reg_fields}\n\n"
            "Rules:\n"
            "- NEVER invent field names not in the lists above.\n"
            "- Output 1 to 2 distinct high-conviction ideas (prefer low-turnover or sentiment/fundamental/revision signals).\n"
            "Return STRICT JSON ONLY:\n"
            '{"ideas": [{"track": "POWER_POOL" | "REGULAR", "region": "ASI" | "USA", '
            '"expr": "<single valid FastExpr>", "hypothesis": "<1 concise sentence linking the paper to the expr>"}]}'
        )
        try:
            data = await self.ollama.chat(
                prompt,
                temperature=0.3,
                response_format="json",
            )
            raw = str((data.get("message") or {}).get("content", "")).strip()
            m = _JSON_OBJECT_RE.search(raw)
            payload = json.loads(m.group(0) if m else raw)
            raw_ideas = payload.get("ideas") or []
            if not isinstance(raw_ideas, list):
                return []
        except Exception:
            return []

        valid_ideas: list[dict[str, str]] = []
        for item in raw_ideas[:2]:
            if not isinstance(item, dict):
                continue
            track = str(item.get("track") or ("POWER_POOL" if not self.settings.regular.enabled else "REGULAR")).upper()
            if track == "REGULAR" and not self.settings.regular.enabled:
                track = "POWER_POOL"
            if track not in ("POWER_POOL", "REGULAR"):
                track = "POWER_POOL" if not self.settings.regular.enabled else "REGULAR"
            region = str(item.get("region") or ("ASI" if track == "POWER_POOL" else "USA")).upper()
            if (track, region) not in catalog:
                region = "ASI" if track == "POWER_POOL" else "USA"

            ft_map = catalog.get((track, region), {b: "MATRIX" for b in BUILTIN_MARKET_FIELDS})
            expr_raw = str(item.get("expr") or "").strip()
            clean_expr = extract_clean_expression(expr_raw)
            hyp = re.sub(r"\s+", " ", str(item.get("hypothesis") or "")).strip()
            if not clean_expr or not hyp:
                continue

            rep = self.validator.validate(clean_expr, track=track, stage=1, field_types=ft_map)
            if not rep.valid:
                continue
            if any(fid not in ft_map for fid in rep.non_grouping_fields):
                continue

            valid_ideas.append(
                {
                    "track": track,
                    "region": region,
                    "expr": clean_expr,
                    "hypothesis": hyp,
                }
            )
        return valid_ideas

    async def mine_papers(
        self,
        *,
        custom_query: str | None = None,
        limit: int | None = None,
        auto_sync: bool = True,
    ) -> dict[str, Any]:
        """Fetch unseen papers, extract verified FastExpr ideas into hypothesis.md, and optionally seed."""
        cfg = self.settings.funnel.get("paper_miner", {})
        max_papers = int(limit if limit is not None else cfg.get("daily_limit", 3))
        arxiv_n = int(cfg.get("arxiv_per_query", 8))
        openalex_n = int(cfg.get("openalex_per_query", 6))

        syncer = HypothesisSyncManager(
            self.settings,
            self.db,
            self.validator,
            ollama=self.ollama,
            hypothesis_path=self.hypothesis_path,
        )
        syncer.ensure_file_exists()

        mined_offset = len(await self.db.list_mined_papers(limit=100))
        papers = await self.fetch_papers(
            custom_query=custom_query,
            arxiv_max=arxiv_n,
            openalex_max=openalex_n,
            offset=mined_offset,
        )
        if not papers:
            return {"papers_scanned": 0, "papers_mined": 0, "ideas_appended": 0, "sims_enqueued": 0}

        catalog, prompt_samples = await self._load_region_field_catalog()
        existing_text = self.hypothesis_path.read_text(encoding="utf-8")
        existing_hashes: set[str] = set()
        for line in existing_text.splitlines():
            m_bt = re.search(r"\]\s*([^:\n]+?)\s*::", line)
            if m_bt:
                expr_part = m_bt.group(1).strip().strip("`")
                try:
                    existing_hashes.add(canonicalize(expr_part).canonical_abs_hash)
                except Exception:
                    pass

        papers_mined = 0
        appended_lines: list[str] = []
        for paper in papers:
            if papers_mined >= max_papers:
                break
            if await self.db.is_paper_mined(paper.paper_key):
                continue

            ideas = await self._synthesize_from_paper(
                paper, catalog=catalog, prompt_samples=prompt_samples
            )
            kept_for_paper = 0
            short_title = (paper.title[:58] + "...") if len(paper.title) > 61 else paper.title
            for idea in ideas:
                c_hash = canonicalize(idea["expr"]).canonical_abs_hash
                if c_hash in existing_hashes:
                    continue
                existing_hashes.add(c_hash)
                appended_lines.append(
                    f"- [ ] [{idea['track']} | {idea['region']}] {idea['expr']} :: "
                    f"[Paper: {short_title}] {idea['hypothesis']}"
                )
                kept_for_paper += 1

            await self.db.record_mined_paper(
                {
                    "paper_key": paper.paper_key,
                    "source": paper.source,
                    "title": paper.title,
                    "url": paper.url,
                    "published_date": paper.published_date,
                    "abstract_excerpt": paper.abstract,
                    "hypotheses_generated": kept_for_paper,
                }
            )
            papers_mined += 1

        if appended_lines:
            cur_text = self.hypothesis_path.read_text(encoding="utf-8")
            block = "\n".join(appended_lines)
            if AUTO_START in cur_text:
                pre, post = cur_text.split(AUTO_START, 1)
                new_text = pre.rstrip() + "\n" + block + "\n\n" + AUTO_START + post
            else:
                new_text = cur_text.rstrip() + "\n" + block + "\n"
            self.hypothesis_path.write_text(new_text, encoding="utf-8")

        sims_enqueued = 0
        if auto_sync:
            sync_res = await syncer.sync(refresh_summary=True)
            sims_enqueued = int(sync_res.get("user_sims_enqueued", 0))

        return {
            "papers_scanned": len(papers),
            "papers_mined": papers_mined,
            "ideas_appended": len(appended_lines),
            "sims_enqueued": sims_enqueued,
        }
