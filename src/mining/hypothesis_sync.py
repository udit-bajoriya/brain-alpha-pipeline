"""Two-way synchronization between project hypothesis.md (user ideas + auto summary) and Postgres."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.ast_engine.canonicalizer import canonicalize, compute_settings_hash
from src.ast_engine.expander import BlueprintExpander
from src.ast_engine.parser import parse_expr
from src.ast_engine.validator import FastExprValidator
from src.config import PipelineSettings
from src.db.postgres import Database
from src.llm.ollama_client import OllamaClient, extract_clean_expression


AUTO_START = "<!-- PIPELINE:AUTO_GENERATED_START -->"
AUTO_END = "<!-- PIPELINE:AUTO_GENERATED_END -->"

_PENDING_RE = re.compile(r"^(\s*-\s*\[\s\]\s+)(.+?)\s*$")
_TAG_PREFIX_RE = re.compile(r"^\[([^\]]+)\]\s*(.+)$")
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_SLUG_RE = re.compile(r"[^a-z0-9]+")

_DEFAULT_HEADER = """# Alpha Hypotheses & Ideas

Add your own alpha ideas or FastExpr templates below using `- [ ] ...` bullets.
The live worker checks this file automatically, converts pending `[ ]` ideas into validated Stage 1 blueprints & simulations, marks them `[x]`, and updates the pipeline summary below without overwriting your notes.

Format examples:
- `[POWER_POOL | ASI] group_rank(ts_zscore({f1}, 20), country) :: Country-neutral news sentiment momentum`
- `[REGULAR | USA] Test whether 20-day news surprise divided by 60-day volatility predicts short-term reversal`

## User Ideas & Hypotheses
"""


def _slugify(text: str, max_len: int = 36) -> str:
    slug = _SLUG_RE.sub("_", text.lower()).strip("_")
    return (slug[:max_len].strip("_") or "custom_idea")


def parse_user_idea_line(raw_line: str) -> dict[str, Any]:
    """Parse optional [TRACK | REGION] tags and inline expression from a `- [ ] ...` line."""
    body = raw_line.strip()
    track: str | None = None
    region: str | None = None

    m_tag = _TAG_PREFIX_RE.match(body)
    if m_tag:
        tag_text = m_tag.group(1).upper()
        body = m_tag.group(2).strip()
        for part in re.split(r"[,|/\s]+", tag_text):
            if part in ("REGULAR", "REG"):
                track = "REGULAR"
            elif part in ("POWER_POOL", "POWERPOOL", "PP"):
                track = "POWER_POOL"
            elif part in ("USA", "ASI", "EUR", "GLB", "IND", "JPN", "CHN"):
                region = part

    expr_candidate: str | None = None
    hypothesis_text = body

    if "::" in body:
        left, right = body.split("::", 1)
        expr_candidate = left.strip().strip("`").strip()
        hypothesis_text = right.strip() or body
    else:
        bt = _BACKTICK_RE.search(body)
        if bt:
            expr_candidate = bt.group(1).strip()

    if expr_candidate is None and "(" in body and ")" in body:
        try:
            test_expr = re.sub(r"\{[a-zA-Z0-9_]+\}", "close", body)
            parse_expr(test_expr)
            expr_candidate = body
        except Exception:
            expr_candidate = None

    return {
        "raw_body": raw_line.strip(),
        "track": track,
        "region": region,
        "expr_candidate": expr_candidate,
        "hypothesis": hypothesis_text,
    }


class HypothesisSyncManager:
    """Ingests pending user ideas from hypothesis.md and refreshes live pipeline findings."""

    def __init__(
        self,
        settings: PipelineSettings,
        db: Database,
        validator: FastExprValidator,
        ollama: OllamaClient | None = None,
        *,
        hypothesis_path: Path | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.validator = validator
        self.ollama = ollama
        self.path = hypothesis_path or (settings.project_root / "hypothesis.md")

    def ensure_file_exists(self) -> None:
        if not self.path.exists():
            content = f"{_DEFAULT_HEADER}\n{AUTO_START}\n{AUTO_END}\n"
            self.path.write_text(content, encoding="utf-8")

    async def _synthesize_idea_with_ollama(
        self,
        *,
        idea_text: str,
        track: str,
        region: str,
        universe: str,
        delay: int,
        field_sample: list[dict[str, Any]],
    ) -> tuple[str, str, dict[str, Any]] | None:
        if self.ollama is None:
            return None
        sample_str = ", ".join(
            f"{f['field_id']}({f['field_type']})" for f in field_sample[:20]
        )
        constraints = (
            f"POWER_POOL strict limits: post-wrap ops <= {self.settings.power_pool.max_ops_post_wrap}, "
            f"unique fields <= {self.settings.power_pool.max_unique_fields}, NO ts_backfill/group_backfill."
            if track == "POWER_POOL"
            else "REGULAR FastExpr: single valid expression, no semicolons/assignments."
        )
        prompt = (
            "Convert the user's alpha research hypothesis into a WorldQuant BRAIN FastExpr blueprint.\n"
            f"Track: {track} | Region: {region} | Universe: {universe} | Delay: {delay}\n"
            f"Available sample fields: {sample_str}\n"
            f"Constraints: {constraints}\n"
            f"User hypothesis: {idea_text}\n\n"
            "Return STRICT JSON ONLY:\n"
            '{"template_family": "<short_snake_name>", '
            '"template_expr": "<FastExpr using either valid fields above or {f1}/{d1} placeholders>", '
            '"hypothesis": "<concise 1-sentence hypothesis>", '
            '"slots": {"f1": {"types": ["MATRIX", "VECTOR"], "limit": 15}, "d1": [10, 20, 60]}}'
        )
        try:
            data = await self.ollama.chat(
                prompt,
                temperature=self.ollama.repair_temperature,
                response_format="json",
            )
            raw = str((data.get("message") or {}).get("content", "")).strip()
            m = _JSON_OBJECT_RE.search(raw)
            payload = json.loads(m.group(0) if m else raw)
            tpl_expr = str(payload.get("template_expr", "")).strip().rstrip(";")
            if not tpl_expr:
                return None
            fam = _slugify(str(payload.get("template_family") or idea_text))
            slots = payload.get("slots") if isinstance(payload.get("slots"), dict) else {}
            return fam, tpl_expr, slots
        except Exception:
            return None

    async def _ingest_single_idea(
        self,
        parsed: dict[str, Any],
        active_themes: list[dict[str, Any]],
    ) -> tuple[str, int] | None:
        pp_theme = next((t for t in active_themes if t.get("region") == (parsed["region"] or t.get("region"))), None)
        track = parsed["track"] or ("POWER_POOL" if parsed["region"] == "ASI" and pp_theme else "REGULAR")
        if track == "POWER_POOL" and pp_theme:
            region = str(pp_theme["region"])
            universe = str(pp_theme["universe"])
            delay = int(pp_theme["delay"])
            theme_id = pp_theme["theme_id"]
            theme_datasets = pp_theme.get("eligible_datasets") or []
            req_neut = pp_theme.get("required_neutralization")
        else:
            region = parsed["region"] or ("ASI" if track == "POWER_POOL" else "USA")
            universe = self.settings.regular.default_universes.get(region, "TOP3000")
            delay = 1
            theme_id = None
            theme_datasets = []
            req_neut = None

        field_pool = await self.db.query_fields(
            region=region,
            delay=delay,
            universe=universe,
            dataset_ids=theme_datasets or None,
            limit=30,
        )
        if not field_pool and theme_datasets:
            field_pool = await self.db.query_fields(
                region=region, delay=delay, universe=universe, limit=30
            )
        if not field_pool:
            field_pool = [{"field_id": "close", "field_type": "MATRIX", "coverage": 1.0}]

        tpl_family = f"user_{_slugify(parsed['hypothesis'])}"
        tpl_expr = parsed["expr_candidate"]
        slots: dict[str, Any] = {}

        if tpl_expr is None:
            synth = await self._synthesize_idea_with_ollama(
                idea_text=parsed["hypothesis"],
                track=track,
                region=region,
                universe=universe,
                delay=delay,
                field_sample=field_pool,
            )
            if synth is None:
                return None
            tpl_family, tpl_expr, slots = synth
            tpl_family = f"user_{tpl_family}"

        # Normalize placeholders vs concrete expression
        placeholders = set(re.findall(r"\{([a-zA-Z0-9_]+)\}", tpl_expr))
        s1_matrix = self.settings.funnel.get("stage1_matrix", {})
        s1_neuts = (
            [str(req_neut)]
            if req_neut
            else list((s1_matrix.get("neutralizations_by_region") or {}).get(region, ["SUBINDUSTRY"]))
        )
        s1_univs = list((s1_matrix.get("universes_by_region") or {}).get(region, [universe]))

        used_datasets = sorted({str(f.get("dataset_id", "")) for f in field_pool[:5] if f.get("dataset_id")})

        if not placeholders:
            clean_expr = extract_clean_expression(tpl_expr) or tpl_expr
            rep = self.validator.validate(clean_expr, track=track, stage=1)
            if not rep.valid:
                return None

            bp_id = await self.db.insert_blueprint(
                {
                    "track": track,
                    "template_family": tpl_family,
                    "template_expr": clean_expr,
                    "hypothesis": parsed["hypothesis"],
                    "region": region,
                    "universe": universe,
                    "delay": delay,
                    "dataset_ids": used_datasets,
                    "theme_id": theme_id,
                }
            )
            canon = canonicalize(clean_expr)
            enqueued = 0
            for univ_val in s1_univs:
                for neut_val in s1_neuts:
                    s_json = {
                        **self.settings.simulation_defaults,
                        "region": region,
                        "universe": univ_val,
                        "delay": delay,
                        "neutralization": neut_val,
                    }
                    sid = await self.db.enqueue_simulation(
                        {
                            "blueprint_id": bp_id,
                            "track": track,
                            "stage": 1,
                            "theme_id": theme_id,
                            "raw_expr": clean_expr,
                            "canonical_abs_hash": canon.canonical_abs_hash,
                            "sign_bit": canon.sign_bit,
                            "settings_hash": compute_settings_hash(s_json),
                            "settings_json": s_json,
                            "op_count_post_wrap": rep.op_count_post_wrap,
                            "unique_field_count_post_wrap": rep.unique_field_count_post_wrap,
                        }
                    )
                    if sid is not None:
                        enqueued += 1
            return tpl_family, enqueued

        # Expand template placeholders
        built_slots: dict[str, Any] = {}
        fields_by_slot: dict[str, list[dict[str, Any]]] = {}
        for ph in sorted(placeholders):
            if ph.startswith("d"):
                built_slots[ph] = (
                    slots[ph] if isinstance(slots.get(ph), list) else [10, 20, 60]
                )
            elif ph.startswith("grp"):
                built_slots[ph] = (
                    slots[ph]
                    if isinstance(slots.get(ph), list)
                    else ["subindustry", "industry", "sector"]
                )
            else:
                built_slots[ph] = {"types": ["MATRIX", "VECTOR"], "limit": 12}
                fields_by_slot[ph] = field_pool[:12]

        expander = BlueprintExpander(self.validator, self.settings.simulation_defaults)
        probe_cands = expander.expand_blueprint(
            blueprint_id=None,
            track=track,
            template_expr=tpl_expr,
            region=region,
            universe=universe,
            delay=delay,
            slots=built_slots,
            fields_by_slot=fields_by_slot,
            theme_id=theme_id,
            neutralizations=s1_neuts,
            universes=s1_univs,
            max_candidates=9,
        )
        if not probe_cands:
            return None

        bp_id = await self.db.insert_blueprint(
            {
                "track": track,
                "template_family": tpl_family,
                "template_expr": tpl_expr,
                "hypothesis": parsed["hypothesis"],
                "region": region,
                "universe": universe,
                "delay": delay,
                "dataset_ids": used_datasets,
                "theme_id": theme_id,
            }
        )
        enqueued = 0
        for cand in probe_cands:
            sid = await self.db.enqueue_simulation(
                {
                    "blueprint_id": bp_id,
                    "track": cand.track,
                    "stage": 1,
                    "theme_id": cand.theme_id,
                    "raw_expr": cand.raw_expr,
                    "canonical_abs_hash": cand.canonical_abs_hash,
                    "sign_bit": cand.sign_bit,
                    "settings_hash": cand.settings_hash,
                    "settings_json": cand.settings_json,
                    "op_count_post_wrap": cand.op_count_post_wrap,
                    "unique_field_count_post_wrap": cand.unique_field_count_post_wrap,
                }
            )
            if sid is not None:
                enqueued += 1
        return tpl_family, enqueued

    async def ingest_user_ideas(self) -> int:
        """Scan user lines above AUTO_START for pending `- [ ]` ideas and enqueue them."""
        self.ensure_file_exists()
        text = self.path.read_text(encoding="utf-8")
        if AUTO_START in text:
            user_part, rest = text.split(AUTO_START, 1)
            auto_part = AUTO_START + rest
        else:
            user_part = text.rstrip() + "\n\n"
            auto_part = f"{AUTO_START}\n{AUTO_END}\n"

        lines = user_part.splitlines()
        pending_indices = [
            idx for idx, ln in enumerate(lines) if _PENDING_RE.match(ln)
        ]
        if not pending_indices:
            return 0

        active_themes = await self.db.list_themes(statuses=["VERIFIED_ACTIVE"])
        seeded_total = 0
        changed = False

        for idx in pending_indices:
            m = _PENDING_RE.match(lines[idx])
            if not m:
                continue
            parsed = parse_user_idea_line(m.group(2))
            outcome = await self._ingest_single_idea(parsed, active_themes)
            if outcome is None:
                continue
            fam, cnt = outcome
            lines[idx] = f"- [x] {m.group(2)} *(seeded: `{fam}`, {cnt} sims)*"
            seeded_total += cnt
            changed = True

        if changed:
            new_user_part = "\n".join(lines).rstrip() + "\n\n"
            self.path.write_text(new_user_part + auto_part, encoding="utf-8")
        return seeded_total

    async def refresh_auto_summary(self) -> bool:
        """Update the auto-generated summary inside hypothesis.md if contents changed."""
        self.ensure_file_exists()
        text = self.path.read_text(encoding="utf-8")
        if AUTO_START in text and AUTO_END in text:
            prefix, remainder = text.split(AUTO_START, 1)
            _, suffix = remainder.split(AUTO_END, 1)
        else:
            prefix = text.rstrip() + "\n\n"
            suffix = "\n"

        s1_q = await self.db.count_queued_simulations(stage=1)
        s2_q = await self.db.count_queued_simulations(stage=2)
        s3_q = await self.db.count_queued_simulations(stage=3)
        bps = await self.db.list_blueprints_with_stats(limit=30)
        critic_eps = await self.db.list_recent_critic_episodes(limit=10)
        mined_papers = await self.db.list_mined_papers(limit=8)
        vault = await self.db.list_staging_vault(status="CANDIDATE")
        theme_held = await self.db.list_staging_vault(status="THEME_HOLD")

        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        out: list[str] = [
            AUTO_START,
            "## Pipeline Hypotheses, Findings & Learnings *(Auto-Updated)*",
            f"- **Queue Snapshot:** Stage 1 `QUEUED={s1_q}` | Stage 2 `QUEUED={s2_q}` | Stage 3 `QUEUED={s3_q}` | Staging Vault=`{len(vault)}` | Theme-Hold=`{len(theme_held)}` *(refreshed: {now_str})*",
            "",
            "### Active Blueprints & Hypotheses (Top / Recent)",
            "| Track | Region | Family | Hypothesis | Template Expr | Completed | Best Sharpe |",
            "| :--- | :--- | :--- | :--- | :--- | :---: | :---: |",
        ]
        for bp in bps:
            best_sr = f"{float(bp['best_sharpe']):.2f}" if bp.get("best_sharpe") is not None else "—"
            hyp = str(bp.get("hypothesis") or "").replace("|", "/").replace("\n", " ")[:110]
            expr = str(bp.get("template_expr") or "").replace("|", "/").replace("`", "'")[:70]
            out.append(
                f"| `{bp['track']}` | `{bp['region']}` | `{bp['template_family']}` | {hyp} | `{expr}` | {bp.get('completed_sims', 0)}/{bp.get('total_sims', 0)} | {best_sr} |"
            )

        out.extend(
            [
                "",
                "### Ollama Stage 3 Critic Learnings",
            ]
        )
        if critic_eps:
            out.extend(
                [
                    "| Track | Failures | Strategy | Child Repair | Parent -> Child (Sharpe / TO) | Reward |",
                    "| :--- | :--- | :--- | :--- | :--- | :---: |",
                ]
            )
            for ep in critic_eps:
                c_expr = str(ep.get("child_expr") or "").replace("|", "/").replace("`", "'")[:65]
                p_sr = f"{float(ep['parent_sharpe']):.2f}" if ep.get("parent_sharpe") is not None else "—"
                c_sr = f"{float(ep['child_sharpe']):.2f}" if ep.get("child_sharpe") is not None else "pending"
                p_to = f"{float(ep['parent_turnover']):.2f}" if ep.get("parent_turnover") is not None else "—"
                c_to = f"{float(ep['child_turnover']):.2f}" if ep.get("child_turnover") is not None else "—"
                rew = f"{float(ep['reward']):+.2f}" if ep.get("reward") is not None else "pending"
                out.append(
                    f"| `{ep['track']}` | `{ep['failure_signature']}` | `{ep['strategy_tag']}` | `{c_expr}` | {p_sr}->{c_sr} / {p_to}->{c_to} | {rew} |"
                )
        else:
            out.append("_No critic episodes recorded yet._")

        out.extend(["", "### Recently Mined Research Papers"])
        if mined_papers:
            out.extend(
                [
                    "| Source | Date | Title | Seeds |",
                    "| :--- | :--- | :--- | :---: |",
                ]
            )
            for mp in mined_papers:
                title = str(mp.get("title") or "").replace("|", "/").replace("\n", " ")[:90]
                url = mp.get("url") or ""
                title_cell = f"[{title}]({url})" if url else title
                out.append(
                    f"| `{mp['source']}` | {mp.get('published_date') or '—'} | {title_cell} | {mp.get('hypotheses_generated', 0)} |"
                )
        else:
            out.append("_No papers mined yet._")

        out.extend(["", "### Staging Vault Candidates"])
        if vault:
            for item in vault[:15]:
                rat = str(item.get("rationale_text") or "Pending rationale").replace("\n", " ")[:180]
                out.append(
                    f"- **{item.get('brain_alpha_id') or item['sim_id']}** (`{item['dual_class_flag']}`, status=`{item['status']}`): {rat}"
                )
        else:
            out.append("_No alphas promoted to Staging Vault yet._")

        out.extend(["", "### Theme-Hold Alphas (Ready for Future Themes)"])
        if theme_held:
            out.extend(
                [
                    "| Alpha ID | Region | Track | Sharpe | Fitness | Turnover | Expression |",
                    "| :--- | :---: | :--- | :---: | :---: | :---: | :--- |",
                ]
            )
            for item in theme_held[:15]:
                expr_s = str(item.get("raw_expr") or "").replace("|", "/").replace("`", "'")[:65]
                sr_s = f"{float(item['sharpe']):.2f}" if item.get("sharpe") is not None else "—"
                fit_s = f"{float(item['fitness']):.2f}" if item.get("fitness") is not None else "—"
                to_s = f"{float(item['turnover']):.2f}" if item.get("turnover") is not None else "—"
                out.append(
                    f"| **{item.get('brain_alpha_id') or item['sim_id']}** | `{item.get('region') or '—'}` | `{item['track']}` | {sr_s} | {fit_s} | {to_s} | `{expr_s}` |"
                )
        else:
            out.append("_No theme-held alphas yet._")

        out.append(AUTO_END)
        new_block = "\n".join(out)
        new_text = prefix + new_block + suffix

        # Avoid rewriting disk when only the timestamp changed so worker file-watch mtime stays clean
        norm_old = re.sub(r"\*\(refreshed: [^)]+\)\*", "", text)
        norm_new = re.sub(r"\*\(refreshed: [^)]+\)\*", "", new_text)
        if norm_old == norm_new:
            return False
        self.path.write_text(new_text, encoding="utf-8")
        return True

    async def sync(self, *, refresh_summary: bool = True) -> dict[str, Any]:
        """Run full two-way sync: ingest user `- [ ]` ideas first, then refresh auto summary."""
        user_sims = await self.ingest_user_ideas()
        summary_updated = await self.refresh_auto_summary() if (refresh_summary or user_sims > 0) else False
        return {"user_sims_enqueued": user_sims, "summary_updated": summary_updated}
