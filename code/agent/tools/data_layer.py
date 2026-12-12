"""Deterministic, as_of-gated data layer over the challenge SQLite and CSV files."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any


def _latest_by_key(
    rows: list[dict[str, Any]],
    key_fields: tuple[str, ...],
    order_fields: tuple[str, ...],
) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Select the single latest snapshot per group using deterministic descending order."""
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row[k] for k in key_fields)
        prev = grouped.get(key)
        if prev is None:
            grouped[key] = row
            continue
        cur_ord = tuple(str(row.get(f) or "") for f in order_fields)
        prev_ord = tuple(str(prev.get(f) or "") for f in order_fields)
        if cur_ord > prev_ord:
            grouped[key] = row
    return grouped


class DataStore:
    """In-memory indexed view of dataset/ SQLite databases, briefs, and request CSVs."""

    def __init__(
        self,
        dataset_dir: str | Path = "dataset",
        parsed_briefs_path: str | Path | None = None,
        creative_cards_dir: str | Path | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.parsed_briefs_path = (
            Path(parsed_briefs_path)
            if parsed_briefs_path
            else Path(__file__).resolve().parents[2] / "creative_cards" / "parsed_briefs.json"
        )
        self.creative_cards_dir = (
            Path(creative_cards_dir)
            if creative_cards_dir
            else Path(__file__).resolve().parents[2] / "creative_cards" / "cards"
        )

        self.ads_by_id: dict[str, dict[str, Any]] = {}
        self.ads_by_campaign: dict[str, list[dict[str, Any]]] = {}
        self.scopes_by_id: dict[str, dict[str, Any]] = {}
        self.scopes_by_case: dict[str, list[dict[str, Any]]] = {}
        self.peer_scopes_by_id: dict[str, dict[str, Any]] = {}
        self.ad_limits_all: list[dict[str, Any]] = []
        self.ad_limits_by_scope: dict[str, list[dict[str, Any]]] = {}
        self.deliveries_by_id: dict[str, dict[str, Any]] = {}
        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = {}
        self.deliveries_by_ad: dict[str, list[dict[str, Any]]] = {}
        self.outcome_reports_by_delivery: dict[str, list[dict[str, Any]]] = {}
        self.secondary_reports_by_delivery: dict[str, list[dict[str, Any]]] = {}
        self.ab_tests_all: list[dict[str, Any]] = []
        self.video_segments_by_delivery: dict[str, list[dict[str, Any]]] = {}
        self.briefs_by_campaign: dict[str, dict[str, Any]] = {}
        self.parsed_briefs: dict[str, dict[str, Any]] = {}
        self._load_all()

    def _read_sqlite(self, filename: str, table: str) -> list[dict[str, Any]]:
        db_path = self.dataset_dir / filename
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
        finally:
            con.close()

    def _load_all(self) -> None:
        for row in self._read_sqlite("ads.sqlite", "ads"):
            self.ads_by_id[row["ad_id"]] = row
            self.ads_by_campaign.setdefault(row["campaign_id"], []).append(row)

        for row in self._read_sqlite("case_scopes.sqlite", "case_scopes"):
            self.scopes_by_id[row["scope_id"]] = row
            if row["case_id"]:
                self.scopes_by_case.setdefault(row["case_id"], []).append(row)
            else:
                self.peer_scopes_by_id[row["scope_id"]] = row

        for row in self._read_sqlite("ad_limits.sqlite", "ad_limits"):
            self.ad_limits_all.append(row)
            self.ad_limits_by_scope.setdefault(row["scope_id"], []).append(row)

        for row in self._read_sqlite("delivery_report.sqlite", "delivery_report"):
            self.deliveries_by_id[row["delivery_id"]] = row
            self.deliveries_by_scope.setdefault(row["scope_id"], []).append(row)
            self.deliveries_by_ad.setdefault(row["ad_id"], []).append(row)

        for row in self._read_sqlite("outcome_reports.sqlite", "outcome_reports"):
            self.outcome_reports_by_delivery.setdefault(row["delivery_id"], []).append(row)

        for row in self._read_sqlite("secondary_reports.sqlite", "secondary_reports"):
            self.secondary_reports_by_delivery.setdefault(row["delivery_id"], []).append(row)

        self.ab_tests_all = self._read_sqlite("ab_tests.sqlite", "ab_tests")

        for row in self._read_sqlite("video_segment_metrics.sqlite", "video_segment_metrics"):
            self.video_segments_by_delivery.setdefault(row["delivery_id"], []).append(row)

        briefs_dir = self.dataset_dir / "campaign_briefs"
        for md_path in sorted(briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            cid = None
            for line in text.splitlines():
                if "Campaign ID" in line and "`" in line:
                    parts = line.split("`")
                    if len(parts) >= 2:
                        cid = parts[1].strip()
                        break
            if cid:
                self.briefs_by_campaign[cid] = {
                    "campaign_id": cid,
                    "filename": md_path.name,
                    "raw_markdown": text,
                }

        if self.parsed_briefs_path.exists():
            self.parsed_briefs = json.loads(self.parsed_briefs_path.read_text(encoding="utf-8"))

    def load_requests(self, csv_filename: str = "marketing_requests.csv") -> list[dict[str, Any]]:
        path = Path(csv_filename)
        if not path.is_absolute():
            candidate = self.dataset_dir / csv_filename
            path = candidate if candidate.exists() else path
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["budget_usd"] = float(r["budget_usd"])
            r["secondary_limit_pct"] = float(r["secondary_limit_pct"])
            r["outcome_value_usd"] = float(r["outcome_value_usd"]) if r.get("outcome_value_usd") else None
            r["incentive_cost_usd"] = float(r["incentive_cost_usd"]) if r.get("incentive_cost_usd") else None
        return rows

    def get_request(self, case_id: str, csv_filename: str = "marketing_requests.csv") -> dict[str, Any]:
        for r in self.load_requests(csv_filename):
            if r["case_id"] == case_id:
                return r
        raise KeyError(f"Unknown case_id={case_id!r} in {csv_filename}")

    def get_brief(self, campaign_id: str) -> dict[str, Any]:
        raw = self.briefs_by_campaign.get(campaign_id, {})
        parsed = self.parsed_briefs.get(campaign_id)
        return {
            "campaign_id": campaign_id,
            "filename": raw.get("filename"),
            "raw_markdown": raw.get("raw_markdown", ""),
            "parsed": parsed,
        }

    def list_scopes(self, case_id: str, campaign_id: str | None = None) -> dict[str, Any]:
        case_scopes = [
            dict(s) for s in self.scopes_by_case.get(case_id, [])
        ]
        case_scopes.sort(key=lambda s: s["scope_id"])

        peer_scopes: list[dict[str, Any]] = []
        if campaign_id:
            peer_ad_ids = {
                a["ad_id"]
                for a in self.ads_by_campaign.get(campaign_id, [])
                if a["ad_source"] == "peer"
            }
            seen_scope_ids: set[str] = set()
            for ad_id in sorted(peer_ad_ids):
                for d in self.deliveries_by_ad.get(ad_id, []):
                    sid = d["scope_id"]
                    if sid in self.peer_scopes_by_id and sid not in seen_scope_ids:
                        seen_scope_ids.add(sid)
                        peer_scopes.append(dict(self.peer_scopes_by_id[sid]))
            peer_scopes.sort(key=lambda s: s["scope_id"])

        return {"case_scopes": case_scopes, "peer_scopes": peer_scopes}

    def get_ad_limits(self, case_id: str, as_of: str) -> list[dict[str, Any]]:
        """Return the active limit snapshot in force at as_of per (scope_id, ad_id)."""
        case_scope_ids = {s["scope_id"] for s in self.scopes_by_case.get(case_id, [])}
        valid_rows: list[dict[str, Any]] = []
        for sid in case_scope_ids:
            for row in self.ad_limits_by_scope.get(sid, []):
                if row["reported_on"] <= as_of and row["effective_on"] <= as_of:
                    valid_rows.append(row)
        latest = _latest_by_key(
            valid_rows,
            key_fields=("scope_id", "ad_id"),
            order_fields=("reported_on", "effective_on", "limit_id"),
        )
        return sorted(latest.values(), key=lambda r: (r["scope_id"], r["ad_id"]))

    def get_creative_card(self, ad_id: str) -> dict[str, Any] | None:
        card_path = self.creative_cards_dir / f"{ad_id}.json"
        if card_path.exists():
            return json.loads(card_path.read_text(encoding="utf-8"))
        return None

    def get_campaign_ads(self, campaign_id: str) -> list[dict[str, Any]]:
        ads = []
        for row in self.ads_by_campaign.get(campaign_id, []):
            item = dict(row)
            card = self.get_creative_card(row["ad_id"])
            if card:
                item["creative_card_summary"] = {
                    "media_type": card.get("media_type"),
                    "spoken_language": card.get("spoken_language"),
                    "text_language": card.get("text_language"),
                    "summary": card.get("summary"),
                }
            ads.append(item)
        return sorted(ads, key=lambda a: (a["ad_source"], a["ad_id"]))

    def get_latest_outcome_reports(
        self, delivery_id: str, as_of: str
    ) -> list[dict[str, Any]]:
        rows = [
            r
            for r in self.outcome_reports_by_delivery.get(delivery_id, [])
            if r["reported_on"] <= as_of
        ]
        latest = _latest_by_key(
            rows,
            key_fields=("delivery_id", "event"),
            order_fields=("reported_on", "report_id"),
        )
        return sorted(latest.values(), key=lambda r: (r["stage"], r["event"]))

    def get_latest_secondary_reports(
        self, delivery_id: str, as_of: str
    ) -> list[dict[str, Any]]:
        rows = [
            r
            for r in self.secondary_reports_by_delivery.get(delivery_id, [])
            if r["reported_on"] <= as_of
        ]
        latest = _latest_by_key(
            rows,
            key_fields=("delivery_id", "metric"),
            order_fields=("reported_on", "report_id"),
        )
        return sorted(latest.values(), key=lambda r: r["metric"])

    def build_baseline_bundle(
        self, case_id: str, csv_filename: str = "marketing_requests.csv"
    ) -> dict[str, Any]:
        """Pre-bundled context delivered to the planner before Turn 1 (0 LLM tool calls)."""
        req = self.get_request(case_id, csv_filename=csv_filename)
        cid = req["campaign_id"]
        as_of = req["as_of"]
        return {
            "request": req,
            "brief": self.get_brief(cid),
            "scopes": self.list_scopes(case_id, campaign_id=cid),
            "ad_limits": self.get_ad_limits(case_id, as_of),
            "campaign_ads": self.get_campaign_ads(cid),
        }
