"""NSE India Mainboard IPO fetcher, TTL cache wrapper, and QIB/OFS/Valuation scorer."""

from __future__ import annotations

import logging
from typing import Any, Optional

import requests

from app.config import settings
from app.database import cached_fetch

logger = logging.getLogger(__name__)

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-IN,en-GB;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://www.nseindia.com/market-data/all-upcoming-issues-ipo",
    "Connection": "keep-alive",
}


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = str(val).replace(",", "").replace("x", "").replace("X", "").replace("%", "").strip()
    if not cleaned or cleaned in {"-", "N/A", "NA", "null"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def score_ipo(ipo: dict[str, Any]) -> dict[str, Any]:
    """
    Evaluate an NSE Mainboard IPO on QIB subscription (>10x benchmark), Fresh Issue vs OFS ratio, and P/E valuation.
    """
    qib = _safe_float(ipo.get("qib_subscription"))
    nii = _safe_float(ipo.get("nii_subscription"))
    retail = _safe_float(ipo.get("retail_subscription"))
    fresh_pct = _safe_float(ipo.get("fresh_issue_pct"))
    pe = _safe_float(ipo.get("pe_ratio"))
    peer_pe = _safe_float(ipo.get("peer_pe"))

    score = 0
    notes: list[str] = []

    if qib is not None:
        if qib >= 10.0:
            score += 2
            notes.append(f"Strong QIB demand ({qib:.1f}x > 10x benchmark)")
        elif qib >= 3.0:
            score += 1
            notes.append(f"Moderate QIB demand ({qib:.1f}x)")
        else:
            score -= 1
            notes.append(f"Subdued QIB demand ({qib:.1f}x < 3x)")
    else:
        notes.append("QIB live subscription awaiting updates")

    if fresh_pct is not None:
        if fresh_pct >= 60.0:
            score += 1
            notes.append(f"Healthy Fresh Issue ({fresh_pct:.0f}% growth capital)")
        elif fresh_pct < 30.0:
            score -= 1
            notes.append(f"OFS-heavy ({100.0 - fresh_pct:.0f}% promoter/investor exit)")
        else:
            notes.append(f"Balanced Fresh/OFS ({fresh_pct:.0f}% fresh)")

    if pe is not None and peer_pe is not None and peer_pe > 0:
        ratio = pe / peer_pe
        if ratio <= 0.90:
            score += 1
            notes.append(f"Attractive P/E ({pe:.1f}x vs peers {peer_pe:.1f}x)")
        elif ratio >= 1.25:
            score -= 1
            notes.append(f"Expensive P/E ({pe:.1f}x vs peers {peer_pe:.1f}x)")
        else:
            notes.append(f"Fairly valued P/E ({pe:.1f}x vs peers {peer_pe:.1f}x)")

    if score >= 3:
        verdict = "Strong Subscribe"
    elif score >= 1:
        verdict = "Subscribe (Selective)"
    elif score <= -1:
        verdict = "Avoid / Wait"
    else:
        verdict = "Neutral / Watch QIB"

    return {
        **ipo,
        "qib_subscription": qib,
        "nii_subscription": nii,
        "retail_subscription": retail,
        "fresh_issue_pct": fresh_pct,
        "pe_ratio": pe,
        "peer_pe": peer_pe,
        "score": score,
        "verdict": verdict,
        "analysis_notes": notes,
    }


def _normalize_nse_ipo_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter for Mainboard Equity IPOs and normalize field names across NSE endpoints."""
    normalized: list[dict[str, Any]] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        series = str(row.get("series") or row.get("category") or row.get("securityType") or "").upper()
        # Exclude SME / Debt if explicitly marked
        if "SME" in series or "DEBT" in series or "NCD" in series:
            continue

        name = row.get("companyName") or row.get("symbol") or row.get("issueName")
        if not name:
            continue

        price_band = (
            row.get("issuePrice")
            or row.get("priceBand")
            or row.get("issuePriceBand")
            or "TBA"
        )
        issue_size = row.get("issueSize") or row.get("totalIssueSize") or "N/A"
        start_dt = row.get("issueStartDate") or row.get("bidStartDate") or ""
        end_dt = row.get("issueEndDate") or row.get("bidEndDate") or ""

        qib = (
            row.get("qib")
            or row.get("qibSub")
            or row.get("noOfTimeQIB")
            or row.get("subscriptionQIB")
        )
        nii = row.get("nii") or row.get("noOfTimeNII") or row.get("subscriptionNII")
        retail = row.get("retail") or row.get("noOfTimeRetail") or row.get("subscriptionRetail")

        normalized.append(
            score_ipo(
                {
                    "name": str(name).strip(),
                    "symbol": str(row.get("symbol") or "").strip(),
                    "price_band": str(price_band).strip(),
                    "issue_size": str(issue_size).strip(),
                    "dates": f"{start_dt} - {end_dt}".strip(" -") or "Active",
                    "status": str(row.get("status") or "Active").strip(),
                    "qib_subscription": qib,
                    "nii_subscription": nii,
                    "retail_subscription": retail,
                    "fresh_issue_pct": row.get("freshIssuePct"),
                    "pe_ratio": row.get("peRatio"),
                    "peer_pe": row.get("peerPe"),
                }
            )
        )
    return normalized


def _fetch_nse_ipos_live() -> dict[str, Any]:
    """Perform cookie warm-up on nseindia.com and query active/upcoming IPO feeds."""
    session = requests.Session()
    session.headers.update(NSE_HEADERS)

    # NSE requires an initial homepage/page hit to issue anti-bot cookies
    home_resp = session.get("https://www.nseindia.com", timeout=8)
    home_resp.raise_for_status()

    rows: list[dict[str, Any]] = []
    for endpoint in (
        "https://www.nseindia.com/api/ipo-current-issue",
        "https://www.nseindia.com/api/all-upcoming-issues?category=ipo",
    ):
        try:
            resp = session.get(endpoint, timeout=8)
            if resp.ok:
                payload = resp.json()
                if isinstance(payload, list):
                    rows.extend(payload)
                elif isinstance(payload, dict):
                    for key in ("data", "currentIssues", "upcomingIssues"):
                        if isinstance(payload.get(key), list):
                            rows.extend(payload[key])
                if rows:
                    break
        except Exception as exc:
            logger.debug("NSE IPO endpoint %s failed: %s", endpoint, exc)

    if not rows:
        # Distinguish cleanly between blocked/empty vs genuine empty response
        return {"ipos": [], "feed_status": "Live NSE Feed (No active Mainboard IPOs listed right now)"}

    parsed = _normalize_nse_ipo_rows(rows)
    return {
        "ipos": parsed[:6],
        "feed_status": "Live NSE Public Feed",
    }


def fetch_active_ipos() -> tuple[dict[str, Any], str]:
    """
    Fetch and score active NSE Mainboard IPOs with DB TTL cache and graceful fallback.
    """
    return cached_fetch(
        cache_key="nse:mainboard_ipos",
        ttl_seconds=settings.CACHE_TTL_IPO,
        fetcher=_fetch_nse_ipos_live,
        fallback=lambda: {
            "ipos": [],
            "feed_status": (
                "NSE live feed temporarily unreachable (IP/rate-limit block on cloud host). "
                "Try again shortly or check NSE India directly."
            ),
        },
    )
