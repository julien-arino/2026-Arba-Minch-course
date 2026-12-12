"""
Lecture 3 (Case Study 1 -- Real-world follow-up): extracting structured
surveillance records from 14 real ProMED-mail dispatches on malaria in
Ethiopia (November 2022 to December 2024).

Design principle from Lectures 2 and 3:
  - The local LLM (qwen2.5:1.5b, temperature 0, schema-masked JSON) extracts
    short verbatim text strings (cases_text, deaths_text, region, time_window).
  - Deterministic Python handles all numeric scaling ('4.7 million' -> 4700000,
    '51 650' -> 51650), verbatim substring grounding, spatial-scale typing and
    48-hour cross-list deduplication across PRO/EDR, PRO/EAFR and PRO/MENA.

Run from the repository root:
    python3 CODE/L03-promed-ethiopia-malaria.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "DATA"
OUTPUT_DIR = REPO_ROOT / "OUTPUT"

# Import shared definitions, caching and Ollama helpers
_spec = importlib.util.spec_from_file_location(
    "functions_and_definitions", REPO_ROOT / "CODE" / "functions-and-definitions.py"
)
assert _spec is not None and _spec.loader is not None
defs = importlib.util.module_from_spec(_spec)
sys.modules["functions_and_definitions"] = defs
_spec.loader.exec_module(defs)


# Schema-masked JSON structure: ask the small local LLM for verbatim strings
# rather than mental arithmetic on '4.7 million' or space-separated thousands.
PROMED_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "region": {"type": "string"},
        "cases_text": {"type": "string"},
        "deaths_text": {"type": "string"},
        "time_window": {"type": "string"},
        "source_cited": {"type": "string"},
    },
    "required": [
        "region",
        "cases_text",
        "deaths_text",
        "time_window",
        "source_cited",
    ],
}

# Known Ethiopian regions (and ProMED two-letter subject codes) for deterministic
# canonicalisation when an alert is sub-national.
ETHIOPIAN_REGIONS = {
    "afar": "Afar",
    "oromia": "Oromia",
    "(or)": "Oromia",
    "amhara": "Amhara",
    "(am)": "Amhara",
    "tigray": "Tigray",
    "(ti)": "Tigray",
    "gambella": "Gambella",
    "dire dawa": "Dire Dawa",
}


def trim_dispatch_body(body: str, max_chars: int = 1000) -> str:
    """
    Start at the ProMED 'Date:' line (skipping boilerplate headers) and keep
    the lead report text so long WHO Disease Outbreak News dispatches stay well
    inside a 1024-token laptop context window.
    """
    match = re.search(r"Date:.*", body)
    lead = body[match.start() :] if match else body
    return lead[:max_chars].strip()


def parse_count_text(raw_val: str) -> Optional[int]:
    """
    Deterministically convert a verbatim count string into an exact integer.
    Handles:
      - '4.7 million', '7.3 million', '8.4 million' -> 4700000, 7300000, 8400000
      - '1 251 910', '51 650', '17,000', '3153'     -> 1251910, 51650, 17000, 3153
      - 'none', 'not reported', '', '-1'            -> None
    """
    s = raw_val.strip().lower()
    if not s or s in {"none", "n/a", "na", "not reported", "not stated", "unknown", "-1"}:
        return None

    # Million-scale shorthand
    m_mil = re.search(r"(\d+(?:\.\d+)?)\s*million", s)
    if m_mil:
        return int(round(float(m_mil.group(1)) * 1_000_000))

    # Thousand-scale shorthand
    m_thou = re.search(r"(\d+(?:\.\d+)?)\s*thousand", s)
    if m_thou:
        return int(round(float(m_thou.group(1)) * 1_000))

    # Plain integer possibly containing spaces or commas as thousands separators
    m_num = re.search(r"\d[\d,\s]*\d|\d", s)
    if m_num:
        digits = re.sub(r"[\s,]", "", m_num.group(0))
        return int(digits)

    return None


def infer_region_and_scope(
    llm_region: str, subject: str, cases: Optional[int], deaths: Optional[int]
) -> tuple[str, str]:
    """
    Determine canonical spatial scale ('national', 'regional' or 'entomological')
    and region name by cross-checking the LLM region field with the ProMED subject.
    """
    subj_low = subject.lower()
    if "stephensi" in subj_low and cases is None and deaths is None:
        return "National (vector)", "entomological"

    # Check both LLM-extracted region and ProMED subject tags such as '(AM)' or '(TI)'
    for key, canonical in ETHIOPIAN_REGIONS.items():
        if key in llm_region.lower() or key in subj_low:
            return canonical, "regional"

    return "National", "national"


def infer_metric_type(scope: str, time_window: str, raw_body: str) -> str:
    """
    Classify the temporal reporting window deterministically so year-to-date
    cumulative totals are never mixed with weekly regional incidence.
    """
    if scope == "entomological":
        return "vector_alert"
    win_low = time_window.lower()
    body_lead = raw_body[:1200].lower()
    if "week" in win_low or "within just one week" in body_lead or "weekly" in body_lead:
        return "weekly_incidence"
    if scope == "national":
        return "cumulative_ytd"
    return "multi_month_tally"


def number_grounded_in_text(value: Optional[int], raw_text: str) -> bool:
    """
    Verify deterministically that an extracted positive count appears in the
    raw ProMED dispatch text (either as exact digits ignoring space/comma
    separators, or in 'X.Y million' notation).
    """
    if value is None:
        return True

    compact_text = re.sub(r"(?<=\d)[\s,]+(?=\d)", "", raw_text)
    if str(value) in compact_text:
        return True

    if value >= 1_000_000 and value % 100_000 == 0:
        millions_str = f"{value / 1_000_000:.1f}"
        if re.search(rf"\b{re.escape(millions_str)}\s*million\b", raw_text, re.IGNORECASE):
            return True

    return False


def audit_and_deduplicate(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Apply three deterministic surveillance audits to the LLM-extracted records:
      1. Numeric parsing and verbatim grounding against the raw dispatch text.
      2. Spatial-scale and temporal-window classification (separating national
         cumulative year-to-date totals from weekly/regional alerts).
      3. Cross-list deduplication: dispatches sharing (scope, region) within
         48 hours across PRO/EDR, PRO/EAFR and PRO/MENA receive the same
         event_id, with subsequent copies flagged is_duplicate = True.
    """
    audited: List[Dict[str, Any]] = []
    event_counter = 0
    seen_events: List[Dict[str, Any]] = []

    for rec in records:
        dt = datetime.fromisoformat(rec["date_iso"])
        raw_body = rec["_raw_body"]

        cases = parse_count_text(rec["cases_text"])
        deaths = parse_count_text(rec["deaths_text"])
        canon_region, scope = infer_region_and_scope(
            rec["region"], rec["_subject"], cases, deaths
        )
        metric_type = infer_metric_type(scope, rec["time_window"], raw_body)

        cases_grounded = number_grounded_in_text(cases, raw_body)
        deaths_grounded = number_grounded_in_text(deaths, raw_body)
        grounded_ok = cases_grounded and deaths_grounded

        # Deterministic biological plausibility check: malaria CFR in surveillance
        # data is well below 20%; CFR == 100% signals a death count copied into cases
        cfr_plausible = True
        if cases is not None and deaths is not None and cases > 0:
            if deaths / cases > 0.20:
                cfr_plausible = False

        # Cluster cross-list duplicates within 48 hours on the same (scope, region)
        matched_event_id: Optional[int] = None
        for prev in seen_events:
            day_gap = abs((dt - prev["dt"]).days)
            if (
                day_gap <= 2
                and prev["scope"] == scope
                and prev["canon_region"] == canon_region
            ):
                matched_event_id = prev["event_id"]
                break

        if matched_event_id is None:
            event_counter += 1
            event_id = event_counter
            is_duplicate = False
            seen_events.append(
                {
                    "event_id": event_id,
                    "dt": dt,
                    "scope": scope,
                    "canon_region": canon_region,
                }
            )
        else:
            event_id = matched_event_id
            is_duplicate = True

        flags: List[str] = []
        if is_duplicate:
            flags.append(f"cross-list duplicate of E{event_id:02d}")
        if not cases_grounded:
            flags.append(f"ungrounded cases={cases}")
        if not deaths_grounded:
            flags.append(f"ungrounded deaths={deaths}")
        if not cfr_plausible:
            flags.append(f"implausible CFR ({deaths}/{cases})")

        audited.append(
            {
                "post_id": rec["post_id"],
                "event_id": f"E{event_id:02d}",
                "date_iso": rec["date_iso"],
                "promed_list": rec["promed_list"],
                "scope": scope,
                "region": canon_region,
                "metric_type": metric_type,
                "cases_text": rec["cases_text"],
                "reported_cases": "" if cases is None else cases,
                "reported_deaths": "" if deaths is None else deaths,
                "time_window": rec["time_window"],
                "source_cited": rec["source_cited"],
                "is_duplicate": is_duplicate,
                "numbers_grounded": grounded_ok,
                "cfr_plausible": cfr_plausible,
                "audit_note": "; ".join(flags) if flags else "OK",
            }
        )

    return audited


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    posts_path = DATA_DIR / "promed-ethiopia-malaria.json"
    posts = json.loads(posts_path.read_text(encoding="utf-8"))

    extracted: List[Dict[str, Any]] = []
    for idx, post in enumerate(posts, start=1):
        lead_text = trim_dispatch_body(post["body"], max_chars=1000)
        prompt = (
            "Read this ProMED-mail dispatch about MALARIA in Ethiopia and fill the JSON fields.\n"
            "Rules:\n"
            "- cases_text: copy the main MALARIA case count verbatim as written in the text "
            "(for example '4.7 million', '51 650', '17 000', '3153', '1 251 910'), or 'none' if not stated. "
            "Do NOT copy dengue fever counts.\n"
            "- deaths_text: copy the main MALARIA death count verbatim (for example '918', '1157', '36', '13'), "
            "or 'none' if not stated.\n"
            "- region: copy the specific Ethiopian region if this is a regional alert, otherwise write 'National'.\n"
            "- time_window: short period for the malaria count (e.g., 'Jan-Aug 2024', '1 week', '2 months').\n"
            "- source_cited: short news or agency name only (no URL).\n\n"
            f"Subject: {post['subject']}\n"
            f"List: {post['promed_list']}\n"
            f"Date: {post['date_iso']}\n\n"
            f"{lead_text}"
        )

        reply = defs.ollama_chat(
            model="qwen2.5:1.5b",
            user_prompt=prompt,
            system_prompt=(
                "Copy malaria surveillance strings verbatim into the JSON Schema. "
                "Never invent counts and never copy counts belonging to other diseases."
            ),
            temperature=0.0,
            json_schema=PROMED_SCHEMA,
            num_ctx=1024,
            num_predict=140,
            use_cache=True,
            cache_namespace=f"L03-promed-{idx:02d}",
        )
        parsed = json.loads(reply["content"])
        parsed["post_id"] = idx
        parsed["date_iso"] = post["date_iso"]
        parsed["promed_list"] = post["promed_list"]
        parsed["_subject"] = post["subject"]
        parsed["_raw_body"] = post["body"]
        extracted.append(parsed)

    audited_rows = audit_and_deduplicate(extracted)

    out_csv = OUTPUT_DIR / "L03-promed-ethiopia-malaria.csv"
    fieldnames = [
        "post_id",
        "event_id",
        "date_iso",
        "promed_list",
        "scope",
        "region",
        "metric_type",
        "cases_text",
        "reported_cases",
        "reported_deaths",
        "time_window",
        "source_cited",
        "is_duplicate",
        "numbers_grounded",
        "cfr_plausible",
        "audit_note",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audited_rows)

    n_posts = len(audited_rows)
    n_unique = sum(1 for r in audited_rows if not r["is_duplicate"])
    n_dups = sum(1 for r in audited_rows if r["is_duplicate"])
    n_ungrounded = sum(1 for r in audited_rows if not r["numbers_grounded"])

    print(
        f"Wrote {out_csv}: {n_posts} ProMED dispatches -> "
        f"{n_unique} distinct events ({n_dups} cross-list duplicates), "
        f"{n_ungrounded} ungrounded numeric extraction(s)."
    )
    for r in audited_rows:
        print(
            f"  P{r['post_id']:02d} [{r['event_id']}] {r['date_iso']} "
            f"{r['promed_list']:8s} | {r['scope']:13s} | {r['region']:17s} | "
            f"cases={str(r['reported_cases']):>9s} ({r['cases_text']}) | "
            f"deaths={str(r['reported_deaths']):>5s} | {r['audit_note']}"
        )


if __name__ == "__main__":
    main()
