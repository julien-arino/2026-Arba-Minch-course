"""
Lecture L-infinity: deterministic bibliography validator against LLM citation
fabrication, hijacked DOIs and metadata scrambling.

Implements the workflow described in Lecture L-infinity:
  1. Parse every entry in a BibTeX file (`SLIDES/course-bibliography.bib` by default)
     using the brace-balanced parser in `CODE/functions-and-definitions.py`.
  2. Query Crossref (journal/book/proceedings DOIs), DataCite (`10.48550/arXiv.*`
     preprint DOIs) and the arXiv Atom API (`eprint` identifiers), caching every
     response by SHA-256 in `OUTPUT/cache/` so repeat runs work 100% offline.
  3. Verify not only that a DOI resolves (HTTP 200), but that its registered title
     (Sorensen-Dice token overlap), first-author family name, publication year,
     volume and starting page match the `.bib` record.
  4. Emit an audit CSV (`OUTPUT/Linf-bibliography-audit.csv`), a JSON summary
     (`OUTPUT/Linf-bibliography-audit.json`) and a standalone LaTeX reference
     checklist with clickable `doi:...` links (`OUTPUT/Linf-verified-bibliography.tex`).
  5. Run three synthetic adversarial test entries (declared explicitly as synthetic)
     demonstrating detection of (a) a fabricated DOI, (b) a hijacked real DOI pasted
     onto a fabricated paper and (c) scrambled year and volume metadata.

Run from the repository root:
    python3 CODE/Linf-validate-bibliography.py
    python3 CODE/Linf-validate-bibliography.py --offline
    python3 CODE/Linf-validate-bibliography.py --bib path/to/manuscript.bib
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIB = REPO_ROOT / "SLIDES" / "course-bibliography.bib"
OUTPUT_DIR = REPO_ROOT / "OUTPUT"

_spec = importlib.util.spec_from_file_location(
    "functions_and_definitions", REPO_ROOT / "CODE" / "functions-and-definitions.py"
)
assert _spec is not None and _spec.loader is not None
defs = importlib.util.module_from_spec(_spec)
sys.modules["functions_and_definitions"] = defs
_spec.loader.exec_module(defs)


REQUIRED_FIELDS_BY_TYPE: Dict[str, List[str]] = {
    "article": ["author", "title", "journal", "year"],
    "inproceedings": ["author", "title", "booktitle", "year"],
    "book": ["author", "title", "publisher", "year"],
    "techreport": ["author", "title", "institution", "year"],
    "misc": ["author", "title", "year"],
}

TITLE_DICE_THRESHOLD = 0.60


def sorensen_dice_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    """
    Compute Sorensen-Dice overlap 2 * |A cap B| / (|A| + |B|) in [0, 1] between
    two sets of normalised title content words.
    """
    if not tokens_a or not tokens_b:
        return 0.0
    overlap = len(tokens_a & tokens_b)
    return (2.0 * overlap) / (len(tokens_a) + len(tokens_b))


def audit_single_entry(
    entry: Dict[str, Any],
    use_cache: bool = True,
    offline_only: bool = False,
) -> Dict[str, Any]:
    """
    Validate one parsed BibTeX entry against structural rules and external
    bibliographic registries (Crossref, DataCite and arXiv).
    """
    etype = entry["entry_type"]
    cite_key = entry["cite_key"]
    fields = entry["fields"]

    required = REQUIRED_FIELDS_BY_TYPE.get(etype, ["author", "title", "year"])
    missing_fields = [
        req for req in required
        if not fields.get(req) and not (req == "author" and fields.get("editor"))
    ]

    raw_doi = fields.get("doi", "")
    norm_doi = defs.clean_doi(raw_doi) if raw_doi else ""
    eprint = fields.get("eprint", "").strip()
    url = fields.get("url", "").strip()
    bib_title = fields.get("title", "")
    bib_author = fields.get("author") or fields.get("editor") or ""
    bib_year_str = fields.get("year", "").strip()
    bib_volume = fields.get("volume", "").strip()
    bib_pages_raw = fields.get("pages", "").strip()
    bib_first_page = re.split(r"[-–,]", bib_pages_raw)[0].strip() if bib_pages_raw else ""

    bib_first_surname = defs.extract_first_author_surname(bib_author)
    bib_title_tokens = defs.normalise_title_tokens(bib_title)

    try:
        bib_year = int(re.findall(r"\d{4}", bib_year_str)[0])
    except IndexError:
        bib_year = -1

    # Entries without an assigned DOI or arXiv eprint (grey literature, WHO reports,
    # historical technical reports) are classified transparently rather than skipped.
    if not norm_doi and not eprint:
        status = "NO_DOI_WITH_URL" if url else "NO_DOI_MANUAL_CHECK"
        audit_ok = len(missing_fields) == 0
        notes: List[str] = []
        if missing_fields:
            notes.append(f"missing_fields={','.join(missing_fields)}")
        notes.append("url_present_no_doi" if url else "no_doi_or_url_check_primary_source")
        return {
            "cite_key": cite_key,
            "entry_type": etype,
            "doi": "",
            "eprint": "",
            "registry_source": "none",
            "status": status if audit_ok else "MISSING_REQUIRED_FIELDS",
            "title_dice": "",
            "author_match": "",
            "year_match": "",
            "volume_match": "",
            "page_match": "",
            "audit_passed": audit_ok,
            "audit_note": "; ".join(notes),
        }

    reg = defs.lookup_registry_metadata(
        doi=norm_doi,
        eprint=eprint,
        use_cache=use_cache,
        offline_only=offline_only,
    )

    if not reg.get("found", False):
        return {
            "cite_key": cite_key,
            "entry_type": etype,
            "doi": norm_doi,
            "eprint": eprint,
            "registry_source": reg.get("source", "unknown"),
            "status": "DOI_NOT_FOUND",
            "title_dice": 0.0,
            "author_match": False,
            "year_match": False,
            "volume_match": "",
            "page_match": "",
            "audit_passed": False,
            "audit_note": f"identifier_not_found ({reg.get('reason', 'http_404')})",
        }

    reg_title_tokens = defs.normalise_title_tokens(reg.get("title", ""))
    dice = round(sorensen_dice_similarity(bib_title_tokens, reg_title_tokens), 3)
    # Also check fraction of BibTeX title words present in registry title when Crossref
    # appends a long subtitle not included in the short title.
    bib_recall = (
        len(bib_title_tokens & reg_title_tokens) / len(bib_title_tokens)
        if bib_title_tokens
        else 0.0
    )
    title_ok = (dice >= TITLE_DICE_THRESHOLD) or (
        len(bib_title_tokens) >= 4 and bib_recall >= 0.80
    )

    reg_surnames = [s.lower() for s in reg.get("author_surnames", [])]
    author_ok = (not reg_surnames) or (bib_first_surname in reg_surnames)

    reg_years = [int(y) for y in reg.get("years", [])]
    is_arxiv_doi = norm_doi.lower().startswith("10.48550/arxiv.") or (
        not norm_doi and bool(eprint)
    )
    note_years = {
        int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", fields.get("note", ""))
    }
    year_note = ""
    if not reg_years:
        year_ok = bib_year > 0
    elif bib_year in reg_years:
        year_ok = True
    elif etype == "book" and bool(note_years & set(reg_years)):
        year_ok = True
        matched_reissue = min(note_years & set(reg_years))
        year_note = f"orig_year={bib_year}_digital_doi={matched_reissue}"
    elif is_arxiv_doi and etype in {"inproceedings", "article"} and any(
        0 <= bib_year - ry <= 3 for ry in reg_years
    ):
        # Peer-reviewed conference or journal entries that also list their arXiv DOI
        # often carry a conference/publication year 1-3 years after the v1 preprint.
        year_ok = True
        year_note = f"pub_year={bib_year}_after_arxiv={min(reg_years)}"
    else:
        year_ok = False

    reg_vol = str(reg.get("volume", "")).strip()
    if bib_volume and reg_vol:
        vol_ok: bool | str = bib_volume == reg_vol
    else:
        vol_ok = ""

    reg_page = str(reg.get("first_page", "")).strip()
    if bib_first_page and reg_page:
        page_ok: bool | str = bib_first_page == reg_page
    else:
        page_ok = ""

    flags: List[str] = []
    if missing_fields:
        flags.append(f"missing_fields={','.join(missing_fields)}")
    if not title_ok:
        flags.append(f"title_mismatch(dice={dice:.2f})")
    if not author_ok:
        flags.append(
            f"author_mismatch(bib={bib_first_surname}, reg={reg_surnames[:2]})"
        )
    if not year_ok:
        flags.append(f"year_mismatch(bib={bib_year}, reg={reg_years})")
    if vol_ok is False:
        flags.append(f"volume_mismatch(bib={bib_volume}, reg={reg_vol})")
    if page_ok is False:
        flags.append(f"page_mismatch(bib={bib_first_page}, reg={reg_page})")
    if year_note:
        flags.append(year_note)

    passed = (
        len(missing_fields) == 0
        and title_ok
        and author_ok
        and year_ok
        and (vol_ok is not False)
        and (page_ok is not False)
    )

    return {
        "cite_key": cite_key,
        "entry_type": etype,
        "doi": norm_doi,
        "eprint": eprint,
        "registry_source": reg.get("source", ""),
        "status": "VERIFIED" if passed else "METADATA_MISMATCH",
        "title_dice": dice,
        "author_match": author_ok,
        "year_match": year_ok,
        "volume_match": vol_ok,
        "page_match": page_ok,
        "audit_passed": passed,
        "audit_note": "; ".join(flags) if flags else "OK",
    }


def build_synthetic_adversarial_entries() -> List[Dict[str, Any]]:
    """
    Construct three synthetic BibTeX entries illustrating the three primary LLM
    citation failure modes documented by Walters and Wilder (2023):
      1. Purely fabricated DOI string that does not exist in Crossref or DataCite.
      2. Hijacked real DOI (`10.1016/j.idm.2019.12.008`, Arino 2020) pasted onto
         a fabricated article title, author and year.
      3. Real paper (`Codeco2001`) cited with scrambled publication year and volume.
    """
    synthetic_bibtex = r"""
    @article{SyntheticFakeDOI2024,
      author  = {Tadesse, Dawit and Bekele, Selam},
      title   = {Transformer-guided mosquito control in the Southern Rift Valley},
      journal = {Infectious Disease Modelling},
      year    = {2024},
      volume  = {9},
      pages   = {412--429},
      doi     = {10.1016/j.idm.2024.999999}
    }

    @article{SyntheticHijackedDOI2024,
      author  = {Kebede, Alemu},
      title   = {Deep reinforcement learning for Anopheles larval source management},
      journal = {Infectious Disease Modelling},
      year    = {2024},
      volume  = {9},
      pages   = {101--118},
      doi     = {10.1016/j.idm.2019.12.008}
    }

    @article{SyntheticScrambledMeta2014,
      author  = {Code{\c{c}}o, Cl{\'a}udia Torres},
      title   = {Endemic and epidemic dynamics of cholera: the role of the aquatic reservoir},
      journal = {BMC Infectious Diseases},
      year    = {2014},
      volume  = {19},
      pages   = {1},
      doi     = {10.1186/1471-2334-1-1}
    }
    """
    return defs.parse_bibtex_text(synthetic_bibtex)


def tex_escape_plain(text: str) -> str:
    """
    Escape plain ASCII metadata strings for safe inclusion in a standalone LaTeX
    verification report.
    """
    clean = defs.strip_latex_markup(text)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
    }
    for src, dst in replacements.items():
        clean = clean.replace(src, dst)
    return clean


def write_clickable_doi_latex(
    entries: List[Dict[str, Any]],
    audit_rows: List[Dict[str, Any]],
    tex_path: Path,
    bib_label: str,
) -> None:
    """
    Emit a standalone LaTeX document containing every audited BibTeX entry with
    its verification badge and a clickable `doi:...` (or URL) hyperlink so human
    authors can click and inspect every cited publication directly.
    """
    lines: List[str] = [
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern}",
        r"\usepackage[margin=2.0cm]{geometry}",
        r"\usepackage{xcolor}",
        r"\usepackage[colorlinks=true,linkcolor=blue!70!black,urlcolor=blue!70!black]{hyperref}",
        r"\definecolor{okgreen}{RGB}{0,115,75}",
        r"\definecolor{warnorange}{RGB}{213,94,0}",
        r"\definecolor{failred}{RGB}{190,25,25}",
        r"\begin{document}",
        r"\section*{Automated bibliography audit with clickable DOIs}",
        rf"\noindent Source BibTeX file: \texttt{{{tex_escape_plain(bib_label)}}}\\",
        rf"Total entries audited: \textbf{{{len(audit_rows)}}}",
        r"\begin{enumerate}",
    ]

    for entry, audit in zip(entries, audit_rows):
        fields = entry["fields"]
        cite_key = tex_escape_plain(entry["cite_key"])
        authors = tex_escape_plain(fields.get("author") or fields.get("editor") or "")
        title = tex_escape_plain(fields.get("title", ""))
        venue = tex_escape_plain(
            fields.get("journal")
            or fields.get("booktitle")
            or fields.get("publisher")
            or fields.get("institution")
            or fields.get("howpublished")
            or ""
        )
        year = tex_escape_plain(fields.get("year", ""))

        status = audit["status"]
        if status == "VERIFIED":
            badge = r"\textcolor{okgreen}{\textbf{[VERIFIED]}}"
        elif status.startswith("NO_DOI"):
            badge = r"\textcolor{warnorange}{\textbf{[NO-DOI / CHECK URL]}}"
        else:
            badge = rf"\textcolor{{failred}}{{\textbf{{[{tex_escape_plain(status)}]}}}}}}"
            badge = badge[:-1]

        doi = audit["doi"]
        url = fields.get("url", "").strip()
        if doi:
            esc_doi = tex_escape_plain(doi)
            link_str = rf"\href{{https://doi.org/{doi}}}{{\texttt{{doi:{esc_doi}}}}}"
        elif url:
            link_str = rf"\url{{{url}}}"
        else:
            link_str = r"\emph{No DOI or URL recorded}"

        venue_part = f" \\emph{{{venue}}}." if venue else ""
        lines.append(
            rf"  \item {badge} \texttt{{{cite_key}}}: {authors} ({year}). "
            rf"{title}.{venue_part} \\ {link_str}"
        )

    lines.extend([r"\end{enumerate}", r"\end{document}", ""])
    tex_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate BibTeX entries against Crossref, DataCite and arXiv."
    )
    parser.add_argument(
        "--bib",
        type=Path,
        default=DEFAULT_BIB,
        help="Path to the .bib file to audit (default: SLIDES/course-bibliography.bib).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Read exclusively from OUTPUT/cache/ without making network requests.",
    )
    parser.add_argument(
        "--emit-tex",
        type=Path,
        default=OUTPUT_DIR / "Linf-verified-bibliography.tex",
        help="Output path for standalone clickable-DOI LaTeX report.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_bib = args.bib.read_text(encoding="utf-8")
    entries = defs.parse_bibtex_text(raw_bib)

    audit_rows: List[Dict[str, Any]] = []
    for entry in entries:
        row = audit_single_entry(
            entry,
            use_cache=True,
            offline_only=args.offline,
        )
        audit_rows.append(row)

    csv_path = OUTPUT_DIR / "Linf-bibliography-audit.csv"
    fieldnames = [
        "cite_key",
        "entry_type",
        "doi",
        "eprint",
        "registry_source",
        "status",
        "title_dice",
        "author_match",
        "year_match",
        "volume_match",
        "page_match",
        "audit_passed",
        "audit_note",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audit_rows)

    write_clickable_doi_latex(
        entries=entries,
        audit_rows=audit_rows,
        tex_path=args.emit_tex,
        bib_label=str(args.bib.relative_to(REPO_ROOT))
        if args.bib.resolve().is_relative_to(REPO_ROOT)
        else str(args.bib),
    )

    # Run the 3 synthetic adversarial tests to confirm the auditor catches
    # fabricated DOIs, hijacked real DOIs and scrambled year/volume metadata.
    synthetic_entries = build_synthetic_adversarial_entries()
    synthetic_results = [
        audit_single_entry(e, use_cache=True, offline_only=args.offline)
        for e in synthetic_entries
    ]

    n_verified = sum(1 for r in audit_rows if r["status"] == "VERIFIED")
    n_no_doi_url = sum(1 for r in audit_rows if r["status"] == "NO_DOI_WITH_URL")
    n_no_doi_manual = sum(
        1 for r in audit_rows if r["status"] == "NO_DOI_MANUAL_CHECK"
    )
    n_failed = sum(1 for r in audit_rows if not r["audit_passed"])

    summary = {
        "bib_file": str(args.bib.name),
        "total_entries": len(audit_rows),
        "verified_via_registry": n_verified,
        "no_doi_with_url": n_no_doi_url,
        "no_doi_manual_check": n_no_doi_manual,
        "failed_entries": n_failed,
        "failed_keys": [r["cite_key"] for r in audit_rows if not r["audit_passed"]],
        "synthetic_adversarial_tests_note": (
            "Synthetic BibTeX entries constructed to test detection of "
            "fabricated DOIs, hijacked DOIs and scrambled metadata"
        ),
        "synthetic_adversarial_results": [
            {
                "cite_key": r["cite_key"],
                "status": r["status"],
                "audit_passed": r["audit_passed"],
                "audit_note": r["audit_note"],
            }
            for r in synthetic_results
        ],
    }

    json_path = OUTPUT_DIR / "Linf-bibliography-audit.json"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Audited {len(audit_rows)} entries in {args.bib.name}:")
    print(f"  VERIFIED (Crossref / DataCite / arXiv): {n_verified}")
    print(f"  NO_DOI_WITH_URL (grey literature / web): {n_no_doi_url}")
    print(f"  NO_DOI_MANUAL_CHECK (historical report): {n_no_doi_manual}")
    print(f"  FAILED:                                  {n_failed}")
    if n_failed > 0:
        for r in audit_rows:
            if not r["audit_passed"]:
                print(f"    [FAIL] {r['cite_key']}: {r['status']} -> {r['audit_note']}")

    print("\nSynthetic adversarial self-test (3 deliberate LLM failure traps):")
    for r in synthetic_results:
        caught = "CAUGHT" if not r["audit_passed"] else "MISSED"
        print(f"  [{caught}] {r['cite_key']}: {r['status']} ({r['audit_note']})")
    print(f"\nWrote {csv_path.relative_to(REPO_ROOT)}, {json_path.relative_to(REPO_ROOT)}")
    print(f"and clickable-DOI checklist {args.emit_tex.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
