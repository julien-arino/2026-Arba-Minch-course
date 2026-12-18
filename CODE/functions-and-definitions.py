"""
Shared Python definitions, centralised baseline parameters (get_base_p),
deterministic SHA-256 disk caching in OUTPUT/cache/, local Ollama HTTP clients
and unit-sphere retrieval for the 2026 Arba Minch course.

Every model response is cached by a cryptographic hash of (provider, model,
prompt, system_prompt, temperature, json_schema). Once pre-computed, all course
scripts execute offline in Arba Minch with zero network or server dependencies.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import requests


REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "OUTPUT" / "cache"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")


def get_base_p() -> Dict[str, Any]:
    """
    Return centralised baseline parameters as a dictionary so default biological
    and numerical constants are never hardcoded across individual Python scripts.
    """
    return {
        # Baseline Kermack-McKendrick SIR ODE and Lecture 1 toy network defaults
        "N": 10_000.0,
        "I0": 25.0,
        "R0_init": 0.0,
        "beta": 0.42,
        "gamma": 0.14,
        "t_end": 80.0,
        "t_train_max": 42.0,
        "dt": 0.5,
        "hinge_widths": [4, 18],
        "mlp_hidden_width": 16,
        "gd_step_size": 0.04,
        "gd_steps": 1500,
        "temperatures": [0.15, 0.75, 2.50],
        "emb_vocab": ["S", "I", "infects", "becomes", "malaria", "cholera"],
        "emb_E0": np.array(
            [
                [0.05, 0.16, 0.11, -0.11, -0.08, 0.15],
                [-0.20, 0.13, 0.12, -0.01, -0.08, -0.09],
            ],
            dtype=float,
        ),
        "emb_W0": np.array(
            [
                [-0.10, -0.02],
                [0.00, 0.02],
                [0.20, 0.12],
                [0.05, 0.20],
                [-0.11, -0.14],
                [0.05, -0.18],
            ],
            dtype=float,
        ),
        "emb_step_size": 0.50,
        "emb_steps": 150,
        # Reference Arba Minch catchment population (Dana et al., 2026; PMC11921638)
        "N_arba_minch": 192_043.0,
        # Demographic turnover for Ethiopia (World Bank 2024: ~31.47 and ~6.20 per 1000/yr)
        "birth_rate_per_day": 31.47 / (1000.0 * 365.0),
        "death_rate_per_day": 6.20 / (1000.0 * 365.0),
        # Baseline SIR / SEIR outbreak test parameters (small community cluster)
        "N_cluster": 1_000.0,
        "I0_cluster": 8.0,
        "beta_sir": 0.42,
        "gamma_sir": 0.14,
        "t_end_cluster": 70.0,
        # Water-borne cholera SVIWR parameters (Codeco-type with oral vaccination)
        "mu_human": 1.0 / (66.0 * 365.0),
        "beta_direct": 0.08,
        "beta_water": 0.35,
        "gamma_cholera": 0.20,
        "xi_shedding": 1.2,
        "delta_pathogen": 0.33,
        "kappa_half_sat": 100_000.0,
        "nu_vacc": 0.004,
        "omega_waning": 1.0 / (3.0 * 365.0),
        # Seasonal forcing parameters for Southern Ethiopia bimodal malaria
        "gamma_malaria": 1.0 / 21.0,
        "sigma_malaria": 1.0 / 12.0,
        "waning_malaria": 1.0 / 180.0,
        "reporting_fraction": 0.22,
    }


def compute_cache_key(payload: Dict[str, Any]) -> str:
    """
    Map an arbitrary request dictionary deterministically to a 64-character
    hexadecimal SHA-256 digest by serialising keys in canonical sorted order.
    """
    canonical_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def load_or_compute_cached(
    cache_namespace: str,
    request_payload: Dict[str, Any],
    compute_fn,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Return a cached JSON record from OUTPUT/cache/<namespace>-<hash[:16]>.json
    if available; otherwise evaluate compute_fn(), persist the result to disk
    and return it.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = compute_cache_key(request_payload)
    safe_ns = cache_namespace.replace("_", "-")
    cache_path = CACHE_DIR / f"{safe_ns}-{digest[:16]}.json"

    if cache_path.exists() and not force_refresh:
        with cache_path.open("r", encoding="utf-8") as fh:
            cached_record = json.load(fh)
        cached_record["from_cache"] = True
        return cached_record

    fresh_record = compute_fn()
    fresh_record["cache_key"] = digest[:16]
    fresh_record["from_cache"] = False
    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump(fresh_record, fh, indent=2, ensure_ascii=False)
    return fresh_record


def ollama_server_available(timeout_sec: float = 2.0) -> bool:
    """
    Check whether a local Ollama HTTP server is listening on localhost:11434.
    """
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout_sec)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def ollama_chat(
    model: str,
    user_prompt: str,
    system_prompt: str = "You are a precise mathematical modelling assistant.",
    temperature: float = 0.0,
    json_schema: Optional[Dict[str, Any]] = None,
    num_ctx: int = 2048,
    num_predict: int = 512,
    use_cache: bool = True,
    cache_namespace: str = "ollama-chat",
) -> Dict[str, Any]:
    """
    Send a chat completion request to a local Ollama model.

    Mathematical note on parameters:
    - temperature = 0.0 selects greedy argmax decoding on the simplex.
    - json_schema passes a formal JSON Schema grammar so the local engine masks
      out vocabulary symbols that would violate the context-free grammar prior
      to Boltzmann-Gibbs normalisation.
    - num_ctx bounds the prefix buffer length t, bounding KV-cache RAM on 8 GB
      student laptops.
    """
    request_payload: Dict[str, Any] = {
        "provider": "ollama",
        "model": model,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "temperature": temperature,
        "json_schema": json_schema,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
    }

    def _invoke() -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "seed": 2026,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        }
        if json_schema is not None:
            body["format"] = json_schema

        t0 = time.perf_counter()
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=body,
            timeout=300,
        )
        resp.raise_for_status()
        elapsed_sec = time.perf_counter() - t0
        raw = resp.json()

        eval_count = int(raw.get("eval_count", 0))
        eval_duration_ns = int(raw.get("eval_duration", 0))
        prompt_eval_count = int(raw.get("prompt_eval_count", 0))
        prompt_eval_ns = int(raw.get("prompt_eval_duration", 0))

        tok_per_sec = (
            eval_count / (eval_duration_ns * 1e-9)
            if eval_duration_ns > 0
            else 0.0
        )
        prefill_tok_per_sec = (
            prompt_eval_count / (prompt_eval_ns * 1e-9)
            if prompt_eval_ns > 0
            else 0.0
        )

        return {
            "model": model,
            "content": raw["message"]["content"],
            "wall_seconds": round(elapsed_sec, 4),
            "prompt_tokens": prompt_eval_count,
            "output_tokens": eval_count,
            "prefill_tok_per_sec": round(prefill_tok_per_sec, 2),
            "decode_tok_per_sec": round(tok_per_sec, 2),
        }

    if use_cache:
        return load_or_compute_cached(cache_namespace, request_payload, _invoke)
    return _invoke()


def ollama_embed(
    texts: List[str],
    model: str = "nomic-embed-text",
    use_cache: bool = True,
    cache_namespace: str = "ollama-embed",
) -> np.ndarray:
    """
    Map a list of M strings to an l2-normalised matrix U in M_{M, d}(R) whose
    rows lie on the Euclidean unit sphere S^{d-1}. Pairwise cosine similarity
    between a corpus matrix U and a unit query vector q_hat then reduces to the
    matrix-vector inner product s = U @ q_hat.
    """
    request_payload = {
        "provider": "ollama-embed",
        "model": model,
        "texts": texts,
    }

    def _invoke() -> Dict[str, Any]:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": model, "input": texts},
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json()
        return {"model": model, "embeddings": data["embeddings"]}

    record = (
        load_or_compute_cached(cache_namespace, request_payload, _invoke)
        if use_cache
        else _invoke()
    )
    mat = np.asarray(record["embeddings"], dtype=np.float64)
    # Normalise each row u_i to unit Euclidean norm u_i / ||u_i||_2.
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return mat / norms


def unit_sphere_retrieve(
    corpus_matrix: np.ndarray,
    query_vector: np.ndarray,
    top_k: int = 3,
) -> List[Tuple[int, float]]:
    """
    Rank M unit-norm document vectors (rows of corpus_matrix in M_{M, d}(R))
    against a unit-norm query_vector in R^d via the inner product U @ q_hat.
    Returns (row_index, inner_product) pairs in descending order.
    """
    q_unit = np.asarray(query_vector, dtype=np.float64).ravel()
    q_norm = np.linalg.norm(q_unit)
    if q_norm > 0.0:
        q_unit = q_unit / q_norm
    scores = corpus_matrix @ q_unit
    order = np.argsort(-scores)[:top_k]
    return [(int(idx), float(scores[idx])) for idx in order]


BIB_USER_AGENT = (
    "ArbaMinchCourseBibAuditor/1.0 (mailto:julien.arino@umanitoba.ca)"
)


def parse_bibtex_text(raw_bibtex: str) -> List[Dict[str, Any]]:
    """
    Parse BibTeX source text into a list of entry dictionaries using an explicit
    brace-depth counter so nested LaTeX braces in titles, accents or URLs never
    truncate field values. Requires only Python's standard library.
    """
    # Strip full-line BibTeX comments starting with `%` before scanning entries.
    cleaned_lines = [
        line for line in raw_bibtex.splitlines()
        if not line.lstrip().startswith("%")
    ]
    text = "\n".join(cleaned_lines)

    entries: List[Dict[str, Any]] = []
    pos = 0
    n_chars = len(text)

    while pos < n_chars:
        at_idx = text.find("@", pos)
        if at_idx == -1:
            break

        # Read `@<entry_type>{` header.
        header_match = re.match(r"@([A-Za-z]+)\s*\{", text[at_idx:])
        if header_match is None:
            pos = at_idx + 1
            continue

        entry_type = header_match.group(1).lower()
        body_start = at_idx + header_match.end()

        # Walk forward tracking `{` and `}` depth to locate the matching `}` of the entry.
        depth = 1
        cursor = body_start
        in_quotes = False
        while cursor < n_chars and depth > 0:
            ch = text[cursor]
            prev_ch = text[cursor - 1] if cursor > 0 else ""
            if ch == '"' and prev_ch != "\\" and depth == 1:
                in_quotes = not in_quotes
            elif not in_quotes:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
            cursor += 1

        body = text[body_start : cursor - 1].strip()
        pos = cursor

        if entry_type in {"comment", "preamble", "string"}:
            continue

        # Split citation key from the comma-separated `field = value` body.
        first_comma = body.find(",")
        if first_comma == -1:
            continue
        cite_key = body[:first_comma].strip()
        fields_blob = body[first_comma + 1 :]

        fields: Dict[str, str] = {}
        f_pos = 0
        f_len = len(fields_blob)
        while f_pos < f_len:
            while f_pos < f_len and fields_blob[f_pos] in " \t\r\n,":
                f_pos += 1
            if f_pos >= f_len:
                break

            key_match = re.match(r"([A-Za-z0-9_\-]+)\s*=\s*", fields_blob[f_pos:])
            if key_match is None:
                break
            field_name = key_match.group(1).lower()
            f_pos += key_match.end()
            if f_pos >= f_len:
                break

            # Field values in BibTeX are brace-delimited `{...}`, quote-delimited `"..."`
            # or bare tokens (e.g. `year = 2020`).
            opener = fields_blob[f_pos]
            if opener == "{":
                b_depth = 1
                v_start = f_pos + 1
                f_pos += 1
                while f_pos < f_len and b_depth > 0:
                    if fields_blob[f_pos] == "{":
                        b_depth += 1
                    elif fields_blob[f_pos] == "}":
                        b_depth -= 1
                    f_pos += 1
                raw_val = fields_blob[v_start : f_pos - 1]
            elif opener == '"':
                v_start = f_pos + 1
                f_pos += 1
                while f_pos < f_len:
                    if fields_blob[f_pos] == '"' and fields_blob[f_pos - 1] != "\\":
                        break
                    f_pos += 1
                raw_val = fields_blob[v_start:f_pos]
                f_pos += 1
            else:
                v_start = f_pos
                while f_pos < f_len and fields_blob[f_pos] not in ",\r\n":
                    f_pos += 1
                raw_val = fields_blob[v_start:f_pos]

            fields[field_name] = re.sub(r"\s+", " ", raw_val).strip()

        entries.append(
            {
                "entry_type": entry_type,
                "cite_key": cite_key,
                "fields": fields,
            }
        )

    return entries


def strip_latex_markup(text: str) -> str:
    """
    Convert LaTeX accents, special letters and formatting braces to plain ASCII
    so BibTeX strings can be compared deterministically with Crossref or arXiv metadata.
    """
    s = text
    # Replace non-decomposable LaTeX letter macros first.
    special_map = {
        r"\L": "L",
        r"\l": "l",
        r"\O": "O",
        r"\o": "o",
        r"\ss": "ss",
        r"\ae": "ae",
        r"\AE": "AE",
        r"\oe": "oe",
        r"\OE": "OE",
        "---": " ",
        "--": "-",
        "~": " ",
    }
    for src, dst in special_map.items():
        s = s.replace(src, dst)

    # Strip LaTeX accent commands such as `\c{c}`, `\'a`, `{\'a}`, `{\v{Z}}` or `\"u`.
    s = re.sub(r"\\[cuvHkdbtro'\"`^~.=]\s*\{([A-Za-z])\}", r"\1", s)
    s = re.sub(r"\\['\"`^~.=]([A-Za-z])", r"\1", s)
    # Strip formatting wrappers like `\texttt{...}`, `\emph{...}` or `\url{...}` while keeping inner text.
    s = re.sub(r"\\[A-Za-z]+\{([^{}]*)\}", r"\1", s)
    # Remove remaining braces and backslashes.
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    # Decompose Unicode diacritics (e.g. `é` -> `e`, `č` -> `c`) to base ASCII characters.
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s).strip()


def normalise_title_tokens(title: str) -> Set[str]:
    """
    Map a publication title (possibly containing HTML tags from Crossref or LaTeX
    braces from BibTeX) to a set of lowercase alphanumeric content words of length >= 3.
    """
    no_html = re.sub(r"<[^>]+>", " ", title)
    clean = strip_latex_markup(no_html).lower()
    words = re.findall(r"[a-z0-9]+", clean)
    stop_words = {"the", "and", "for", "with", "from", "into", "that", "this", "are", "via"}
    return {w for w in words if len(w) >= 3 and w not in stop_words}


def extract_first_author_surname(author_field: str) -> str:
    """
    Extract the normalised lowercase family name (or institutional token) of the
    first author in a BibTeX `author` string.
    """
    raw_trimmed = author_field.strip()
    # Institutional authors wrapped in double braces `{{World Health Organization}}`
    # have no comma surname; return the longest normalised token.
    if raw_trimmed.startswith("{") and raw_trimmed.endswith("}") and " and " not in raw_trimmed:
        tokens = re.findall(r"[a-z0-9]+", strip_latex_markup(raw_trimmed).lower())
        return tokens[0] if tokens else ""

    first_author = re.split(r"\s+and\s+", raw_trimmed, maxsplit=1)[0].strip()
    clean = strip_latex_markup(first_author)
    if "," in clean:
        surname_part = clean.split(",", 1)[0].strip()
    else:
        parts = clean.split()
        surname_part = parts[-1] if parts else ""
    tokens = re.findall(r"[a-z0-9]+", surname_part.lower())
    return tokens[-1] if tokens else ""


def clean_doi(raw_doi: str) -> str:
    """
    Normalise a DOI string by stripping leading `https://doi.org/`, `http://dx.doi.org/`
    or `doi:` prefixes.
    """
    s = raw_doi.strip()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^doi:\s*", "", s, flags=re.IGNORECASE)
    return s.strip()


def lookup_registry_metadata(
    doi: Optional[str] = None,
    eprint: Optional[str] = None,
    use_cache: bool = True,
    offline_only: bool = False,
) -> Dict[str, Any]:
    """
    Query Crossref (standard DOIs), DataCite (`10.48550/arXiv.*` and DataCite DOIs)
    or the arXiv Atom API (`eprint`) for canonical bibliographic metadata.

    Every query is persisted in `OUTPUT/cache/bib-lookup-<sha256>.json` so the entire
    validation pipeline runs offline once cached.
    """
    norm_doi = clean_doi(doi) if doi else ""
    norm_eprint = (eprint or "").strip()

    if not norm_doi and not norm_eprint:
        return {"found": False, "source": "none", "reason": "no_doi_or_eprint"}

    request_payload = {
        "service": "bib-registry-v1",
        "doi": norm_doi.lower(),
        "eprint": norm_eprint.lower(),
    }

    if offline_only:
        digest = compute_cache_key(request_payload)
        cache_path = CACHE_DIR / f"bib-lookup-{digest[:16]}.json"
        if cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as fh:
                rec = json.load(fh)
            rec["from_cache"] = True
            return rec
        return {"found": False, "source": "offline-cache-miss", "reason": "not_in_local_cache"}

    def _query_datacite(target_doi: str) -> Optional[Dict[str, Any]]:
        url = f"https://api.datacite.org/dois/{requests.utils.quote(target_doi)}"
        resp = requests.get(url, headers={"User-Agent": BIB_USER_AGENT}, timeout=15)
        if resp.status_code != 200:
            return None
        attrs = resp.json().get("data", {}).get("attributes", {})
        titles = attrs.get("titles") or []
        reg_title = titles[0].get("title", "") if titles else ""
        creators = attrs.get("creators") or []
        author_surnames: List[str] = []
        for cr in creators:
            fam = cr.get("familyName") or cr.get("name") or ""
            toks = re.findall(r"[a-z0-9]+", strip_latex_markup(fam).lower())
            if toks:
                author_surnames.append(toks[-1])
        years: List[int] = []
        pub_yr = attrs.get("publicationYear")
        if pub_yr is not None:
            try:
                years.append(int(pub_yr))
            except ValueError:
                pass
        for dt_item in attrs.get("dates") or []:
            ym = re.match(r"(\d{4})", str(dt_item.get("date", "")))
            if ym:
                years.append(int(ym.group(1)))
        return {
            "found": True,
            "source": "DataCite",
            "doi": target_doi,
            "title": reg_title,
            "author_surnames": author_surnames,
            "years": sorted(set(years)),
            "volume": "",
            "first_page": "",
        }

    def _query_crossref(target_doi: str) -> Optional[Dict[str, Any]]:
        url = f"https://api.crossref.org/works/{requests.utils.quote(target_doi)}"
        resp = requests.get(url, headers={"User-Agent": BIB_USER_AGENT}, timeout=15)
        if resp.status_code != 200:
            return None
        msg = resp.json().get("message", {})
        titles = msg.get("title") or []
        subtitles = msg.get("subtitle") or []
        reg_title = " ".join([titles[0] if titles else "", subtitles[0] if subtitles else ""]).strip()
        authors = msg.get("author") or []
        author_surnames: List[str] = []
        for au in authors:
            fam = au.get("family") or au.get("name") or ""
            toks = re.findall(r"[a-z0-9]+", strip_latex_markup(fam).lower())
            if toks:
                author_surnames.append(toks[-1])
        years: List[int] = []
        for date_key in ("published-print", "published-online", "issued", "published"):
            dp = (msg.get(date_key) or {}).get("date-parts") or []
            if dp and dp[0] and dp[0][0] is not None:
                years.append(int(dp[0][0]))
        page_raw = str(msg.get("page") or msg.get("article-number") or "").strip()
        first_page = re.split(r"[-–,]", page_raw)[0].strip() if page_raw else ""
        return {
            "found": True,
            "source": "Crossref",
            "doi": msg.get("DOI", target_doi),
            "title": reg_title,
            "author_surnames": author_surnames,
            "years": sorted(set(years)),
            "volume": str(msg.get("volume") or "").strip(),
            "first_page": first_page,
        }

    def _query_arxiv(arxiv_id: str) -> Optional[Dict[str, Any]]:
        url = f"https://export.arxiv.org/api/query?id_list={requests.utils.quote(arxiv_id)}"
        resp = requests.get(url, headers={"User-Agent": BIB_USER_AGENT}, timeout=15)
        if resp.status_code != 200:
            return None
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entry_el = root.find("atom:entry", ns)
        if entry_el is None:
            return None
        title_el = entry_el.find("atom:title", ns)
        pub_el = entry_el.find("atom:published", ns)
        upd_el = entry_el.find("atom:updated", ns)
        if pub_el is None or title_el is None:
            return None
        reg_title = re.sub(r"\s+", " ", (title_el.text or "")).strip()
        author_surnames: List[str] = []
        for au_el in entry_el.findall("atom:author/atom:name", ns):
            toks = re.findall(r"[a-z0-9]+", strip_latex_markup(au_el.text or "").lower())
            if toks:
                author_surnames.append(toks[-1])
        years: List[int] = []
        for dt_el in (pub_el, upd_el):
            if dt_el is not None and dt_el.text:
                ym = re.match(r"(\d{4})", dt_el.text.strip())
                if ym:
                    years.append(int(ym.group(1)))
        return {
            "found": True,
            "source": "arXiv",
            "doi": norm_doi or f"10.48550/arXiv.{arxiv_id}",
            "title": reg_title,
            "author_surnames": author_surnames,
            "years": sorted(set(years)),
            "volume": "",
            "first_page": "",
        }

    def _query_semantic_scholar(target_doi: str) -> Optional[Dict[str, Any]]:
        url = (
            "https://api.semanticscholar.org/graph/v1/paper/DOI:"
            f"{requests.utils.quote(target_doi)}"
            "?fields=title,authors,year,journal"
        )
        resp = requests.get(url, headers={"User-Agent": BIB_USER_AGENT}, timeout=15)
        if resp.status_code != 200:
            return None
        data = resp.json()
        reg_title = str(data.get("title") or "").strip()
        author_surnames: List[str] = []
        for au in data.get("authors") or []:
            toks = re.findall(
                r"[a-z0-9]+", strip_latex_markup(au.get("name") or "").lower()
            )
            if toks:
                author_surnames.append(toks[-1])
        years: List[int] = []
        if data.get("year") is not None:
            years.append(int(data["year"]))
        journal_info = data.get("journal") or {}
        vol = str(journal_info.get("volume") or "").strip()
        pages = str(journal_info.get("pages") or "").strip()
        first_page = re.split(r"[-–,]", pages)[0].strip() if pages else ""
        return {
            "found": True,
            "source": "SemanticScholar",
            "doi": target_doi,
            "title": reg_title,
            "author_surnames": author_surnames,
            "years": years,
            "volume": vol,
            "first_page": first_page,
        }

    def _invoke() -> Dict[str, Any]:
        # Route `10.48550/arXiv.*` DOIs directly to DataCite (and arXiv fallback),
        # because arXiv registers DOIs through DataCite rather than Crossref.
        if norm_doi.lower().startswith("10.48550/arxiv."):
            rec = _query_datacite(norm_doi)
            if rec is not None:
                return rec
            inferred_eprint = norm_eprint or re.sub(
                r"^10\.48550/arxiv\.", "", norm_doi, flags=re.IGNORECASE
            )
            rec = _query_arxiv(inferred_eprint)
            if rec is not None:
                return rec
            return {"found": False, "source": "DataCite/arXiv", "doi": norm_doi, "reason": "http_404"}

        if norm_doi:
            rec = _query_crossref(norm_doi)
            if rec is not None:
                return rec
            rec = _query_datacite(norm_doi)
            if rec is not None:
                return rec
            rec = _query_semantic_scholar(norm_doi)
            if rec is not None:
                return rec
            return {
                "found": False,
                "source": "Crossref/DataCite/SemanticScholar",
                "doi": norm_doi,
                "reason": "http_404",
            }

        rec = _query_arxiv(norm_eprint)
        if rec is not None:
            return rec
        return {"found": False, "source": "arXiv", "doi": "", "reason": "http_404"}

    try:
        if use_cache:
            return load_or_compute_cached("bib-lookup", request_payload, _invoke)
        return _invoke()
    except requests.RequestException as exc:
        return {
            "found": False,
            "source": "network-error",
            "doi": norm_doi,
            "reason": f"{type(exc).__name__}",
        }


OPENAI_COMPAT_PROVIDERS: Dict[str, Dict[str, Optional[str]]] = {
    "ollama": {
        "url": f"{OLLAMA_BASE_URL}/v1/chat/completions",
        "env_key": None,
        "model": "qwen2.5:1.5b",
    },
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "env_key": "GROQ_API_KEY",
        "model": "llama-3.3-70b-versatile",
    },
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "env_key": "GEMINI_API_KEY",
        "model": "gemini-2.5-flash",
    },
    "github": {
        "url": "https://models.inference.ai.azure.com/chat/completions",
        "env_key": "GITHUB_TOKEN",
        "model": "gpt-4o-mini",
    },
    "openrouter": {
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "env_key": "OPENROUTER_API_KEY",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
    },
}


def call_openai_compat_chat(
    provider: str,
    prompt: str,
    system: str = "You are a concise mathematical epidemiologist.",
    temperature: float = 0.0,
    timeout_sec: float = 60.0,
    json_mode: bool = False,
) -> str:
    """
    Send one chat-completion request to an OpenAI-compatible endpoint
    (Ollama, GroqCloud, Google AI Studio, GitHub Models or OpenRouter) and return the reply text.
    """
    if provider not in OPENAI_COMPAT_PROVIDERS:
        raise ValueError(f"Unknown provider '{provider}'. Expected one of {list(OPENAI_COMPAT_PROVIDERS)}.")
    cfg = OPENAI_COMPAT_PROVIDERS[provider]

    headers: Dict[str, str] = {"Content-Type": "application/json"}
    env_key = cfg["env_key"]
    if env_key is not None:
        api_key = os.environ.get(env_key, "").strip()
        if not api_key:
            raise RuntimeError(
                f"Environment variable {env_key} is not set. "
                f"Export it in your shell or .env file before calling provider='{provider}'."
            )
        headers["Authorization"] = f"Bearer {api_key}"

    payload: Dict[str, Any] = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    resp = requests.post(str(cfg["url"]), headers=headers, json=payload, timeout=timeout_sec)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def boltzmann_gibbs(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Numerically stable Boltzmann-Gibbs map (softmax with temperature) mapping
    any vector z in R^V onto the open probability simplex Delta_{V-1}.
    """
    arr = np.asarray(z, dtype=np.float64)
    scaled = arr / float(temperature)
    shifted = scaled - np.max(scaled)
    weights = np.exp(shifted)
    return weights / np.sum(weights)


def shannon_entropy(p: np.ndarray) -> float:
    """
    Shannon entropy H(p) = - sum_j p_j ln(p_j) in nats for p in Delta_{V-1}.
    """
    arr = np.asarray(p, dtype=np.float64)
    pos = arr[arr > 0.0]
    return float(-np.sum(pos * np.log(pos)))


def so2_block_rotation(position_index: int, dim: int, base: float = 10000.0) -> np.ndarray:
    """
    Construct the d x d orthogonal block-diagonal rotation matrix R_m in SO(2)^(d/2)
    for sequence position m (0-indexed). Because R_m^T R_j = R_{j - m}, inner
    products depend strictly on relative lag (j - m).
    """
    if dim % 2 != 0:
        raise ValueError("Dimension d_k must be even for 2x2 SO(2) blocks.")
    rot = np.zeros((dim, dim), dtype=np.float64)
    for r in range(dim // 2):
        omega_r = base ** (-2.0 * r / dim)
        angle = position_index * omega_r
        c, s = float(np.cos(angle)), float(np.sin(angle))
        rot[2 * r : 2 * r + 2, 2 * r : 2 * r + 2] = np.array([[c, -s], [s, c]])
    return rot


def row_boltzmann_gibbs(score_matrix: np.ndarray) -> np.ndarray:
    """
    Apply the Boltzmann-Gibbs map independently to each row of an n x n matrix
    (with -inf entries in the strict upper triangle mapped cleanly to 0).
    """
    scores = np.asarray(score_matrix, dtype=np.float64)
    row_max = np.max(scores, axis=1, keepdims=True)
    exp_shifted = np.exp(scores - row_max)
    row_sums = np.sum(exp_shifted, axis=1, keepdims=True)
    return exp_shifted / row_sums


def sir_rhs(t: float, state: Any, parms: Dict[str, Any]) -> np.ndarray:
    """
    Right-hand side of the deterministic Kermack-McKendrick SIR ODE system.
    """
    S, I, _R = float(state[0]), float(state[1]), float(state[2])
    infection_flow = float(parms["beta"]) * S * I / float(parms["N"])
    recovery_flow = float(parms["gamma"]) * I
    return np.array([-infection_flow, infection_flow - recovery_flow, recovery_flow], dtype=np.float64)


def simulate_sir(parms: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
    """
    Numerically integrate the reference SIR ODE over [0, t_end] with step dt.
    """
    from scipy.integrate import solve_ivp

    if parms is None:
        parms = get_base_p()
    t_end = float(parms["t_end"])
    dt = float(parms["dt"])
    times = np.arange(0.0, t_end + 1e-12, dt, dtype=np.float64)
    init_state = np.array(
        [
            float(parms["N"]) - float(parms["I0"]) - float(parms["R0_init"]),
            float(parms["I0"]),
            float(parms["R0_init"]),
        ],
        dtype=np.float64,
    )
    sol = solve_ivp(
        fun=lambda t, y: sir_rhs(t, y, parms),
        t_span=(0.0, t_end),
        y0=init_state,
        t_eval=times,
        method="LSODA",
        rtol=1e-8,
        atol=1e-10,
    )
    return {
        "time": sol.t,
        "S": sol.y[0],
        "I": sol.y[1],
        "R": sol.y[2],
    }


def fit_relu_hinge_net(x_train: np.ndarray, y_train: np.ndarray, n_units: int) -> Dict[str, np.ndarray]:
    """
    Fit a 2-layer rectified linear network f(t) = c0 + c1*t + sum_j w_j max(0, t - knot_j)
    using evenly spaced interior knots and ridge-stabilised least squares.
    """
    x_arr = np.asarray(x_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)
    knots = np.linspace(float(np.min(x_arr)), float(np.max(x_arr)), n_units + 2)[1:-1]
    hinge_cols = np.column_stack([np.maximum(0.0, x_arr - k) for k in knots])
    design_mat = np.column_stack([np.ones_like(x_arr), x_arr, hinge_cols])
    reg_diag = np.diag(np.concatenate(([0.0, 0.0], np.full(n_units, 1e-6))))
    coeffs = np.linalg.solve(design_mat.T @ design_mat + reg_diag, design_mat.T @ y_arr)
    return {"knots": knots, "coeffs": coeffs}


def eval_relu_hinge_net(model: Dict[str, np.ndarray], x_eval: np.ndarray) -> np.ndarray:
    """
    Evaluate a fitted 2-layer max(0, z) hinge network at arbitrary query points.
    """
    x_arr = np.asarray(x_eval, dtype=np.float64)
    hinge_cols = np.column_stack([np.maximum(0.0, x_arr - k) for k in model["knots"]])
    design_mat = np.column_stack([np.ones_like(x_arr), x_arr, hinge_cols])
    return design_mat @ model["coeffs"]


def train_two_layer_mlp_gd(
    x_train: np.ndarray,
    y_train: np.ndarray,
    hidden_width: int = 16,
    step_size: float = 0.04,
    n_steps: int = 1500,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Train a 2-layer feedforward network f_theta(x) = W2 * tanh(W1 * x + b1) + b2
    from scratch via reverse-mode chain rule and gradient descent.
    """
    rng = np.random.default_rng(seed)
    x_arr = np.asarray(x_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)
    n_obs = x_arr.size

    x_min = float(np.min(x_arr))
    x_span = float(np.max(x_arr)) - x_min
    x_scaled = (2.0 * (x_arr - x_min) / x_span - 1.0).reshape(1, n_obs)

    y_scale = float(np.max(np.abs(y_arr)))
    y_scaled = (y_arr / y_scale).reshape(1, n_obs)

    W1 = rng.normal(0.0, 1.2, size=(hidden_width, 1))
    b1 = np.linspace(-1.0, 1.0, hidden_width).reshape(hidden_width, 1)
    W2 = rng.normal(0.0, 0.3, size=(1, hidden_width))
    b2 = np.zeros((1, 1), dtype=np.float64)

    one_row = np.ones((1, n_obs), dtype=np.float64)
    loss_history = np.zeros(n_steps, dtype=np.float64)

    for step in range(n_steps):
        Z1 = W1 @ x_scaled + b1 @ one_row
        A1 = np.tanh(Z1)
        Y_hat = W2 @ A1 + b2 @ one_row

        residual = Y_hat - y_scaled
        loss_history[step] = 0.5 * float(np.mean(residual ** 2))

        delta2 = residual / n_obs
        grad_W2 = delta2 @ A1.T
        grad_b2 = np.sum(delta2, axis=1, keepdims=True)

        delta1 = (W2.T @ delta2) * (1.0 - A1 ** 2)
        grad_W1 = delta1 @ x_scaled.T
        grad_b1 = np.sum(delta1, axis=1, keepdims=True)

        W1 -= step_size * grad_W1
        b1 -= step_size * grad_b1
        W2 -= step_size * grad_W2
        b2 -= step_size * grad_b2

    return {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "x_min": x_min,
        "x_span": x_span,
        "y_scale": y_scale,
        "loss_history": loss_history,
    }


def rk4_integrate(
    rhs_fn,
    u0: np.ndarray,
    t_span: Tuple[float, float],
    dt: float,
    parms: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Classical fourth-order Runge-Kutta integrator on a uniform time grid matching
    the Julia rk4_integrate helper.
    """
    t0, tf = float(t_span[0]), float(t_span[1])
    n_steps = round((tf - t0) / dt)
    times = np.linspace(t0, t0 + n_steps * dt, n_steps + 1)
    u = np.asarray(u0, dtype=np.float64).copy()
    traj = np.empty((n_steps + 1, u.size), dtype=np.float64)
    traj[0, :] = u

    for step in range(n_steps):
        t = float(times[step])
        k1 = np.asarray(rhs_fn(u, parms, t), dtype=np.float64)
        k2 = np.asarray(rhs_fn(u + 0.5 * dt * k1, parms, t + 0.5 * dt), dtype=np.float64)
        k3 = np.asarray(rhs_fn(u + 0.5 * dt * k2, parms, t + 0.5 * dt), dtype=np.float64)
        k4 = np.asarray(rhs_fn(u + dt * k3, parms, t + dt), dtype=np.float64)
        u = u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj[step + 1, :] = u

    return times, traj


def gillespie_sir_single(
    N: int,
    I0: int,
    beta: float,
    gamma: float,
    t_end: float,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """
    Simulate one exact continuous-time Markov chain trajectory of the stochastic
    SIR epidemic via Doob-Gillespie's direct method on an integer-day grid.
    """
    S = int(N) - int(I0)
    I = int(I0)
    R = 0
    cum_inf = int(I0)
    t = 0.0

    day_grid = np.arange(0.0, t_end + 1e-12, 1.0, dtype=np.float64)
    n_days = day_grid.size
    S_grid = np.zeros(n_days, dtype=np.int64)
    I_grid = np.zeros(n_days, dtype=np.int64)
    R_grid = np.zeros(n_days, dtype=np.int64)
    C_grid = np.zeros(n_days, dtype=np.int64)

    grid_idx = 0
    while grid_idx < n_days and day_grid[grid_idx] <= t:
        S_grid[grid_idx] = S
        I_grid[grid_idx] = I
        R_grid[grid_idx] = R
        C_grid[grid_idx] = cum_inf
        grid_idx += 1

    while t < t_end and I > 0:
        rate_inf = beta * S * I / N
        rate_rec = gamma * I
        total_rate = rate_inf + rate_rec
        if total_rate <= 0.0:
            break
        dt_wait = float(-np.log(rng.random()) / total_rate)
        t_next = t + dt_wait

        while grid_idx < n_days and day_grid[grid_idx] <= t_next:
            S_grid[grid_idx] = S
            I_grid[grid_idx] = I
            R_grid[grid_idx] = R
            C_grid[grid_idx] = cum_inf
            grid_idx += 1

        t = t_next
        if rng.random() * total_rate < rate_inf:
            S -= 1
            I += 1
            cum_inf += 1
        else:
            I -= 1
            R += 1

    while grid_idx < n_days:
        S_grid[grid_idx] = S
        I_grid[grid_idx] = I
        R_grid[grid_idx] = R
        C_grid[grid_idx] = cum_inf
        grid_idx += 1

    return {
        "day": day_grid,
        "S": S_grid,
        "I": I_grid,
        "R": R_grid,
        "cum_infections": C_grid,
    }


def train_toy_embedding_gd(
    corpus_lines: List[str],
    vocab: List[str],
    E0: np.ndarray,
    W0: np.ndarray,
    step_size: float = 0.5,
    n_steps: int = 150,
) -> Dict[str, Any]:
    """
    Train a two-matrix next-token embedding bottleneck (E in M_{dV}, W in M_{Vd})
    on adjacent token pairs extracted from corpus_lines by explicit full-batch
    gradient descent on average negative multinomial log-likelihood.
    """
    token_to_id = {tok: idx for idx, tok in enumerate(vocab)}
    pairs: List[Tuple[int, int]] = []
    for raw_line in corpus_lines:
        ln = raw_line.strip()
        if not ln:
            continue
        ids = [token_to_id[w] for w in ln.split()]
        for k in range(len(ids) - 1):
            pairs.append((ids[k], ids[k + 1]))

    n_pairs = len(pairs)
    V = len(vocab)
    E = np.array(E0, dtype=float, copy=True)
    W = np.array(W0, dtype=float, copy=True)

    def eval_loss_and_grads(E_mat: np.ndarray, W_mat: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        gE = np.zeros_like(E_mat)
        gW = np.zeros_like(W_mat)
        total_loss = 0.0
        for a, b in pairs:
            c_vec = E_mat[:, a]
            z = W_mat @ c_vec
            z_shift = np.exp(z - np.max(z))
            p = z_shift / np.sum(z_shift)
            total_loss -= float(np.log(p[b])) / n_pairs
            dz = p.copy()
            dz[b] -= 1.0
            dz /= n_pairs
            gW += np.outer(dz, c_vec)
            gE[:, a] += W_mat.T @ dz
        return total_loss, gE, gW

    loss_history: List[float] = []
    snapshots: List[np.ndarray] = []
    for step in range(n_steps + 1):
        loss_val, gE, gW = eval_loss_and_grads(E, W)
        loss_history.append(loss_val)
        snapshots.append(E.copy())
        if step < n_steps:
            E -= step_size * gE
            W -= step_size * gW

    pred_probs = np.zeros((V, V), dtype=float)
    for a in range(V):
        z = W @ E[:, a]
        z_shift = np.exp(z - np.max(z))
        pred_probs[a, :] = z_shift / np.sum(z_shift)

    return {
        "E": E,
        "W": W,
        "pairs": pairs,
        "loss_history": np.array(loss_history, dtype=float),
        "snapshots": snapshots,
        "pred_probs": pred_probs,
    }
