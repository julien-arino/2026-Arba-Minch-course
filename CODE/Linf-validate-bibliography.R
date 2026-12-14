# Lecture L-infinity in R: deterministic bibliography validator against LLM
# citation fabrication, hijacked DOIs and metadata scrambling.
#
# Run from the repository root:
#   Rscript CODE/Linf-validate-bibliography.R
#   Rscript CODE/Linf-validate-bibliography.R --offline
#   Rscript CODE/Linf-validate-bibliography.R --bib path/to/manuscript.bib

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

REQUIRED_FIELDS_BY_TYPE <- list(
  article = c("author", "title", "journal", "year"),
  inproceedings = c("author", "title", "booktitle", "year"),
  book = c("author", "title", "publisher", "year"),
  techreport = c("author", "title", "institution", "year"),
  misc = c("author", "title", "year")
)

TITLE_DICE_THRESHOLD <- 0.60

sorensen_dice_similarity <- function(tokens_a, tokens_b) {
  if (length(tokens_a) == 0L || length(tokens_b) == 0L) return(0.0)
  overlap <- length(intersect(tokens_a, tokens_b))
  (2.0 * overlap) / (length(tokens_a) + length(tokens_b))
}

audit_single_entry <- function(entry, use_cache = TRUE, offline_only = FALSE) {
  etype <- entry$entry_type
  cite_key <- entry$cite_key
  fields <- entry$fields

  required <- if (etype %in% names(REQUIRED_FIELDS_BY_TYPE)) REQUIRED_FIELDS_BY_TYPE[[etype]] else c("author", "title", "year")
  missing_fields <- character(0)
  for (req in required) {
    val <- if (!is.null(fields[[req]])) fields[[req]] else ""
    ed_val <- if (!is.null(fields[["editor"]])) fields[["editor"]] else ""
    if (!nzchar(val) && !(req == "author" && nzchar(ed_val))) {
      missing_fields <- c(missing_fields, req)
    }
  }

  raw_doi <- if (!is.null(fields$doi)) fields$doi else ""
  norm_doi <- if (nzchar(raw_doi)) clean_doi(raw_doi) else ""
  eprint <- trimws(if (!is.null(fields$eprint)) fields$eprint else "")
  url <- trimws(if (!is.null(fields$url)) fields$url else "")
  bib_title <- if (!is.null(fields$title)) fields$title else ""
  bib_author <- if (!is.null(fields$author) && nzchar(fields$author)) fields$author else if (!is.null(fields$editor)) fields$editor else ""
  bib_year_str <- trimws(if (!is.null(fields$year)) fields$year else "")
  bib_volume <- trimws(if (!is.null(fields$volume)) fields$volume else "")
  bib_pages_raw <- trimws(if (!is.null(fields$pages)) fields$pages else "")
  bib_first_page <- if (nzchar(bib_pages_raw)) trimws(strsplit(bib_pages_raw, "[-–,]", perl = TRUE)[[1L]][1L]) else ""

  bib_first_surname <- extract_first_author_surname(bib_author)
  bib_title_tokens <- normalise_title_tokens(bib_title)

  yr_m <- regmatches(bib_year_str, regexpr("\\d{4}", bib_year_str, perl = TRUE))
  bib_year <- if (length(yr_m) == 1L && nzchar(yr_m)) as.integer(yr_m) else -1L

  if (!nzchar(norm_doi) && !nzchar(eprint)) {
    status <- if (nzchar(url)) "NO_DOI_WITH_URL" else "NO_DOI_MANUAL_CHECK"
    audit_ok <- length(missing_fields) == 0L
    notes <- character(0)
    if (length(missing_fields) > 0L) notes <- c(notes, paste0("missing_fields=", paste(missing_fields, collapse = ",")))
    notes <- c(notes, if (nzchar(url)) "url_present_no_doi" else "no_doi_or_url_check_primary_source")
    return(list(
      cite_key = cite_key, entry_type = etype, doi = "", eprint = "",
      registry_source = "none", status = if (audit_ok) status else "MISSING_REQUIRED_FIELDS",
      title_dice = "", author_match = "", year_match = "", volume_match = "", page_match = "",
      audit_passed = audit_ok, audit_note = paste(notes, collapse = "; ")
    ))
  }

  reg <- lookup_registry_metadata(doi = norm_doi, eprint = eprint, use_cache = use_cache, offline_only = offline_only)
  if (!isTRUE(reg$found)) {
    reason_str <- if (!is.null(reg$reason)) reg$reason else "http_404"
    src_str <- if (!is.null(reg$source)) reg$source else "unknown"
    return(list(
      cite_key = cite_key, entry_type = etype, doi = norm_doi, eprint = eprint,
      registry_source = src_str, status = "DOI_NOT_FOUND",
      title_dice = 0.0, author_match = FALSE, year_match = FALSE, volume_match = "", page_match = "",
      audit_passed = FALSE, audit_note = sprintf("identifier_not_found (%s)", reason_str)
    ))
  }

  reg_title <- if (!is.null(reg$title)) reg$title else ""
  reg_title_tokens <- normalise_title_tokens(reg_title)
  dice <- round(sorensen_dice_similarity(bib_title_tokens, reg_title_tokens), 3)
  bib_recall <- if (length(bib_title_tokens) > 0L) length(intersect(bib_title_tokens, reg_title_tokens)) / length(bib_title_tokens) else 0.0
  title_ok <- (dice >= TITLE_DICE_THRESHOLD) || (length(bib_title_tokens) >= 4L && bib_recall >= 0.80)

  reg_surnames <- tolower(as.character(unlist(reg$author_surnames)))
  author_ok <- (length(reg_surnames) == 0L) || (bib_first_surname %in% reg_surnames)

  reg_years <- as.integer(unlist(reg$years))
  is_arxiv_doi <- startsWith(tolower(norm_doi), "10.48550/arxiv.") || (!nzchar(norm_doi) && nzchar(eprint))
  note_str <- if (!is.null(fields$note)) fields$note else ""
  note_yr_matches <- regmatches(note_str, gregexpr("\\b(19\\d{2}|20\\d{2})\\b", note_str, perl = TRUE))[[1L]]
  note_years <- as.integer(note_yr_matches)

  year_note <- ""
  if (length(reg_years) == 0L) {
    year_ok <- bib_year > 0L
  } else if (bib_year %in% reg_years) {
    year_ok <- TRUE
  } else if (etype == "book" && length(intersect(note_years, reg_years)) > 0L) {
    year_ok <- TRUE
    matched_reissue <- min(intersect(note_years, reg_years))
    year_note <- sprintf("orig_year=%d_digital_doi=%d", bib_year, matched_reissue)
  } else if (is_arxiv_doi && (etype %in% c("inproceedings", "article")) && any((bib_year - reg_years) >= 0L & (bib_year - reg_years) <= 3L)) {
    year_ok <- TRUE
    year_note <- sprintf("pub_year=%d_after_arxiv=%d", bib_year, min(reg_years))
  } else {
    year_ok <- FALSE
  }

  reg_vol <- trimws(as.character(if (!is.null(reg$volume)) reg$volume else ""))
  vol_ok <- if (nzchar(bib_volume) && nzchar(reg_vol)) (bib_volume == reg_vol) else ""

  reg_page <- trimws(as.character(if (!is.null(reg$first_page)) reg$first_page else ""))
  page_ok <- if (nzchar(bib_first_page) && nzchar(reg_page)) (bib_first_page == reg_page) else ""

  flags <- character(0)
  if (length(missing_fields) > 0L) flags <- c(flags, paste0("missing_fields=", paste(missing_fields, collapse = ",")))
  if (!title_ok) flags <- c(flags, sprintf("title_mismatch(dice=%.2f)", dice))
  if (!author_ok) flags <- c(flags, sprintf("author_mismatch(bib=%s, reg=%s)", bib_first_surname, paste(head(reg_surnames, 2L), collapse = ",")))
  if (!year_ok) flags <- c(flags, sprintf("year_mismatch(bib=%d, reg=%s)", bib_year, paste(reg_years, collapse = ",")))
  if (identical(vol_ok, FALSE)) flags <- c(flags, sprintf("volume_mismatch(bib=%s, reg=%s)", bib_volume, reg_vol))
  if (identical(page_ok, FALSE)) flags <- c(flags, sprintf("page_mismatch(bib=%s, reg=%s)", bib_first_page, reg_page))
  if (nzchar(year_note)) flags <- c(flags, year_note)

  passed <- (length(missing_fields) == 0L) && title_ok && author_ok && year_ok && !identical(vol_ok, FALSE) && !identical(page_ok, FALSE)

  list(
    cite_key = cite_key, entry_type = etype, doi = norm_doi, eprint = eprint,
    registry_source = if (!is.null(reg$source)) reg$source else "",
    status = if (passed) "VERIFIED" else "METADATA_MISMATCH",
    title_dice = dice, author_match = author_ok, year_match = year_ok,
    volume_match = vol_ok, page_match = page_ok,
    audit_passed = passed,
    audit_note = if (length(flags) > 0L) paste(flags, collapse = "; ") else "OK"
  )
}

build_synthetic_adversarial_entries <- function() {
  synthetic_bibtex <- '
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
      author  = {Code{\\c{c}}o, Cl{\\\'a}udia Torres},
      title   = {Endemic and epidemic dynamics of cholera: the role of the aquatic reservoir},
      journal = {BMC Infectious Diseases},
      year    = {2014},
      volume  = {19},
      pages   = {1},
      doi     = {10.1186/1471-2334-1-1}
    }
  '
  parse_bibtex_text(synthetic_bibtex)
}

tex_escape_plain <- function(text) {
  clean <- strip_latex_markup(text)
  clean <- gsub("&", "\\\\&", clean, fixed = TRUE)
  clean <- gsub("%", "\\\\%", clean, fixed = TRUE)
  clean <- gsub("$", "\\\\$", clean, fixed = TRUE)
  clean <- gsub("#", "\\\\#", clean, fixed = TRUE)
  clean <- gsub("_", "\\\\_", clean, fixed = TRUE)
  clean
}

write_clickable_doi_latex <- function(entries, audit_rows, tex_path, bib_label) {
  lines <- c(
    "\\documentclass[10pt,a4paper]{article}",
    "\\usepackage[utf8]{inputenc}",
    "\\usepackage[T1]{fontenc}",
    "\\usepackage{lmodern}",
    "\\usepackage[margin=2.0cm]{geometry}",
    "\\usepackage{xcolor}",
    "\\usepackage[colorlinks=true,linkcolor=blue!70!black,urlcolor=blue!70!black]{hyperref}",
    "\\definecolor{okgreen}{RGB}{0,115,75}",
    "\\definecolor{warnorange}{RGB}{213,94,0}",
    "\\definecolor{failred}{RGB}{190,25,25}",
    "\\begin{document}",
    "\\section*{Automated bibliography audit with clickable DOIs}",
    sprintf("\\noindent Source BibTeX file: \\texttt{%s}\\\\", tex_escape_plain(bib_label)),
    sprintf("Total entries audited: \\textbf{%d}", length(audit_rows)),
    "\\begin{enumerate}"
  )

  for (idx in seq_along(entries)) {
    entry <- entries[[idx]]
    audit <- audit_rows[[idx]]
    fields <- entry$fields
    cite_key <- tex_escape_plain(entry$cite_key)
    raw_auth <- if (!is.null(fields$author) && nzchar(fields$author)) fields$author else if (!is.null(fields$editor)) fields$editor else ""
    authors <- tex_escape_plain(raw_auth)
    title <- tex_escape_plain(if (!is.null(fields$title)) fields$title else "")
    venue_raw <- ""
    for (k in c("journal", "booktitle", "publisher", "institution", "howpublished")) {
      if (!is.null(fields[[k]]) && nzchar(fields[[k]])) {
        venue_raw <- fields[[k]]
        break
      }
    }
    venue <- tex_escape_plain(venue_raw)
    year <- tex_escape_plain(if (!is.null(fields$year)) fields$year else "")

    status <- audit$status
    badge <- if (status == "VERIFIED") {
      "\\textcolor{okgreen}{\\textbf{[VERIFIED]}}"
    } else if (startsWith(status, "NO_DOI")) {
      "\\textcolor{warnorange}{\\textbf{[NO-DOI / CHECK URL]}}"
    } else {
      sprintf("\\textcolor{failred}{\\textbf{[%s]}}", tex_escape_plain(status))
    }

    doi <- audit$doi
    url <- trimws(if (!is.null(fields$url)) fields$url else "")
    link_str <- if (nzchar(doi)) {
      sprintf("\\href{https://doi.org/%s}{\\texttt{doi:%s}}", doi, tex_escape_plain(doi))
    } else if (nzchar(url)) {
      sprintf("\\url{%s}", url)
    } else {
      "\\emph{No DOI or URL recorded}"
    }

    venue_part <- if (nzchar(venue)) sprintf(" \\emph{%s}.", venue) else ""
    lines <- c(lines, sprintf("  \\item %s \\texttt{%s}: %s (%s). %s.%s \\\\ %s", badge, cite_key, authors, year, title, venue_part, link_str))
  }

  lines <- c(lines, "\\end{enumerate}", "\\end{document}", "")
  writeLines(lines, tex_path, useBytes = TRUE)
}

args <- commandArgs(trailingOnly = TRUE)
bib_path <- file.path(REPO_ROOT, "SLIDES", "course-bibliography.bib")
offline <- FALSE
out_dir <- file.path(REPO_ROOT, "OUTPUT")
emit_tex <- file.path(out_dir, "Linf-verified-bibliography.tex")

i <- 1L
while (i <= length(args)) {
  flag <- args[i]
  if (flag == "--bib" && i < length(args)) {
    bib_path <- normalizePath(args[i + 1L], mustWork = TRUE)
    i <- i + 2L
  } else if (flag == "--offline") {
    offline <- TRUE
    i <- i + 1L
  } else if (flag == "--emit-tex" && i < length(args)) {
    emit_tex <- args[i + 1L]
    i <- i + 2L
  } else {
    stop("Unknown argument: ", flag)
  }
}

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
raw_bib <- readr::read_file(bib_path)
entries <- parse_bibtex_text(raw_bib)
audit_rows <- lapply(entries, audit_single_entry, use_cache = TRUE, offline_only = offline)

csv_df <- dplyr::bind_rows(lapply(audit_rows, function(r) {
  tibble::tibble(
    cite_key = as.character(r$cite_key),
    entry_type = as.character(r$entry_type),
    doi = as.character(r$doi),
    eprint = as.character(r$eprint),
    registry_source = as.character(r$registry_source),
    status = as.character(r$status),
    title_dice = if (identical(r$title_dice, "")) "" else as.character(r$title_dice),
    author_match = if (identical(r$author_match, "")) "" else as.character(r$author_match),
    year_match = if (identical(r$year_match, "")) "" else as.character(r$year_match),
    volume_match = if (identical(r$volume_match, "")) "" else as.character(r$volume_match),
    page_match = if (identical(r$page_match, "")) "" else as.character(r$page_match),
    audit_passed = as.logical(r$audit_passed),
    audit_note = as.character(r$audit_note)
  )
}))
readr::write_csv(csv_df, file.path(out_dir, "Linf-bibliography-audit.csv"), na = "")

bib_label <- if (startsWith(normalizePath(bib_path, mustWork = FALSE), REPO_ROOT)) {
  sub(paste0("^", REPO_ROOT, "/?"), "", normalizePath(bib_path, mustWork = FALSE))
} else {
  bib_path
}
write_clickable_doi_latex(entries, audit_rows, emit_tex, bib_label)

synthetic_entries <- build_synthetic_adversarial_entries()
synthetic_results <- lapply(synthetic_entries, audit_single_entry, use_cache = TRUE, offline_only = offline)

n_verified <- sum(vapply(audit_rows, function(r) r$status == "VERIFIED", logical(1L)))
n_no_doi_url <- sum(vapply(audit_rows, function(r) r$status == "NO_DOI_WITH_URL", logical(1L)))
n_no_doi_manual <- sum(vapply(audit_rows, function(r) r$status == "NO_DOI_MANUAL_CHECK", logical(1L)))
n_failed <- sum(vapply(audit_rows, function(r) !r$audit_passed, logical(1L)))
failed_keys <- vapply(Filter(function(r) !r$audit_passed, audit_rows), function(r) r$cite_key, character(1L))

summary_obj <- list(
  bib_file = basename(bib_path),
  total_entries = length(audit_rows),
  verified_via_registry = n_verified,
  no_doi_with_url = n_no_doi_url,
  no_doi_manual_check = n_no_doi_manual,
  failed_entries = n_failed,
  failed_keys = as.list(failed_keys),
  synthetic_adversarial_tests_note = paste0(
    "Synthetic BibTeX entries constructed to test detection of ",
    "fabricated DOIs, hijacked DOIs and scrambled metadata"
  ),
  synthetic_adversarial_results = lapply(synthetic_results, function(r) {
    list(cite_key = r$cite_key, status = r$status, audit_passed = r$audit_passed, audit_note = r$audit_note)
  })
)

jsonlite::write_json(summary_obj, file.path(out_dir, "Linf-bibliography-audit.json"), auto_unbox = TRUE, pretty = TRUE)

cat(sprintf("Audited %d entries in %s:\n", length(audit_rows), basename(bib_path)))
cat(sprintf("  VERIFIED (Crossref / DataCite / arXiv): %d\n", n_verified))
cat(sprintf("  NO_DOI_WITH_URL (grey literature / web): %d\n", n_no_doi_url))
cat(sprintf("  NO_DOI_MANUAL_CHECK (historical report): %d\n", n_no_doi_manual))
cat(sprintf("  FAILED:                                  %d\n", n_failed))
for (r in audit_rows) {
  if (!r$audit_passed) {
    cat(sprintf("    [FAIL] %s: %s -> %s\n", r$cite_key, r$status, r$audit_note))
  }
}
cat("\nSynthetic adversarial self-test (3 deliberate LLM failure traps):\n")
for (r in synthetic_results) {
  caught <- if (!r$audit_passed) "CAUGHT" else "MISSED"
  cat(sprintf("  [%s] %s: %s (%s)\n", caught, r$cite_key, r$status, r$audit_note))
}
