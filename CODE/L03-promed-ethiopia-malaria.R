# Lecture 3 (Case Study 1 -- Real-world follow-up) in R: extracting structured
# surveillance records from 14 real ProMED-mail dispatches on malaria in
# Ethiopia using cached local LLM extraction and deterministic verification.
#
# Run from the repository root:
#   Rscript CODE/L03-promed-ethiopia-malaria.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

data_dir <- file.path(repo_root, "DATA")
output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

PROMED_SCHEMA <- list(
  type = "object",
  properties = list(
    region = list(type = "string"),
    cases_text = list(type = "string"),
    deaths_text = list(type = "string"),
    time_window = list(type = "string"),
    source_cited = list(type = "string")
  ),
  required = list("region", "cases_text", "deaths_text", "time_window", "source_cited")
)

ETHIOPIAN_REGIONS <- list(
  "afar" = "Afar",
  "oromia" = "Oromia",
  "(or)" = "Oromia",
  "amhara" = "Amhara",
  "(am)" = "Amhara",
  "tigray" = "Tigray",
  "(ti)" = "Tigray",
  "gambella" = "Gambella",
  "dire dawa" = "Dire Dawa"
)

trim_dispatch_body <- function(body, max_chars = 1000L) {
  pos <- regexpr("Date:", body, fixed = TRUE)[1L]
  lead <- if (pos > 0L) substr(body, pos, nchar(body, type = "chars")) else body
  trimws(substr(lead, 1L, max_chars))
}

parse_count_text <- function(raw_val) {
  s <- tolower(trimws(as.character(raw_val)))
  if (!nzchar(s) || s %in% c("none", "n/a", "na", "not reported", "not stated", "unknown", "-1")) {
    return(NA_integer_)
  }
  m_mil <- regexec("(\\d+(?:\\.\\d+)?)\\s*million", s, perl = TRUE)
  p_mil <- regmatches(s, m_mil)[[1L]]
  if (length(p_mil) >= 2L) {
    return(as.integer(round(as.numeric(p_mil[2L]) * 1e6)))
  }
  m_thou <- regexec("(\\d+(?:\\.\\d+)?)\\s*thousand", s, perl = TRUE)
  p_thou <- regmatches(s, m_thou)[[1L]]
  if (length(p_thou) >= 2L) {
    return(as.integer(round(as.numeric(p_thou[2L]) * 1e3)))
  }
  m_num <- regexec("\\d[\\d,\\s]*\\d|\\d", s, perl = TRUE)
  p_num <- regmatches(s, m_num)[[1L]]
  if (length(p_num) >= 1L) {
    digits <- gsub("[\\s,]", "", p_num[1L], perl = TRUE)
    return(as.integer(digits))
  }
  NA_integer_
}

infer_region_and_scope <- function(llm_region, subject, cases, deaths) {
  subj_low <- tolower(subject)
  if (grepl("stephensi", subj_low, fixed = TRUE) && is.na(cases) && is.na(deaths)) {
    return(list(region = "National (vector)", scope = "entomological"))
  }
  reg_low <- tolower(llm_region)
  for (key in names(ETHIOPIAN_REGIONS)) {
    if (grepl(key, reg_low, fixed = TRUE) || grepl(key, subj_low, fixed = TRUE)) {
      return(list(region = ETHIOPIAN_REGIONS[[key]], scope = "regional"))
    }
  }
  list(region = "National", scope = "national")
}

infer_metric_type <- function(scope, time_window, raw_body) {
  if (scope == "entomological") {
    return("vector_alert")
  }
  win_low <- tolower(time_window)
  body_lead <- tolower(substr(raw_body, 1L, 1200L))
  if (grepl("week", win_low, fixed = TRUE) ||
      grepl("within just one week", body_lead, fixed = TRUE) ||
      grepl("weekly", body_lead, fixed = TRUE)) {
    return("weekly_incidence")
  }
  if (scope == "national") {
    return("cumulative_ytd")
  }
  "multi_month_tally"
}

number_grounded_in_text <- function(value, raw_text) {
  if (is.na(value)) {
    return(TRUE)
  }
  compact_text <- gsub("(?<=\\d)[\\s,]+(?=\\d)", "", raw_text, perl = TRUE)
  if (grepl(as.character(value), compact_text, fixed = TRUE)) {
    return(TRUE)
  }
  if (value >= 1000000L && (value %% 100000L == 0L)) {
    millions_str <- sprintf("%.1f", value / 1e6)
    pat <- sprintf("\\b%s\\s*million\\b", gsub("\\.", "\\\\.", millions_str, perl = TRUE))
    if (grepl(pat, raw_text, ignore.case = TRUE, perl = TRUE)) {
      return(TRUE)
    }
  }
  FALSE
}

audit_and_deduplicate <- function(records) {
  audited <- vector("list", length(records))
  event_counter <- 0L
  seen_events <- list()

  for (i in seq_along(records)) {
    rec <- records[[i]]
    dt <- as.Date(rec$date_iso)
    raw_body <- rec$`_raw_body`

    cases <- parse_count_text(rec$cases_text)
    deaths <- parse_count_text(rec$deaths_text)
    loc <- infer_region_and_scope(rec$region, rec$`_subject`, cases, deaths)
    canon_region <- loc$region
    scope <- loc$scope
    metric_type <- infer_metric_type(scope, rec$time_window, raw_body)

    cases_grounded <- number_grounded_in_text(cases, raw_body)
    deaths_grounded <- number_grounded_in_text(deaths, raw_body)
    grounded_ok <- cases_grounded && deaths_grounded

    cfr_plausible <- TRUE
    if (!is.na(cases) && !is.na(deaths) && cases > 0L) {
      if ((deaths / cases) > 0.20) {
        cfr_plausible <- FALSE
      }
    }

    matched_event_id <- NA_integer_
    for (prev in seen_events) {
      day_gap <- abs(as.integer(dt - prev$dt))
      if (day_gap <= 2L && prev$scope == scope && prev$canon_region == canon_region) {
        matched_event_id <- prev$event_id
        break
      }
    }

    if (is.na(matched_event_id)) {
      event_counter <- event_counter + 1L
      event_id <- event_counter
      is_duplicate <- FALSE
      seen_events[[length(seen_events) + 1L]] <- list(
        event_id = event_id,
        dt = dt,
        scope = scope,
        canon_region = canon_region
      )
    } else {
      event_id <- matched_event_id
      is_duplicate <- TRUE
    }

    flags <- character(0)
    if (is_duplicate) flags <- c(flags, sprintf("cross-list duplicate of E%02d", event_id))
    if (!cases_grounded) flags <- c(flags, sprintf("ungrounded cases=%s", as.character(cases)))
    if (!deaths_grounded) flags <- c(flags, sprintf("ungrounded deaths=%s", as.character(deaths)))
    if (!cfr_plausible) flags <- c(flags, sprintf("implausible CFR (%d/%d)", deaths, cases))

    audited[[i]] <- tibble::tibble(
      post_id = as.integer(rec$post_id),
      event_id = sprintf("E%02d", event_id),
      date_iso = rec$date_iso,
      promed_list = rec$promed_list,
      scope = scope,
      region = canon_region,
      metric_type = metric_type,
      cases_text = rec$cases_text,
      reported_cases = cases,
      reported_deaths = deaths,
      time_window = rec$time_window,
      source_cited = rec$source_cited,
      is_duplicate = is_duplicate,
      numbers_grounded = grounded_ok,
      cfr_plausible = cfr_plausible,
      audit_note = if (length(flags) > 0L) paste(flags, collapse = "; ") else "OK"
    )
  }
  dplyr::bind_rows(audited)
}

posts <- jsonlite::fromJSON(file.path(data_dir, "promed-ethiopia-malaria.json"), simplifyVector = FALSE)
extracted <- vector("list", length(posts))

for (idx in seq_along(posts)) {
  post <- posts[[idx]]
  lead_text <- trim_dispatch_body(post$body, max_chars = 1000L)
  prompt <- paste0(
    "Read this ProMED-mail dispatch about MALARIA in Ethiopia and fill the JSON fields.\n",
    "Rules:\n",
    "- cases_text: copy the main MALARIA case count verbatim as written in the text ",
    "(for example '4.7 million', '51 650', '17 000', '3153', '1 251 910'), or 'none' if not stated. ",
    "Do NOT copy dengue fever counts.\n",
    "- deaths_text: copy the main MALARIA death count verbatim (for example '918', '1157', '36', '13'), ",
    "or 'none' if not stated.\n",
    "- region: copy the specific Ethiopian region if this is a regional alert, otherwise write 'National'.\n",
    "- time_window: short period for the malaria count (e.g., 'Jan-Aug 2024', '1 week', '2 months').\n",
    "- source_cited: short news or agency name only (no URL).\n\n",
    sprintf("Subject: %s\n", post$subject),
    sprintf("List: %s\n", post$promed_list),
    sprintf("Date: %s\n\n", post$date_iso),
    lead_text
  )

  reply <- ollama_chat(
    model = "qwen2.5:1.5b",
    user_prompt = prompt,
    system_prompt = paste0(
      "Copy malaria surveillance strings verbatim into the JSON Schema. ",
      "Never invent counts and never copy counts belonging to other diseases."
    ),
    temperature = 0.0,
    json_schema = PROMED_SCHEMA,
    num_ctx = 1024L,
    num_predict = 140L,
    use_cache = TRUE,
    cache_namespace = sprintf("L03-promed-%02d", idx)
  )
  parsed <- jsonlite::fromJSON(reply$content, simplifyVector = FALSE)
  parsed$post_id <- idx
  parsed$date_iso <- post$date_iso
  parsed$promed_list <- post$promed_list
  parsed$`_subject` <- post$subject
  parsed$`_raw_body` <- post$body
  extracted[[idx]] <- parsed
}

audited_df <- audit_and_deduplicate(extracted)
out_csv <- file.path(output_dir, "L03-promed-ethiopia-malaria.csv")
readr::write_csv(audited_df, out_csv, na = "")

n_posts <- nrow(audited_df)
n_unique <- sum(!audited_df$is_duplicate)
n_dups <- sum(audited_df$is_duplicate)
n_ungrounded <- sum(!audited_df$numbers_grounded)

cat(sprintf(
  "Wrote %s: %d ProMED dispatches -> %d distinct events (%d cross-list duplicates), %d ungrounded numeric extraction(s).\n",
  out_csv, n_posts, n_unique, n_dups, n_ungrounded
))
for (k in seq_len(n_posts)) {
  rc <- if (is.na(audited_df$reported_cases[k])) "" else as.character(audited_df$reported_cases[k])
  rd <- if (is.na(audited_df$reported_deaths[k])) "" else as.character(audited_df$reported_deaths[k])
  cat(sprintf(
    "  P%02d [%s] %s %-8s | %-13s | %-17s | cases=%9s (%s) | deaths=%5s | %s\n",
    audited_df$post_id[k], audited_df$event_id[k], audited_df$date_iso[k],
    audited_df$promed_list[k], audited_df$scope[k], audited_df$region[k],
    rc, audited_df$cases_text[k], rd, audited_df$audit_note[k]
  ))
}
