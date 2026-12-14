# Lecture 3 (Case Study 1) in R: turning semi-structured Arba Minch Town
# weekly malaria surveillance bulletins into a tidy CSV table via schema-masked
# local LLM extraction, followed by deterministic conservation-law auditing.
#
# Run from the repository root:
#   Rscript CODE/L03-bulletin-extraction.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

data_dir <- file.path(repo_root, "DATA")
output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

BULLETIN_SCHEMA <- list(
  type = "object",
  properties = list(
    epi_week = list(type = "integer", enum = as.list(1:53)),
    week_end_iso = list(type = "string"),
    tested = list(type = "integer"),
    confirmed_cases = list(type = "integer"),
    pf_cases = list(type = "integer"),
    pv_cases = list(type = "integer"),
    cumulative_cases = list(type = "integer"),
    severe_admissions = list(type = "integer"),
    deaths = list(type = "integer")
  ),
  required = list(
    "epi_week", "week_end_iso", "tested", "confirmed_cases",
    "pf_cases", "pv_cases", "cumulative_cases", "severe_admissions", "deaths"
  )
)

split_bulletins <- function(raw_text) {
  chunks <- strsplit(raw_text, "===\\s*BULLETIN\\s+\\d+\\s*===", perl = TRUE)[[1L]]
  chunks <- trimws(chunks)
  chunks[nzchar(chunks)]
}

audit_extracted_rows <- function(rows) {
  prev_cum <- NULL
  audited <- vector("list", length(rows))

  for (i in seq_along(rows)) {
    row <- rows[[i]]
    species_sum <- as.integer(row$pf_cases) + as.integer(row$pv_cases)
    confirmed_n <- as.integer(row$confirmed_cases)
    tested_n <- as.integer(row$tested)
    cum_n <- as.integer(row$cumulative_cases)

    species_ok <- (species_sum == confirmed_n)
    if (is.null(prev_cum)) {
      expected_cum <- cum_n
      cum_ok <- TRUE
    } else {
      expected_cum <- prev_cum + confirmed_n
      cum_ok <- (cum_n == expected_cum)
    }
    bounds_ok <- (confirmed_n >= 0L && confirmed_n <= tested_n)

    flags <- character(0)
    if (!species_ok) {
      flags <- c(flags, sprintf("pf+pv=%d != confirmed=%d", species_sum, confirmed_n))
    }
    if (!cum_ok) {
      flags <- c(flags, sprintf("cum=%d != prev+new=%d", cum_n, expected_cum))
    }
    if (!bounds_ok) {
      flags <- c(flags, "confirmed outside [0, tested]")
    }

    audited[[i]] <- tibble::tibble(
      bulletin_id = as.integer(row$bulletin_id),
      epi_week = as.integer(row$epi_week),
      week_end_iso = as.character(row$week_end_iso),
      tested = tested_n,
      confirmed_cases = confirmed_n,
      pf_cases = as.integer(row$pf_cases),
      pv_cases = as.integer(row$pv_cases),
      cumulative_cases = cum_n,
      severe_admissions = as.integer(row$severe_admissions),
      deaths = as.integer(row$deaths),
      positivity_pct = round(100.0 * confirmed_n / max(1L, tested_n), 2),
      species_sum_ok = species_ok,
      cumulative_step_ok = cum_ok,
      audit_passed = species_ok && cum_ok && bounds_ok,
      audit_note = if (length(flags) > 0L) paste(flags, collapse = "; ") else "OK"
    )
    prev_cum <- cum_n
  }
  dplyr::bind_rows(audited)
}

raw_text <- readr::read_file(file.path(data_dir, "arba-minch-malaria-bulletins.txt"))
bulletins <- split_bulletins(raw_text)

extracted_rows <- vector("list", length(bulletins))
for (idx in seq_along(bulletins)) {
  b_text <- bulletins[idx]
  prompt <- paste0(
    "Extract the weekly epidemiological counts from the following Arba Minch ",
    "malaria situation report into JSON. Set epi_week to the week number ",
    "(an integer from 1 to 8, NOT the calendar year 2023), convert the week ",
    "ending date to ISO format YYYY-MM-DD and copy reported case integers ",
    "verbatim without altering facility tally numbers.\n\n",
    b_text
  )
  reply <- ollama_chat(
    model = "llama3.2:3b",
    user_prompt = prompt,
    system_prompt = "Extract surveillance integers verbatim into the requested JSON Schema.",
    temperature = 0.0,
    json_schema = BULLETIN_SCHEMA,
    num_predict = 180L,
    use_cache = TRUE,
    cache_namespace = sprintf("L03-bulletin-%02d", idx)
  )
  parsed <- jsonlite::fromJSON(reply$content, simplifyVector = FALSE)
  parsed$bulletin_id <- idx
  extracted_rows[[idx]] <- parsed
}

week_order <- order(vapply(extracted_rows, function(r) as.integer(r$epi_week), integer(1L)))
audited_df <- audit_extracted_rows(extracted_rows[week_order])

out_csv <- file.path(output_dir, "L03-extracted-bulletins.csv")
readr::write_csv(audited_df, out_csv)

n_flagged <- sum(!audited_df$audit_passed)
cat(sprintf(
  "Wrote %s: %d bulletins parsed, %d week(s) flagged by deterministic conservation checks.\n",
  out_csv, nrow(audited_df), n_flagged
))
for (k in which(!audited_df$audit_passed)) {
  cat(sprintf("  Flagged Week %d: %s\n", audited_df$epi_week[k], audited_df$audit_note[k]))
}
