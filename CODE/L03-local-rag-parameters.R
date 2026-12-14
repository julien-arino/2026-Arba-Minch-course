# Lecture 3 (Case Study 2) in R: contrasting ungrounded zero-shot parameter lookup
# against unit-sphere retrieval-grounded extraction with verbatim evidence and
# explicit dimensional normalisation to per-day ODE rates.
#
# Run from the repository root:
#   Rscript CODE/L03-local-rag-parameters.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

data_dir <- file.path(repo_root, "DATA")
output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

PARAM_SCHEMA <- list(
  type = "object",
  properties = list(
    parameter_name = list(type = "string"),
    reported_value = list(type = "number"),
    reported_units = list(type = "string"),
    source_doc_id = list(type = "string"),
    verbatim_quote = list(type = "string")
  ),
  required = list(
    "parameter_name", "reported_value", "reported_units", "source_doc_id", "verbatim_quote"
  )
)

normalise_to_daily_rate <- function(val, units, param_symbol) {
  u <- tolower(units)
  if (grepl("1,000", u, fixed = TRUE) || grepl("1000", u, fixed = TRUE)) {
    if (grepl("year", u, fixed = TRUE) || grepl("yr", u, fixed = TRUE)) {
      return(val / (1000.0 * 365.0))
    }
    return(val / 1000.0)
  }
  if ((param_symbol %in% c("sigma_M", "sigma_H", "gamma_H")) &&
      grepl("day", u, fixed = TRUE) &&
      !grepl("per", u, fixed = TRUE) &&
      !grepl("/day", u, fixed = TRUE) &&
      !grepl("day^-1", u, fixed = TRUE)) {
    return(if (val > 0) 1.0 / val else 0.0)
  }
  val
}

corpus <- jsonlite::fromJSON(file.path(data_dir, "ethiopia-literature-passages.json"), simplifyVector = FALSE)
corpus_by_id <- setNames(corpus, vapply(corpus, function(d) d$doc_id, character(1L)))

zeroshot_prompt <- paste0(
  "Give the exact number of confirmed malaria cases, P. falciparum percentage ",
  "and DOI for the 2022-2023 Arba Minch Town malaria outbreak investigation, ",
  "plus Arba Minch Town's catchment population."
)
zeroshot_reply <- ollama_chat(
  model = "llama3.2:3b",
  user_prompt = zeroshot_prompt,
  system_prompt = "Answer concisely with numbers and DOI.",
  temperature = 0.0,
  num_predict = 180L,
  use_cache = TRUE,
  cache_namespace = "L03-zeroshot-audit"
)

doc_texts <- vapply(corpus, function(d) paste0(d$topic, ": ", d$passage), character(1L))
U_corpus <- ollama_embed(
  doc_texts,
  model = "nomic-embed-text",
  use_cache = TRUE,
  cache_namespace = "L03-param-corpus"
)

parameter_specs <- list(
  c("N_H", "Estimated human catchment population of Arba Minch Town at Secha Health Centre", "persons"),
  c("pf_share", "Percentage of confirmed malaria cases in Arba Minch Town caused by Plasmodium falciparum", "percent"),
  c("mu_M", "Daily adult female mortality rate mu_M of Anopheles arabiensis near Arba Minch (midpoint of 0.09 to 0.13 per day)", "per day"),
  c("sigma_M", "Extrinsic sporogonic incubation period in days of Plasmodium falciparum in Anopheles arabiensis (midpoint 11 days)", "days"),
  c("gamma_C", "Symptomatic cholera recovery rate gamma_C per day in water-borne SIWR models (midpoint of 0.14 to 0.25 per day)", "per day"),
  c("b_ETH", "Ethiopia 2024 crude birth rate per 1,000 population per year from World Bank", "per 1,000 per year")
)

q_vecs <- ollama_embed(
  vapply(parameter_specs, function(s) s[2L], character(1L)),
  model = "nomic-embed-text",
  use_cache = TRUE,
  cache_namespace = "L03-param-queries"
)

table_rows <- vector("list", length(parameter_specs))
for (idx in seq_along(parameter_specs)) {
  symbol <- parameter_specs[[idx]][1L]
  query_desc <- parameter_specs[[idx]][2L]
  canonical_units <- parameter_specs[[idx]][3L]

  top_hits <- unit_sphere_retrieve(U_corpus, q_vecs[idx, ], top_k = 1L)
  best_idx <- top_hits$index[1L]
  sim_score <- top_hits$score[1L]
  doc <- corpus[[best_idx]]

  extract_prompt <- paste0(
    sprintf("Source ID: %s\n", doc$doc_id),
    sprintf("Passage: %s\n\n", doc$passage),
    sprintf("Target parameter (%s): %s.\n", symbol, query_desc),
    "Extract the numerical value (use the midpoint if a range is stated), ",
    "its units, the exact Source ID and a short verbatim phrase copied ",
    "directly from the passage."
  )
  res <- ollama_chat(
    model = "qwen2.5:1.5b",
    user_prompt = extract_prompt,
    system_prompt = "Extract strictly from the supplied passage into JSON.",
    temperature = 0.0,
    json_schema = PARAM_SCHEMA,
    num_predict = 180L,
    use_cache = TRUE,
    cache_namespace = sprintf("L03-param-%s", symbol)
  )
  parsed <- jsonlite::fromJSON(res$content, simplifyVector = FALSE)
  val <- as.numeric(parsed$reported_value)
  ode_val <- normalise_to_daily_rate(val, canonical_units, symbol)

  quote_clean <- trimws(parsed$verbatim_quote)
  src_id <- parsed$source_doc_id
  src_doc <- if (src_id %in% names(corpus_by_id)) corpus_by_id[[src_id]] else doc
  quote_in_passage <- grepl(tolower(substr(quote_clean, 1L, 24L)), tolower(src_doc$passage), fixed = TRUE)

  table_rows[[idx]] <- tibble::tibble(
    symbol = symbol,
    reported_value = round(val, 4),
    reported_units = canonical_units,
    daily_ode_value = sprintf("%.6g", ode_val),
    source_doc_id = src_doc$doc_id,
    inner_product = round(sim_score, 3),
    quote_verified = quote_in_passage,
    verbatim_quote = substr(quote_clean, 1L, 85L)
  )
}

out_df <- dplyr::bind_rows(table_rows)
csv_path <- file.path(output_dir, "L03-grounded-parameter-table.csv")
readr::write_csv(out_df, csv_path)

audit_json <- file.path(output_dir, "L03-zeroshot-vs-rag-audit.json")
jsonlite::write_json(
  list(
    zeroshot_prompt = zeroshot_prompt,
    zeroshot_ungrounded_response = zeroshot_reply$content,
    ground_truth_pmc12797795 = list(
      confirmed_cases = 5181L,
      pf_pct = 71.0,
      doi = "10.1186/s12936-025-05714-x",
      arba_minch_population = 192043L
    )
  ),
  audit_json,
  auto_unbox = TRUE,
  pretty = TRUE
)
cat(sprintf("Wrote %s and %s\n", csv_path, audit_json))
