# Lecture 2 companion script in R: minimal local retrieval-augmented generation
# formulated as l2-normalised inner-product search on the unit sphere S^{d-1},
# sharing SHA-256 disk caching in OUTPUT/cache/ with Python and Julia.
#
# Run all four benchmark queries:
#   Rscript CODE/L02-minimal-local-rag.R
#
# Run a single interactive query locally via Ollama or via a remote free API:
#   Rscript CODE/L02-minimal-local-rag.R --provider ollama --query-id Q2
#   Rscript CODE/L02-minimal-local-rag.R --provider gemini --query-id Q3

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

args <- commandArgs(trailingOnly = TRUE)
provider <- "ollama"
cli_query_id <- NULL
cli_query_text <- NULL

idx_arg <- 1L
while (idx_arg <= length(args)) {
  flag <- args[idx_arg]
  if (flag == "--provider" && idx_arg < length(args)) {
    provider <- args[idx_arg + 1L]
    idx_arg <- idx_arg + 2L
  } else if (flag == "--query-id" && idx_arg < length(args)) {
    cli_query_id <- args[idx_arg + 1L]
    idx_arg <- idx_arg + 2L
  } else if (flag == "--query" && idx_arg < length(args)) {
    cli_query_text <- args[idx_arg + 1L]
    idx_arg <- idx_arg + 2L
  } else {
    stop("Unknown or incomplete argument: ", flag)
  }
}

if (!(provider %in% names(OPENAI_COMPAT_PROVIDERS))) {
  stop("Unknown provider '", provider, "'. Choose from: ", paste(names(OPENAI_COMPAT_PROVIDERS), collapse = ", "))
}

data_dir <- file.path(repo_root, "DATA")
output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

corpus_path <- file.path(data_dir, "ethiopia-literature-passages.json")
corpus <- jsonlite::fromJSON(corpus_path, simplifyVector = FALSE)

doc_ids <- vapply(corpus, function(item) item$doc_id, character(1L))
doc_texts <- vapply(corpus, function(item) paste0(item$topic, ": ", item$passage), character(1L))

U_corpus <- ollama_embed(
  doc_texts,
  model = "nomic-embed-text",
  use_cache = TRUE,
  cache_namespace = "L02-rag-corpus"
)
row_norms <- sqrt(rowSums(U_corpus^2))
stopifnot(all(abs(row_norms - 1.0) < 1e-6))

queries <- list(
  c("Q1-ArbaMinch-species", "What proportion of confirmed malaria cases in Arba Minch Town were Plasmodium falciparum versus Plasmodium vivax?"),
  c("Q2-Vector-mortality", "What is the dominant Anopheles mosquito vector near Arba Minch and its daily mortality and extrinsic incubation period?"),
  c("Q3-Cholera-decay", "What aquatic decay rate delta_W and human recovery rate gamma_C describe Vibrio cholerae in water-borne SIWR models for Ethiopia?"),
  c("Q4-ETH-birth-rate", "What is Ethiopia's 2024 crude birth rate and how do we convert per 1,000 per year into a daily per-capita ODE rate?")
)

query_labels <- vapply(queries, function(q) q[1L], character(1L))
query_strings <- vapply(queries, function(q) q[2L], character(1L))

rag_system_prompt <- paste(
  "You are a careful mathematical epidemiologist. Quote numbers and",
  "units strictly from the supplied passages; never invent values."
)

answer_rag_prompt_r <- function(prov, grounded_prompt) {
  if (prov == "ollama") {
    res <- ollama_chat(
      model = "llama3.2:3b",
      user_prompt = grounded_prompt,
      system_prompt = rag_system_prompt,
      temperature = 0.0,
      num_predict = 200L,
      use_cache = TRUE,
      cache_namespace = "L02-rag-answers"
    )
    return(list(model = "llama3.2:3b", content = res$content))
  }
  cfg <- OPENAI_COMPAT_PROVIDERS[[prov]]
  txt <- call_openai_compat_chat(prov, grounded_prompt, system = rag_system_prompt, temperature = 0.0)
  list(model = cfg$model, content = txt)
}

if (!is.null(cli_query_id) || !is.null(cli_query_text)) {
  preset_idx <- NA_integer_
  if (!is.null(cli_query_id)) {
    pfx <- tolower(trimws(cli_query_id))
    matches <- which(tolower(query_labels) == pfx | startsWith(tolower(query_labels), paste0(pfx, "-")))
    if (length(matches) == 0L) stop("Unknown --query-id '", cli_query_id, "'. Expected Q1, Q2, Q3 or Q4.")
    preset_idx <- matches[1L]
  } else if (!is.null(cli_query_text)) {
    norm_q <- tolower(trimws(cli_query_text))
    matches <- which(tolower(query_strings) == norm_q)
    if (length(matches) > 0L) {
      preset_idx <- matches[1L]
    } else if (!ollama_server_available()) {
      kw_list <- list(c("falciparum", "vivax"), c("anopheles", "mortality"), c("delta_w", "cholera"), c("birth", "365"))
      for (idx_k in seq_along(kw_list)) {
        if (any(vapply(kw_list[[idx_k]], function(k) grepl(k, norm_q, fixed = TRUE), logical(1L)))) {
          preset_idx <- idx_k
          break
        }
      }
    }
  }

  if (!is.na(preset_idx)) {
    Q_mat <- ollama_embed(query_strings, model = "nomic-embed-text", use_cache = TRUE, cache_namespace = "L02-rag-queries")
    q_label <- query_labels[preset_idx]
    q_text <- query_strings[preset_idx]
    q_vec <- Q_mat[preset_idx, ]
  } else {
    q_label <- "custom"
    q_text <- trimws(cli_query_text)
    q_vec <- ollama_embed(q_text, model = "nomic-embed-text", use_cache = TRUE, cache_namespace = "L02-rag-custom")[1L, ]
  }

  ranked <- unit_sphere_retrieve(U_corpus, q_vec, top_k = 2L)
  context_blocks <- character(nrow(ranked))
  for (k in seq_len(nrow(ranked))) {
    doc <- corpus[[ranked$index[k]]]
    context_blocks[k] <- sprintf("[%s] (%s)\n%s", doc$doc_id, doc$citation, doc$passage)
  }
  grounded_prompt <- paste0(
    "Answer the modelling question using ONLY the numbered source passages ",
    "below. Cite the bracketed source ID and state physical units explicitly.\n\n",
    paste(context_blocks, collapse = "\n\n"),
    sprintf("\n\nQuestion: %s", q_text)
  )
  ans <- answer_rag_prompt_r(provider, grounded_prompt)
  cat(sprintf("Query [%s]: %s\n", q_label, q_text))
  for (k in seq_len(nrow(ranked))) {
    doc <- corpus[[ranked$index[k]]]
    cat(sprintf("  Top-%d on S^%d: score = %.4f | %s\n", k, ncol(U_corpus) - 1L, ranked$score[k], doc$doc_id))
  }
  cat(sprintf("Answer (%s / %s):\n%s\n", provider, ans$model, ans$content))
} else {
  Q_mat <- ollama_embed(
    query_strings,
    model = "nomic-embed-text",
    use_cache = TRUE,
    cache_namespace = "L02-rag-queries"
  )

  sim_matrix <- U_corpus %*% t(Q_mat)
  sim_rows <- vector("list", length(doc_ids) * length(query_labels))
  idx_out <- 1L
  for (i in seq_along(doc_ids)) {
    for (j in seq_along(query_labels)) {
      sim_rows[[idx_out]] <- tibble::tibble(
        doc_id = doc_ids[i],
        query_id = query_labels[j],
        inner_product = round(as.numeric(sim_matrix[i, j]), 4)
      )
      idx_out <- idx_out + 1L
    }
  }
  sim_df <- dplyr::bind_rows(sim_rows)
  sim_csv_path <- file.path(output_dir, "L02-rag-similarity-matrix.csv")
  readr::write_csv(sim_df, sim_csv_path)
  cat(sprintf("Wrote %s (embedding dimension d = %d)\n", sim_csv_path, ncol(U_corpus)))

  grounded_records <- vector("list", length(queries))
  for (j in seq_along(queries)) {
    q_id <- queries[[j]][1L]
    q_text <- queries[[j]][2L]
    ranked <- unit_sphere_retrieve(U_corpus, Q_mat[j, ], top_k = 2L)

    context_blocks <- character(nrow(ranked))
    top_sources <- vector("list", nrow(ranked))
    for (k in seq_len(nrow(ranked))) {
      doc <- corpus[[ranked$index[k]]]
      top_sources[[k]] <- list(doc_id = doc$doc_id, score = round(ranked$score[k], 4))
      context_blocks[k] <- sprintf("[%s] (%s)\n%s", doc$doc_id, doc$citation, doc$passage)
    }

    grounded_prompt <- paste0(
      "Answer the modelling question using ONLY the numbered source passages ",
      "below. Cite the bracketed source ID and state physical units explicitly.\n\n",
      paste(context_blocks, collapse = "\n\n"),
      sprintf("\n\nQuestion: %s", q_text)
    )

    ans <- answer_rag_prompt_r(provider, grounded_prompt)
    grounded_records[[j]] <- list(
      query_id = q_id,
      question = q_text,
      retrieved_sources = top_sources,
      answer = ans$content
    )
  }

  ans_path <- file.path(output_dir, "L02-rag-grounded-answers.json")
  jsonlite::write_json(grounded_records, ans_path, auto_unbox = TRUE, pretty = TRUE)
  cat(sprintf("Wrote %s\n", ans_path))
}
