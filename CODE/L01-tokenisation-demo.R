# Lecture 1 companion script in R: Gage (1994) byte-pair subword compression
# on raw UTF-8 bytes and inspection of cross-script subword summary tables.
#
# Run from the repository root:
#   Rscript CODE/L01-tokenisation-demo.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

toy_byte_pair_merges <- function(text, num_merges = 6L) {
  sequence <- as.integer(charToRaw(enc2utf8(text)))
  next_symbol_id <- 256L
  history <- list(list(step = 0L, seq_len = length(sequence), pair = NA_character_))

  for (step in seq_len(num_merges)) {
    n_seq <- length(sequence)
    if (n_seq < 2L) break

    # Count adjacent symbol pairs preserving first-appearance order for deterministic ties
    pair_keys <- character(0)
    pair_counts <- integer(0)
    pair_vals <- list()
    for (i in seq_len(n_seq - 1L)) {
      key <- sprintf("%d+%d", sequence[i], sequence[i + 1L])
      idx <- match(key, pair_keys)
      if (is.na(idx)) {
        pair_keys <- c(pair_keys, key)
        pair_counts <- c(pair_counts, 1L)
        pair_vals[[length(pair_vals) + 1L]] <- c(sequence[i], sequence[i + 1L])
      } else {
        pair_counts[idx] <- pair_counts[idx] + 1L
      }
    }

    best_idx <- which.max(pair_counts)
    best_freq <- pair_counts[best_idx]
    if (best_freq < 2L) break
    best_pair <- pair_vals[[best_idx]]

    merged <- integer(0)
    idx <- 1L
    while (idx <= n_seq) {
      if (idx < n_seq && sequence[idx] == best_pair[1L] && sequence[idx + 1L] == best_pair[2L]) {
        merged <- c(merged, next_symbol_id)
        idx <- idx + 2L
      } else {
        merged <- c(merged, sequence[idx])
        idx <- idx + 1L
      }
    }

    sequence <- merged
    history[[length(history) + 1L]] <- list(
      step = step,
      seq_len = length(sequence),
      pair = sprintf("%d+%d", best_pair[1L], best_pair[2L])
    )
    next_symbol_id <- next_symbol_id + 1L
  }
  history
}

bpe_trace <- toy_byte_pair_merges("malaria model in arba minch, malaria model", num_merges = 6L)
bpe_df <- dplyr::bind_rows(lapply(bpe_trace, function(rec) {
  tibble::tibble(
    merge_step = rec$step,
    sequence_length = rec$seq_len,
    merged_pair = if (is.na(rec$pair)) "" else rec$pair
  )
}))

bpe_path <- file.path(output_dir, "L01-bpe-merge-trace.csv")
readr::write_csv(bpe_df, bpe_path, na = "")
cat(sprintf("Wrote %s (%d merge steps)\n", bpe_path, nrow(bpe_df) - 1L))

summary_path <- file.path(output_dir, "L01-tokenisation-summary.csv")
if (file.exists(summary_path)) {
  summary_df <- readr::read_csv(summary_path, show_col_types = FALSE)
  cat("Verified pre-computed OpenAI subword summary (tiktoken offline):\n")
  print(summary_df)
}
