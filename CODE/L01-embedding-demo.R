# Lecture 1 companion script in R: train a 2x6 token embedding matrix E on the
# synthetic SIS epidemic corpus DATA/L01-toy-sis-corpus.txt by full-batch
# gradient descent on next-token cross-entropy.
#
# Run from the repository root:
#   Rscript CODE/L01-embedding-demo.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

p <- get_base_p()
corpus_path <- file.path(repo_root, "DATA/L01-toy-sis-corpus.txt")
corpus_lines <- readLines(corpus_path, warn = FALSE, encoding = "UTF-8")

fit <- train_toy_embedding_gd(
  corpus_lines = corpus_lines,
  vocab = p$emb_vocab,
  E0 = p$emb_E0,
  W0 = p$emb_W0,
  step_size = p$emb_step_size,
  n_steps = p$emb_steps
)

trace_df <- tibble::tibble(
  iteration = 0:p$emb_steps,
  cross_entropy = round(fit$loss_history, 6)
)
readr::write_csv(trace_df, file.path(output_dir, "L01-toy-embedding-trace.csv"))

mat_df <- tibble::tibble(
  token_id = seq_along(p$emb_vocab),
  token = p$emb_vocab,
  e0_coord1 = round(p$emb_E0[1L, ], 4),
  e0_coord2 = round(p$emb_E0[2L, ], 4),
  e_coord1 = round(fit$E[1L, ], 4),
  e_coord2 = round(fit$E[2L, ], 4)
)
readr::write_csv(mat_df, file.path(output_dir, "L01-toy-embedding-matrix.csv"))

cat(sprintf(
  "Trained 2x6 embedding matrix E in R on %d pairs: loss %.4f -> %.4f\n",
  length(fit$pair_left), fit$loss_history[1L], fit$loss_history[length(fit$loss_history)]
))
print(mat_df)
