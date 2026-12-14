# Lecture 1 companion script in R: explicit matrix-algebra construction of a
# causal row-stochastic self-attention operator P(X) with block-diagonal SO(2)
# relative positional rotations.
#
# Run from the repository root:
#   Rscript CODE/L01-attention-markov-demo.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

symbols <- c("If", "R_0", ">", "1", "then", "I(t)", "grows")
n_seq <- length(symbols)
d_model <- 8L
d_k <- 6L

set.seed(2026L)
X <- matrix(rnorm(n_seq * d_model, mean = 0.0, sd = 0.35), nrow = n_seq, ncol = d_model)
X[2L, 1L:2L] <- X[2L, 1L:2L] + c(1.6, 1.1)
X[3L, 1L:2L] <- X[3L, 1L:2L] + c(1.1, 0.9)
X[4L, 1L:2L] <- X[4L, 1L:2L] + c(1.4, 1.0)
X[6L, 1L:2L] <- X[6L, 1L:2L] + c(1.5, 0.8)
X[7L, 1L:2L] <- X[7L, 1L:2L] + c(1.2, 1.2)
X[1L, 3L:4L] <- X[1L, 3L:4L] + c(1.5, -1.0)
X[5L, 3L:4L] <- X[5L, 3L:4L] + c(1.6, -1.1)
X[7L, 3L:4L] <- X[7L, 3L:4L] + c(1.0, -0.8)

W_Q <- diag(1.0, nrow = d_model, ncol = d_k) + matrix(rnorm(d_model * d_k, 0.0, 0.12), nrow = d_model, ncol = d_k)
W_K <- diag(1.0, nrow = d_model, ncol = d_k) + matrix(rnorm(d_model * d_k, 0.0, 0.12), nrow = d_model, ncol = d_k)
W_V <- matrix(rnorm(d_model * d_k, 0.0, 0.50), nrow = d_model, ncol = d_k)

Q_raw <- X %*% W_Q
K_raw <- X %*% W_K
V <- X %*% W_V

Q <- matrix(0.0, nrow = n_seq, ncol = d_k)
K <- matrix(0.0, nrow = n_seq, ncol = d_k)
for (pos in seq_len(n_seq)) {
  R_pos <- so2_block_rotation(pos - 1L, d_k)
  Q[pos, ] <- as.numeric(R_pos %*% Q_raw[pos, ])
  K[pos, ] <- as.numeric(R_pos %*% K_raw[pos, ])
}

scores <- (Q %*% t(K)) / sqrt(d_k)
causal_mask <- matrix(0.0, nrow = n_seq, ncol = n_seq)
causal_mask[upper.tri(causal_mask, diag = FALSE)] <- -Inf

P <- row_boltzmann_gibbs(scores + causal_mask)

stopifnot(all(P >= -1e-15))
stopifnot(max(abs(P[upper.tri(P, diag = FALSE)])) < 1e-12)
stopifnot(max(abs(rowSums(P) - 1.0)) < 1e-12)

out_rows <- vector("list", n_seq * n_seq)
idx_out <- 1L
for (i in seq_len(n_seq)) {
  for (j in seq_len(n_seq)) {
    out_rows[[idx_out]] <- tibble::tibble(
      row_idx = i,
      col_idx = j,
      query_symbol = symbols[i],
      key_symbol = symbols[j],
      weight = round(P[i, j], 5)
    )
    idx_out <- idx_out + 1L
  }
}
out_df <- dplyr::bind_rows(out_rows)
readr::write_csv(out_df, file.path(output_dir, "L01-attention-matrix.csv"))
cat("Verified causal row-stochastic operator P(X) in R and saved OUTPUT/L01-attention-matrix.csv.\n")
