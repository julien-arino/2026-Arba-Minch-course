# Minimal zero-SDK HTTP clients in R for GroqCloud, Google AI Studio (Gemini),
# OpenRouter and local Ollama using the shared OpenAI-compatible JSON endpoint.
#
# Run from the repository root:
#   Rscript CODE/L02-free-api-clients.R --provider groq --dry-run
#   Rscript CODE/L02-free-api-clients.R --provider gemini

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

args <- commandArgs(trailingOnly = TRUE)
provider <- "groq"
prompt <- paste(
  "Write the basic reproduction number R0 for an SIR model with",
  "mass-action incidence beta*S*I/N and recovery rate gamma."
)
dry_run <- FALSE

i <- 1L
while (i <= length(args)) {
  flag <- args[i]
  if (flag == "--provider" && i < length(args)) {
    provider <- args[i + 1L]
    i <- i + 2L
  } else if (flag == "--prompt" && i < length(args)) {
    prompt <- args[i + 1L]
    i <- i + 2L
  } else if (flag == "--dry-run") {
    dry_run <- TRUE
    i <- i + 1L
  } else {
    stop("Unknown or incomplete argument: ", flag)
  }
}

if (!(provider %in% names(OPENAI_COMPAT_PROVIDERS))) {
  stop("Unknown provider '", provider, "'. Choose from: ", paste(names(OPENAI_COMPAT_PROVIDERS), collapse = ", "))
}

cfg <- OPENAI_COMPAT_PROVIDERS[[provider]]
if (dry_run) {
  cat(sprintf(
    "[dry-run] provider=%s url=%s model=%s env_key=%s\n",
    provider, cfg$url, cfg$model, if (is.null(cfg$env_key)) "None" else cfg$env_key
  ))
} else {
  reply <- call_openai_compat_chat(provider, prompt)
  cat(reply, "\n")
}
