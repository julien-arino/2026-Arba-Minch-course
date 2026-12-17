# Lecture 2 companion script in R: delegated deterministic evaluation ("tool calling").
# A local Ollama model (with JSON Schema masking) or remote OpenAI-compatible API
# translates a prose epidemiology prompt into typed JSON arguments, while R
# evaluates R0 = beta / gamma deterministically.
#
# Run from the repository root:
#   Rscript CODE/L02-delegated-r0-demo.R --provider ollama
#   Rscript CODE/L02-delegated-r0-demo.R --provider gemini \
#     --prompt "Compute R0 for an SIR model with beta = 0.4 per day and gamma = 0.1 per day."

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

default_prompt <- "Compute R0 for an SIR model with beta = 0.4 per day and gamma = 0.1 per day."
cache_file <- file.path(repo_root, "OUTPUT/cache/L02-delegated-r0-demo.json")

args <- commandArgs(trailingOnly = TRUE)
provider <- "ollama"
prompt <- default_prompt

i <- 1L
while (i <= length(args)) {
  flag <- args[i]
  if (flag == "--provider" && i < length(args)) {
    provider <- args[i + 1L]
    i <- i + 2L
  } else if (flag == "--prompt" && i < length(args)) {
    prompt <- args[i + 1L]
    i <- i + 2L
  } else {
    stop("Unknown or incomplete argument: ", flag)
  }
}

if (!(provider %in% names(OPENAI_COMPAT_PROVIDERS))) {
  stop("Unknown provider '", provider, "'. Choose from: ", paste(names(OPENAI_COMPAT_PROVIDERS), collapse = ", "))
}

tool_schema <- list(
  type = "object",
  properties = list(
    fn = list(type = "string", enum = list("compute_sir_r0")),
    beta = list(type = "number"),
    gamma = list(type = "number")
  ),
  required = list("fn", "beta", "gamma")
)

sys_prompt <- paste0(
  'Return ONLY a JSON object {"fn":"compute_sir_r0","beta":<number>,"gamma":<number>} ',
  "extracting daily transmission rate beta and recovery rate gamma. Do not compute R0 yourself."
)

compute_sir_r0 <- function(beta, gamma) {
  stopifnot(is.numeric(beta), is.numeric(gamma), beta > 0, gamma > 0)
  beta / gamma
}

if (provider == "ollama") {
  if (ollama_server_available()) {
    res <- ollama_chat(
      model = "qwen2.5:1.5b",
      user_prompt = prompt,
      system_prompt = sys_prompt,
      temperature = 0.0,
      json_schema = tool_schema,
      use_cache = FALSE
    )
    model_used <- "qwen2.5:1.5b"
    raw_json <- res$content
    if (identical(prompt, default_prompt)) {
      dir.create(dirname(cache_file), recursive = TRUE, showWarnings = FALSE)
      jsonlite::write_json(list(model = model_used, content = raw_json), cache_file, pretty = TRUE, auto_unbox = TRUE)
    }
  } else if (identical(prompt, default_prompt) && file.exists(cache_file)) {
    cached <- jsonlite::read_json(cache_file, simplifyVector = TRUE)
    model_used <- cached$model
    raw_json <- cached$content
  } else {
    stop("Local Ollama server unavailable on 127.0.0.1:11434.")
  }
} else {
  cfg <- OPENAI_COMPAT_PROVIDERS[[provider]]
  model_used <- cfg$model
  raw_json <- call_openai_compat_chat(provider, prompt, system = sys_prompt, temperature = 0.0, json_mode = TRUE)
}

call_obj <- jsonlite::fromJSON(raw_json)
beta_val <- as.numeric(call_obj$beta)
gamma_val <- as.numeric(call_obj$gamma)
r0_val <- compute_sir_r0(beta_val, gamma_val)

compact_json <- jsonlite::toJSON(list(fn = call_obj$fn, beta = beta_val, gamma = gamma_val), auto_unbox = TRUE)
cat(sprintf("Structured call (%s / %s): %s\n", provider, model_used, compact_json))
cat(sprintf("Deterministic R evaluation: compute_sir_r0(beta=%.2f, gamma=%.2f) = %.4f\n", beta_val, gamma_val, r0_val))
