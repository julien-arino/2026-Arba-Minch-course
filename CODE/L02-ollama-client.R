# Lecture 2 companion script: calling a local Ollama HTTP server directly from R
# using httr2 and jsonlite, with grammar-constrained JSON output and automatic
# disk caching in OUTPUT/cache/ so the script executes offline in Arba Minch.
#
# Run from the repository root:
#   Rscript CODE/L02-ollama-client.R

suppressPackageStartupMessages({
  library(httr2)
  library(jsonlite)
})

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

# Query a local Ollama endpoint (http://127.0.0.1:11434/api/chat) or load a
# cached JSON file when running without a live local server.
ollama_chat_r <- function(
  model = "qwen2.5:1.5b",
  prompt,
  system_prompt = "You are a precise mathematical epidemiology assistant.",
  json_schema = NULL,
  cache_file = file.path(repo_root, "OUTPUT/cache/L02-r-client-demo.json")
) {
  dir.create(dirname(cache_file), recursive = TRUE, showWarnings = FALSE)
  base_url <- Sys.getenv("OLLAMA_HOST", unset = "http://127.0.0.1:11434")

  # Attempt live local HTTP POST first; fall back to cached disk record if offline
  body_list <- list(
    model = model,
    messages = list(
      list(role = "system", content = system_prompt),
      list(role = "user", content = prompt)
    ),
    stream = FALSE,
    options = list(temperature = 0, seed = 2026L, num_ctx = 2048L)
  )
  if (!is.null(json_schema)) {
    body_list$format <- json_schema
  }

  live_result <- tryCatch({
    req <- request(paste0(base_url, "/api/chat")) %>%
      req_body_json(body_list, auto_unbox = TRUE) %>%
      req_timeout(120)
    resp <- req_perform(req)
    parsed <- resp_body_json(resp, simplifyVector = FALSE)
    out <- list(
      model = model,
      content = parsed$message$content,
      eval_count = parsed$eval_count
    )
    write_json(out, cache_file, pretty = TRUE, auto_unbox = TRUE)
    out
  }, error = function(e) {
    if (file.exists(cache_file)) {
      read_json(cache_file, simplifyVector = TRUE)
    } else {
      stop("Ollama server unavailable and no cached file found at ", cache_file)
    }
  })

  live_result
}

# Formal JSON Schema enforcing integer counts and numeric positivity rate
kebele_schema <- list(
  type = "object",
  properties = list(
    kebele = list(type = "string"),
    tested = list(type = "integer"),
    confirmed = list(type = "integer"),
    positivity_pct = list(type = "number")
  ),
  required = list("kebele", "tested", "confirmed", "positivity_pct")
)

parms <- get_base_p()
demo_prompt <- paste(
  "Extract the Sikela kebele surveillance record as JSON:",
  "'In Sikela kebele of Arba Minch Town, 6,120 febrile slides were tested",
  "and 1,530 malaria cases were confirmed (positivity rate 25.0%).'"
)

reply <- ollama_chat_r(
  model = "qwen2.5:1.5b",
  prompt = demo_prompt,
  json_schema = kebele_schema
)

extracted <- fromJSON(reply$content)
# Deterministic mathematical verification of the extracted ratio
computed_pct <- round(100 * extracted$confirmed / extracted$tested, 1)
stopifnot(abs(computed_pct - extracted$positivity_pct) < 0.2)

cat(sprintf(
  "Verified R client extraction for %s: %d / %d positive (%.1f%%); reference R0 = %.2f\n",
  extracted$kebele, extracted$confirmed, extracted$tested,
  computed_pct, parms$beta / parms$gamma
))
