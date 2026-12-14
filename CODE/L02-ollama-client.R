# Lecture 2 companion script: calling a local Ollama HTTP server directly from R
# using httr2 and jsonlite, with grammar-constrained JSON output and automatic
# disk caching in OUTPUT/cache/ so the script executes offline in Arba Minch.
#
# Run from the repository root:
#   Rscript CODE/L02-ollama-client.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

# Query local Ollama via shared helpers or fall back to L02-r-client-demo.json offline
ollama_chat_r <- function(
  model = "qwen2.5:1.5b",
  prompt,
  system_prompt = "You are a precise mathematical epidemiology assistant.",
  json_schema = NULL,
  cache_file = file.path(repo_root, "OUTPUT/cache/L02-r-client-demo.json")
) {
  dir.create(dirname(cache_file), recursive = TRUE, showWarnings = FALSE)
  if (ollama_server_available()) {
    live_res <- tryCatch({
      res <- ollama_chat(
        model = model,
        user_prompt = prompt,
        system_prompt = system_prompt,
        temperature = 0.0,
        json_schema = json_schema,
        num_ctx = 2048L,
        use_cache = FALSE
      )
      out <- list(
        model = model,
        content = res$content,
        eval_count = res$output_tokens
      )
      jsonlite::write_json(out, cache_file, pretty = TRUE, auto_unbox = TRUE)
      out
    }, error = function(e) NULL)
    if (!is.null(live_res)) {
      return(live_res)
    }
  }
  if (file.exists(cache_file)) {
    return(jsonlite::read_json(cache_file, simplifyVector = TRUE))
  }
  stop("Ollama server unavailable and no cached file found at ", cache_file)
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

extracted <- jsonlite::fromJSON(reply$content)
# Deterministic mathematical verification of the extracted ratio
computed_pct <- round(100 * extracted$confirmed / extracted$tested, 1)
stopifnot(abs(computed_pct - extracted$positivity_pct) < 0.2)

cat(sprintf(
  "Verified R client extraction for %s: %d / %d positive (%.1f%%); reference R0 = %.2f\n",
  extracted$kebele, extracted$confirmed, extracted$tested,
  computed_pct, parms$beta / parms$gamma
))
