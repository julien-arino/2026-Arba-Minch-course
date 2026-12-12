# Mathematical modelling in days of LLMs and genAI

Course material, Beamer slides and offline companion scripts for the four-lecture mini-course taught by Julien Arino at the **3MC-PIMS-SIMONS Summer School on Mathematical Modelling and Emerging Tools** (Arba Minch University, Ethiopia, December 2026).

Course website: <https://julien-arino.github.io/2026-Arba-Minch-course/>

## Course overview

In January 2020, I published a paper titled *Mathematical epidemiology in a data-rich world* (*Infectious Disease Modelling* 5:161-188, 2020). Since then, we lived through the COVID-19 pandemic and large language models (LLMs) emerged as widely accessible tools. Across four 90-minute lectures, this mini-course examines how neural networks, LLMs and generative AI fit into the mathematical modelling cycle, using examples drawn primarily from infectious disease epidemiology in Arba Minch and across Ethiopia. All demonstrations rely on free-tier endpoints or small local open-weight models able to run on modest 8 GB RAM CPU laptops without a subscription.

## Lectures and compiled slides

- **Lecture 1 (`SLIDES/L01-NN-LLM-theory.Rnw` / `.pdf`)**: Neural networks, LLMs and genAI: a brief theoretical overview
- **Lecture 2 (`SLIDES/L02-NN-LLM-computation.Rnw` / `.pdf`)**: Neural networks, LLMs and genAI: computational aspects
- **Lecture 3 (`SLIDES/L03-case-studies-1.Rnw` / `.pdf`)**: Some case studies (part 1)
- **Lecture 4 (`SLIDES/L04-case-studies-2.Rnw` / `.pdf`)**: Some case studies (part 2)
- **Lecture L$\infty$ (`SLIDES/Linf-dos-and-donts.Rnw` / `.pdf`)**: Do's and don'ts of using genAI in research
- **Combined slide deck**: `SLIDES/all-slides.pdf`
- **Course bibliography**: [SLIDES/course-bibliography.pdf](SLIDES/course-bibliography.pdf) (source: [SLIDES/course-bibliography.tex](SLIDES/course-bibliography.tex), BibTeX: [SLIDES/course-bibliography.bib](SLIDES/course-bibliography.bib))

## Offline execution on small laptops

Every dataset in `DATA/`, every simulation table in `OUTPUT/` and every SHA-256 cached local model response in `OUTPUT/cache/` is committed to the repository. As a consequence, all scripts in `CODE/` and the full slide build (`./compile-slides` inside `SLIDES/`) execute 100% offline without internet access or a running language model server.

To experiment interactively with live local models on an 8 GB RAM laptop when `Ollama` is installed:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b
ollama pull qwen2.5-coder:3b
```

## Companion scripts in `CODE/`

- **Shared definitions**:
  - `CODE/functions-and-definitions.R`: centralised parameters, Okabe-Ito `ggplot2` theme, SIR integrator and explicit two-layer reverse-mode MLP trainer
  - `CODE/functions-and-definitions.jl`: conservative worker allocation (`setup_workers`), baseline parameters, RK4 integrator and exact Doob-Gillespie CTMC simulator
  - `CODE/functions-and-definitions.py`: centralised parameters (`get_base_p`), SHA-256 content-addressed disk cache, local `Ollama` client with JSON Schema masking, unit-sphere embeddings and cached Crossref/DataCite/arXiv BibTeX helpers
- **Lecture 1**:
  - `CODE/L01-mlp-piecewise-demo.R`: constructive piecewise-linear SIR spline and reverse-mode gradient verification
  - `CODE/L01-tokenisation-demo.py`: byte-pair subword comparison across English, French, Amharic Fidäl and ODE notation
  - `CODE/L01-attention-markov-demo.py`: pure `NumPy` causal row-stochastic attention and Boltzmann-Gibbs temperature asymptotics
  - `CODE/plot-L01-figures.R`: builds Lecture 1 figures
- **Lecture 2**:
  - `CODE/L02-local-model-benchmark.py`: blockwise scalar discretisation, 8 GB RAM memory budget, rank-$r$ perturbations and CPU throughput benchmarks
  - `CODE/L02-minimal-local-rag.py`: unit-sphere inner-product passage retrieval over Ethiopian malaria and cholera literature
  - `CODE/L02-ollama-client.R` and `CODE/L02-ollama-client.jl`: identical schema-constrained local HTTP clients in R and Julia
  - `CODE/plot-L02-benchmarks.R`: builds Lecture 2 figures
- **Lecture 3**:
  - `CODE/L03-bulletin-extraction.py`: Arba Minch weekly PHEM malaria bulletin extraction and conservation-law audit
  - `CODE/L03-local-rag-parameters.py`: zero-shot fabrication audit versus grounded parameter table with annual-to-daily unit conversion
  - `CODE/L03-promed-ethiopia-malaria.py`: ProMED-mail Ethiopia malaria post extraction and deduplication audit
  - `CODE/L03-symbolic-r0.py` and `CODE/L03-symbolic-r0.jl`: `SymPy` and Julia verification of `SVIWR` cholera with oral vaccination
  - `CODE/plot-L03-surveillance.R`: builds Lecture 3 figures
- **Lecture 4**:
  - `CODE/run-L04-ctmc-check.jl`: 250-realisation Gillespie CTMC verification against deterministic RK4 SIR
  - `CODE/L04-incidence-fitting-audit.R`: synthetic-data recovery audit exposing the prevalence-versus-incidence calibration trap
  - `CODE/run-L04-sirs-forcing-cpu.py`: CPU-fitted non-autonomous `SIRS` ODE identifying multivariate Gamo Zone transmission `beta(z(t))` via a 43-parameter two-layer ansatz
  - `CODE/run-L04-rift-valley-metapop.jl`: 5-patch Southern Rift Valley metapopulation simulation and column-conservation check
  - `CODE/plot-L04-forcing.R` and `CODE/plot-L04-metapop.R`: build Lecture 4 figures
- **Lecture L$\infty$**:
  - `CODE/Linf-validate-bibliography.py`: deterministic `.bib` auditor against Crossref, DataCite, arXiv and Semantic Scholar (with SHA-256 offline cache, synthetic hallucination trap tests and clickable-DOI LaTeX report emission)