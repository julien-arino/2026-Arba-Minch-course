# Mathematical modelling in days of LLMs and genAI

Course material, Beamer slides and offline companion scripts for the four-lecture mini-course taught by Julien Arino at the **3MC-PIMS-SIMONS Summer School on Mathematical Modelling and Emerging Tools** (Arba Minch University, Ethiopia, December 2026).

## Course overview

In January 2020, I published a paper titled *Mathematical epidemiology in a data-rich world* (*Infectious Disease Modelling* 5:161-188, 2020). Since then, we lived through the COVID-19 pandemic and large language models (LLMs) emerged as widely accessible tools. Across four 90-minute lectures, this mini-course examines how neural networks, LLMs and generative AI fit into the mathematical modelling cycle, using examples drawn primarily from infectious disease epidemiology in Ethiopian and East African contexts. All demonstrations rely on free-tier or fully local open-weight models able to run on modest CPU laptops without a subscription.

## Lectures

- **Lecture 1 (`SLIDES/L01-NN-LLM-theory.Rnw`)**: Neural networks, LLMs and genAI: a brief theoretical overview
- **Lecture 2 (`SLIDES/L02-NN-LLM-computation.Rnw`)**: Neural networks, LLMs and genAI: computational aspects
- **Lecture 3 (`SLIDES/L03-case-studies-1.Rnw`)**: Some case studies (part 1)
- **Lecture 4 (`SLIDES/L04-case-studies-2.Rnw`)**: Some case studies (part 2)

## Repository layout

- `SLIDES/`: Knitr/Beamer source files (`L01-*.Rnw` to `L04-*.Rnw`), shared LaTeX style definitions and the compilation script `SLIDES/compile-slides`.
- `CODE/`: Thoroughly commented R, Python and Julia scripts (`functions-and-definitions.R`, `functions-and-definitions.jl` and lecture companion scripts).
- `DATA/`: Self-contained datasets and open-access text excerpts stored locally so all scripts run without internet access.
- `OUTPUT/`: Pre-computed simulation tables and cached local/cloud LLM outputs.
- `FIGS/`: Standalone figures in `.pdf` and `.png` formats.