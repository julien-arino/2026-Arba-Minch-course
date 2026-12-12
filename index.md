## 3MC-PIMS-SIMONS Summer School (Arba Minch, 2026)

This GitHub repository contains the slides, companion code and offline datasets for my four-lecture mini-course, *Mathematical modelling in days of LLMs and genAI*, taught at the [3MC-PIMS-SIMONS Summer School](https://natural-sciences.nwu.ac.za/paa/3MC-PIMS-SIMONS-Summer-School-2026/Mini-Courses) at Arba Minch University, Ethiopia in December 2026.

In January 2020, I published a paper titled [*Mathematical epidemiology in a data-rich world*](https://doi.org/10.1016/j.idm.2019.12.008) (*Infectious Disease Modelling* **5**:161-188, 2020). Looking back, that feels like a different era: since then, we lived through the COVID-19 pandemic and large language models (LLMs) became widely accessible tools. In this course, I examine how neural networks, LLMs and generative AI fit into the mathematical modelling process, using examples mostly from infectious disease epidemiology in Arba Minch and across Ethiopia. Throughout, I focus on free-tier resources and small open-weight models that do not require a paid subscription and can run on modest laptops.

### Slides and bibliography

<ul>
{% for slide in site.data.slides %}
  <li><a href="{{ '/SLIDES/' | append: slide.pdf_filename | relative_url }}"><strong>{{ slide.lecture_label }}</strong></a>: {{ slide.title }}</li>
{% endfor %}
</ul>

- [**All slides in a single PDF**]({{ '/SLIDES/all-slides.pdf' | relative_url }})
- [**Course bibliography**]({{ '/SLIDES/course-bibliography.pdf' | relative_url }}) (with clickable DOIs and open-access links; [BibTeX source]({{ '/SLIDES/course-bibliography.bib' | relative_url }}))

### Companion code and offline execution

Internet connectivity cannot be taken for granted during a workshop, and students should not need cloud subscriptions to reproduce results. Every dataset in `DATA/`, every simulation output in `OUTPUT/` and every SHA-256 cached local model response in `OUTPUT/cache/` is committed to the repository so all R, Julia and Python scripts in `CODE/` run offline on a standard laptop.

| Directory | Contents |
| :--- | :--- |
| `SLIDES/` | Knitr/Beamer sources (`.Rnw`), compiled lecture PDFs and bibliography |
| `CODE/` | Shared definitions (`functions-and-definitions.{R,jl,py}`) and scripts for Lectures 1 to 4 and L∞ |
| `DATA/` | Ethiopian malaria, cholera and demographic datasets (real sources cited, synthetic teaching files explicitly marked) |
| `OUTPUT/` | Pre-computed CSV/JSON tables and content-addressed disk cache for offline execution |
| `FIGS/` | Figures generated in R (`ggplot2`) in PDF and PNG formats |

To experiment interactively with live local open-weight models on an 8 GB RAM laptop when [Ollama](https://ollama.com/) is installed:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b
ollama pull qwen2.5-coder:3b
```

### This GitHub repo

On the [GitHub version](https://github.com/julien-arino/2026-Arba-Minch-course/) of this page, you have access to all source files, datasets and scripts. You can also download the entire repository using the buttons in the left column, or clone it directly from GitHub.

The material in this repository is made available under the GPL-3.0 licence. Feel free to use the slides or code in your own teaching and research; if you find them useful, I am always happy to hear about it.

### Additional slides and videos

On [my teaching page](https://julien-arino.github.io/teaching/), I maintain slides, lecture notes and videos from other courses on mathematical epidemiology, linear algebra and the mathematics of data science. If you want a refresher on R aimed at modellers, you may also find my [R for modellers vignettes](https://julien-arino.github.io/R-for-modellers/) useful.
