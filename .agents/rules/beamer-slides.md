---
trigger: glob
description: "Rules for writing, structuring, styling and compiling Beamer slides"
globs: "*.Rnw, *.tex"
---

# Beamer slides rules

Apply these rules when creating or editing Beamer slide decks (`.Rnw` or `.tex`).

- **Slide density and no overfill**: Prefer more, less-crowded slides over fewer, more-crowded slides. Split distinct definitions, theorems, derivations or examples across separate frames rather than packing multiple blocks onto a single slide. Always inspect compiled `.log` files and rendered slides to ensure there is no vertical (`Overfull \vbox`) or horizontal (`Overfull \hbox`) text overfill.
- **Single-line frame titles**: Keep frame and section titles concise so they fit on a single line whenever possible; avoid long titles that wrap across two lines in the rendered PDF (move parenthetical citations, dates or secondary qualifiers into the slide body or theorem header instead).
- **Minimal punctuation**: Contrary to regular text, slides should use minimal punctuation. Use full stops only if there is another sentence on the same line (omit trailing full stops at the end of lines and bullet items), place no commas (or colons) before a displayed equation and do not punctuate displayed equations (no commas, semicolons or full stops inside or at the end of displayed math environments).
- **Custom sectioning and structural macros**: Use the custom slide macros defined in `SLIDES/slides-setup-colour-independent.tex` rather than bare Beamer sectioning or title commands:
  - Use `\SStitlepage` and `\SSoutlinepage` for the title and outline frames with auto-generated backgrounds (via `common-code.R`), or `\titlepagewithfigure{<bg>}` and `\outlinepage{<bg>}` when supplying an explicit background image.
  - Use `\SSsection{<title>}`, `\SSsubsection{<title>}` and `\SSsubsubsection{<title>}` for sections with auto-generated transition backgrounds, or `\Ssection{<title>}{<bg>}`, `\SsectionWithSubs{<title>}{<bg>}`, `\Ssubsection{<title>}{<bg>}` and `\Ssubsubsection{<title>}{<bg>}` when supplying an explicit background image.
- **Custom environments, emphasis and math macros**:
  - Use the styled environments (`definition`, `theorem`, `proposition`, `property`, `corollary`, `lemma`, `remark`, `example`) and their highlighted counterparts (`importantdefinition`, `importanttheorem`, `importantproperty`, `importantproposition`, `importantcorollary`, `importantlemma`, `importantremark`) for key results.
  - Use the colourblind-safe Okabe-Ito emphasis macros (`\important`, `\boldimportant{...}`, `\defword{...}`), inline code macro (`\code{...}`), `\bbullet` and frame background keys (e.g., `\begin{frame}[importantcolour]`, `[blue]`, `[green]`, `[yellow]`, `[purple]`, `[orange]`) rather than ad hoc colour overrides.
  - Use the local math macros defined in `SLIDES/slides-setup-colour-independent.tex` (`\IR`, `\IC`, `\IN`, `\IZ`, `\ba`–`\bz` excluding `\bm` which is reserved for the `bm` package, `\bA`–`\bZ`, `\bzero`, `\bone`, `\A`–`\V`, `\diag`, `\rank`, `\tr`, `\Span`, etc.).
- **Full-frame figures (`\maxFrameImage`)**: Whenever a figure occupies a slide on its own with no other text or content on the page, include it using `\maxFrameImage{<path>}` (or `\maxFrameImageColor{<path>}{<colour>}`) and generate the figure **with a plot title** (in sentence case), since `\maxFrameImage` creates a plain frame with no `\frametitle`. When a figure requires a Beamer frame title or shares a slide with text or equations, use `\titledFrameImage{<title>}{<path>}` or standard `\includegraphics` inside a `frame` and omit the plot title to avoid duplication.
- **Introduce every figure beforehand**: Never drop a `\maxFrameImage` frame cold or place two `\maxFrameImage` frames back to back. Always precede each standalone figure with an explanation slide opening with "In the next figure, we plot ..." that identifies the plotted quantities, visual encodings, data provenance (real vs synthetic or illustrative) and key mathematical takeaway.
- **Compiling slides before pushing**: When modifying Beamer slides (`SLIDES/L*.Rnw` or `.tex`), always run the `SLIDES/compile-slides` workflow (knitting and running three `pdflatex` passes across all lecture slides in order so cross-references and theorem counters are updated) before committing and pushing.
