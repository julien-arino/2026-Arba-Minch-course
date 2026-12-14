# Lecture L-infinity in Julia: deterministic bibliography validator against LLM
# citation fabrication, hijacked DOIs and metadata scrambling.
#
# Run from the repository root:
#   julia CODE/Linf-validate-bibliography.jl
#   julia CODE/Linf-validate-bibliography.jl --offline
#   julia CODE/Linf-validate-bibliography.jl --bib path/to/manuscript.bib

using CSV
using DataFrames
using HTTP
using JSON3
using Printf

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

const REQUIRED_FIELDS_BY_TYPE = Dict{String, Vector{String}}(
    "article" => ["author", "title", "journal", "year"],
    "inproceedings" => ["author", "title", "booktitle", "year"],
    "book" => ["author", "title", "publisher", "year"],
    "techreport" => ["author", "title", "institution", "year"],
    "misc" => ["author", "title", "year"],
)

const TITLE_DICE_THRESHOLD = 0.60

function sorensen_dice_similarity(tokens_a::Set{String}, tokens_b::Set{String})
    (isempty(tokens_a) || isempty(tokens_b)) && return 0.0
    overlap = length(intersect(tokens_a, tokens_b))
    return (2.0 * overlap) / (length(tokens_a) + length(tokens_b))
end

function audit_single_entry(entry::Dict{String, Any}; use_cache::Bool = true, offline_only::Bool = false)
    etype = String(entry["entry_type"])
    cite_key = String(entry["cite_key"])
    fields = entry["fields"]::Dict{String, String}

    required = get(REQUIRED_FIELDS_BY_TYPE, etype, ["author", "title", "year"])
    missing_fields = String[]
    for req in required
        has_req = !isempty(get(fields, req, ""))
        has_editor = (req == "author" && !isempty(get(fields, "editor", "")))
        (!has_req && !has_editor) && push!(missing_fields, req)
    end

    raw_doi = get(fields, "doi", "")
    norm_doi = isempty(raw_doi) ? "" : clean_doi(raw_doi)
    eprint = strip(get(fields, "eprint", ""))
    url = strip(get(fields, "url", ""))
    bib_title = get(fields, "title", "")
    bib_author = !isempty(get(fields, "author", "")) ? fields["author"] : get(fields, "editor", "")
    bib_year_str = strip(get(fields, "year", ""))
    bib_volume = strip(get(fields, "volume", ""))
    bib_pages_raw = strip(get(fields, "pages", ""))
    bib_first_page = isempty(bib_pages_raw) ? "" : String(strip(split(bib_pages_raw, r"[-–,]")[1]))

    bib_first_surname = extract_first_author_surname(bib_author)
    bib_title_tokens = normalise_title_tokens(bib_title)

    yr_m = match(r"\d{4}", bib_year_str)
    bib_year = yr_m === nothing ? -1 : parse(Int, yr_m.match)

    if isempty(norm_doi) && isempty(eprint)
        status = isempty(url) ? "NO_DOI_MANUAL_CHECK" : "NO_DOI_WITH_URL"
        audit_ok = isempty(missing_fields)
        notes = String[]
        !isempty(missing_fields) && push!(notes, "missing_fields=$(join(missing_fields, ","))")
        push!(notes, isempty(url) ? "no_doi_or_url_check_primary_source" : "url_present_no_doi")
        return Dict{String, Any}(
            "cite_key" => cite_key, "entry_type" => etype, "doi" => "", "eprint" => "",
            "registry_source" => "none", "status" => audit_ok ? status : "MISSING_REQUIRED_FIELDS",
            "title_dice" => missing, "author_match" => missing, "year_match" => missing,
            "volume_match" => missing, "page_match" => missing,
            "audit_passed" => audit_ok, "audit_note" => join(notes, "; "),
        )
    end

    reg = lookup_registry_metadata(; doi = norm_doi, eprint = eprint, use_cache = use_cache, offline_only = offline_only)
    if !Bool(get(reg, "found", false))
        return Dict{String, Any}(
            "cite_key" => cite_key, "entry_type" => etype, "doi" => norm_doi, "eprint" => eprint,
            "registry_source" => String(get(reg, "source", "unknown")), "status" => "DOI_NOT_FOUND",
            "title_dice" => 0.0, "author_match" => false, "year_match" => false,
            "volume_match" => missing, "page_match" => missing,
            "audit_passed" => false,
            "audit_note" => "identifier_not_found ($(get(reg, "reason", "http_404")))",
        )
    end

    reg_title_tokens = normalise_title_tokens(String(get(reg, "title", "")))
    dice = round(sorensen_dice_similarity(bib_title_tokens, reg_title_tokens); digits = 3)
    bib_recall = isempty(bib_title_tokens) ? 0.0 : length(intersect(bib_title_tokens, reg_title_tokens)) / length(bib_title_tokens)
    title_ok = (dice >= TITLE_DICE_THRESHOLD) || (length(bib_title_tokens) >= 4 && bib_recall >= 0.80)

    reg_surnames = [lowercase(String(s)) for s in get(reg, "author_surnames", Any[])]
    author_ok = isempty(reg_surnames) || (bib_first_surname in reg_surnames)

    reg_years = Int[Int(y) for y in get(reg, "years", Any[])]
    is_arxiv_doi = startswith(lowercase(norm_doi), "10.48550/arxiv.") || (isempty(norm_doi) && !isempty(eprint))
    note_years = Set{Int}([parse(Int, m.match) for m in eachmatch(r"\b(19\d{2}|20\d{2})\b", get(fields, "note", ""))])

    year_note = ""
    if isempty(reg_years)
        year_ok = bib_year > 0
    elseif bib_year in reg_years
        year_ok = true
    elseif etype == "book" && !isempty(intersect(note_years, Set(reg_years)))
        year_ok = true
        matched_reissue = minimum(intersect(note_years, Set(reg_years)))
        year_note = "orig_year=$(bib_year)_digital_doi=$(matched_reissue)"
    elseif is_arxiv_doi && etype in ("inproceedings", "article") && any(ry -> 0 <= bib_year - ry <= 3, reg_years)
        year_ok = true
        year_note = "pub_year=$(bib_year)_after_arxiv=$(minimum(reg_years))"
    else
        year_ok = false
    end

    reg_vol = String(strip(string(get(reg, "volume", ""))))
    vol_ok = (!isempty(bib_volume) && !isempty(reg_vol)) ? (bib_volume == reg_vol) : missing

    reg_page = String(strip(string(get(reg, "first_page", ""))))
    page_ok = (!isempty(bib_first_page) && !isempty(reg_page)) ? (bib_first_page == reg_page) : missing

    flags = String[]
    !isempty(missing_fields) && push!(flags, "missing_fields=$(join(missing_fields, ","))")
    !title_ok && push!(flags, @sprintf("title_mismatch(dice=%.2f)", dice))
    if !author_ok
        preview = reg_surnames[1:min(2, length(reg_surnames))]
        push!(flags, "author_mismatch(bib=$(bib_first_surname), reg=$(preview))")
    end
    !year_ok && push!(flags, "year_mismatch(bib=$(bib_year), reg=$(reg_years))")
    vol_ok === false && push!(flags, "volume_mismatch(bib=$(bib_volume), reg=$(reg_vol))")
    page_ok === false && push!(flags, "page_mismatch(bib=$(bib_first_page), reg=$(reg_page))")
    !isempty(year_note) && push!(flags, year_note)

    passed = isempty(missing_fields) && title_ok && author_ok && year_ok && (vol_ok !== false) && (page_ok !== false)

    return Dict{String, Any}(
        "cite_key" => cite_key, "entry_type" => etype, "doi" => norm_doi, "eprint" => eprint,
        "registry_source" => String(get(reg, "source", "")),
        "status" => passed ? "VERIFIED" : "METADATA_MISMATCH",
        "title_dice" => dice, "author_match" => author_ok, "year_match" => year_ok,
        "volume_match" => vol_ok, "page_match" => page_ok,
        "audit_passed" => passed,
        "audit_note" => isempty(flags) ? "OK" : join(flags, "; "),
    )
end

function build_synthetic_adversarial_entries()
    synthetic_bibtex = """
    @article{SyntheticFakeDOI2024,
      author  = {Tadesse, Dawit and Bekele, Selam},
      title   = {Transformer-guided mosquito control in the Southern Rift Valley},
      journal = {Infectious Disease Modelling},
      year    = {2024},
      volume  = {9},
      pages   = {412--429},
      doi     = {10.1016/j.idm.2024.999999}
    }

    @article{SyntheticHijackedDOI2024,
      author  = {Kebede, Alemu},
      title   = {Deep reinforcement learning for Anopheles larval source management},
      journal = {Infectious Disease Modelling},
      year    = {2024},
      volume  = {9},
      pages   = {101--118},
      doi     = {10.1016/j.idm.2019.12.008}
    }

    @article{SyntheticScrambledMeta2014,
      author  = {Code{\\c{c}}o, Cl{\\'a}udia Torres},
      title   = {Endemic and epidemic dynamics of cholera: the role of the aquatic reservoir},
      journal = {BMC Infectious Diseases},
      year    = {2014},
      volume  = {19},
      pages   = {1},
      doi     = {10.1186/1471-2334-1-1}
    }
    """
    return parse_bibtex_text(synthetic_bibtex)
end

function tex_escape_plain(text::AbstractString)
    clean = strip_latex_markup(text)
    for (src, dst) in ("&" => "\\&", "%" => "\\%", "\$" => "\\\$", "#" => "\\#", "_" => "\\_")
        clean = replace(clean, src => dst)
    end
    return clean
end

function write_clickable_doi_latex(entries::Vector{Dict{String, Any}}, audit_rows::Vector{Dict{String, Any}}, tex_path::String, bib_label::String)
    lines = String[
        "\\documentclass[10pt,a4paper]{article}",
        "\\usepackage[utf8]{inputenc}",
        "\\usepackage[T1]{fontenc}",
        "\\usepackage{lmodern}",
        "\\usepackage[margin=2.0cm]{geometry}",
        "\\usepackage{xcolor}",
        "\\usepackage[colorlinks=true,linkcolor=blue!70!black,urlcolor=blue!70!black]{hyperref}",
        "\\definecolor{okgreen}{RGB}{0,115,75}",
        "\\definecolor{warnorange}{RGB}{213,94,0}",
        "\\definecolor{failred}{RGB}{190,25,25}",
        "\\begin{document}",
        "\\section*{Automated bibliography audit with clickable DOIs}",
        "\\noindent Source BibTeX file: \\texttt{$(tex_escape_plain(bib_label))}\\\\",
        "Total entries audited: \\textbf{$(length(audit_rows))}",
        "\\begin{enumerate}",
    ]

    for (entry, audit) in zip(entries, audit_rows)
        fields = entry["fields"]
        cite_key = tex_escape_plain(entry["cite_key"])
        authors = tex_escape_plain(!isempty(get(fields, "author", "")) ? fields["author"] : get(fields, "editor", ""))
        title = tex_escape_plain(get(fields, "title", ""))
        venue_raw = ""
        for k in ("journal", "booktitle", "publisher", "institution", "howpublished")
            if !isempty(get(fields, k, ""))
                venue_raw = fields[k]
                break
            end
        end
        venue = tex_escape_plain(venue_raw)
        year = tex_escape_plain(get(fields, "year", ""))

        status = String(audit["status"])
        badge = if status == "VERIFIED"
            "\\textcolor{okgreen}{\\textbf{[VERIFIED]}}"
        elseif startswith(status, "NO_DOI")
            "\\textcolor{warnorange}{\\textbf{[NO-DOI / CHECK URL]}}"
        else
            "\\textcolor{failred}{\\textbf{[$(tex_escape_plain(status))]}}"
        end

        doi = String(audit["doi"])
        url = strip(get(fields, "url", ""))
        link_str = if !isempty(doi)
            esc_doi = tex_escape_plain(doi)
            "\\href{https://doi.org/$(doi)}{\\texttt{doi:$(esc_doi)}}"
        elseif !isempty(url)
            "\\url{$(url)}"
        else
            "\\emph{No DOI or URL recorded}"
        end

        venue_part = isempty(venue) ? "" : " \\emph{$(venue)}."
        push!(lines, "  \\item $(badge) \\texttt{$(cite_key)}: $(authors) ($(year)). $(title).$(venue_part) \\\\ $(link_str)")
    end

    push!(lines, "\\end{enumerate}")
    push!(lines, "\\end{document}")
    push!(lines, "")
    write(tex_path, join(lines, "\n"))
end

function main()
    bib_path = joinpath(REPO_ROOT, "SLIDES", "course-bibliography.bib")
    offline = false
    emit_tex = joinpath(REPO_ROOT, "OUTPUT", "Linf-verified-bibliography.tex")

    i = 1
    while i <= length(ARGS)
        flag = ARGS[i]
        if flag == "--bib" && i < length(ARGS)
            bib_path = abspath(ARGS[i + 1])
            i += 2
        elseif flag == "--offline"
            offline = true
            i += 1
        elseif flag == "--emit-tex" && i < length(ARGS)
            emit_tex = abspath(ARGS[i + 1])
            i += 2
        else
            error("Unknown argument: $(flag)")
        end
    end

    out_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(out_dir)

    raw_bib = read(bib_path, String)
    entries = parse_bibtex_text(raw_bib)
    audit_rows = [audit_single_entry(e; use_cache = true, offline_only = offline) for e in entries]

    csv_df = DataFrame(
        cite_key = [r["cite_key"] for r in audit_rows],
        entry_type = [r["entry_type"] for r in audit_rows],
        doi = [r["doi"] for r in audit_rows],
        eprint = [r["eprint"] for r in audit_rows],
        registry_source = [r["registry_source"] for r in audit_rows],
        status = [r["status"] for r in audit_rows],
        title_dice = Any[r["title_dice"] for r in audit_rows],
        author_match = Any[r["author_match"] for r in audit_rows],
        year_match = Any[r["year_match"] for r in audit_rows],
        volume_match = Any[r["volume_match"] for r in audit_rows],
        page_match = Any[r["page_match"] for r in audit_rows],
        audit_passed = [r["audit_passed"] for r in audit_rows],
        audit_note = [r["audit_note"] for r in audit_rows],
    )
    csv_path = joinpath(out_dir, "Linf-bibliography-audit.csv")
    CSV.write(csv_path, csv_df; missingstring = "")

    bib_label = startswith(abspath(bib_path), abspath(REPO_ROOT)) ? relpath(bib_path, REPO_ROOT) : bib_path
    write_clickable_doi_latex(entries, audit_rows, emit_tex, bib_label)

    synthetic_entries = build_synthetic_adversarial_entries()
    synthetic_results = [audit_single_entry(e; use_cache = true, offline_only = offline) for e in synthetic_entries]

    n_verified = count(r -> r["status"] == "VERIFIED", audit_rows)
    n_no_doi_url = count(r -> r["status"] == "NO_DOI_WITH_URL", audit_rows)
    n_no_doi_manual = count(r -> r["status"] == "NO_DOI_MANUAL_CHECK", audit_rows)
    n_failed = count(r -> !r["audit_passed"], audit_rows)

    summary = Dict{String, Any}(
        "bib_file" => basename(bib_path),
        "total_entries" => length(audit_rows),
        "verified_via_registry" => n_verified,
        "no_doi_with_url" => n_no_doi_url,
        "no_doi_manual_check" => n_no_doi_manual,
        "failed_entries" => n_failed,
        "failed_keys" => [r["cite_key"] for r in audit_rows if !r["audit_passed"]],
        "synthetic_adversarial_tests_note" => (
            "Synthetic BibTeX entries constructed to test detection of " *
            "fabricated DOIs, hijacked DOIs and scrambled metadata"
        ),
        "synthetic_adversarial_results" => [
            Dict(
                "cite_key" => r["cite_key"],
                "status" => r["status"],
                "audit_passed" => r["audit_passed"],
                "audit_note" => r["audit_note"],
            ) for r in synthetic_results
        ],
    )
    json_path = joinpath(out_dir, "Linf-bibliography-audit.json")
    open(json_path, "w") do io
        JSON3.pretty(io, summary)
        write(io, "\n")
    end

    println("Audited $(length(audit_rows)) entries in $(basename(bib_path)):")
    println("  VERIFIED (Crossref / DataCite / arXiv): $(n_verified)")
    println("  NO_DOI_WITH_URL (grey literature / web): $(n_no_doi_url)")
    println("  NO_DOI_MANUAL_CHECK (historical report): $(n_no_doi_manual)")
    println("  FAILED:                                  $(n_failed)")
    for r in audit_rows
        if !r["audit_passed"]
            println("    [FAIL] $(r["cite_key"]): $(r["status"]) -> $(r["audit_note"])")
        end
    end

    println("\nSynthetic adversarial self-test (3 deliberate LLM failure traps):")
    for r in synthetic_results
        caught = !r["audit_passed"] ? "CAUGHT" : "MISSED"
        println("  [$(caught)] $(r["cite_key"]): $(r["status"]) ($(r["audit_note"]))")
    end
end

main()
