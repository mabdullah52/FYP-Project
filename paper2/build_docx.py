"""Build an editable Word copy of main.tex (numbered headings, native Word equations, numbered references).

    cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main   # makes main.aux / main.bbl
    python build_docx.py                                                         # -> MSGF-Net_paper.docx

Needs pandoc (and pdflatex + pdftoppm for the architecture figure).
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Growth-Aware_Malignancy_LUNA25.docx")
BUILD = os.path.join(HERE, "_docx_build")


def balanced(s, i):
    """Index just after the {...} group starting at s[i] == '{'."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced braces")


def unwrap(s, macro, keep_arg):
    """Remove \\macro{a}{b}...{content} keeping only argument number keep_arg (0-based)."""
    while True:
        i = s.find(macro + "{")
        if i < 0:
            return s
        j, args = i + len(macro), []
        while j < len(s) and s[j] == "{":
            k = balanced(s, j)
            args.append(s[j + 1:k - 1])
            j = k
            if len(args) == keep_arg + 1:
                break
        s = s[:i] + args[keep_arg].lstrip("%\n") + s[j:]


SUP = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
SYM = [("\\pm", "±"), ("\\times", "×"), ("\\le", "≤"), ("\\ge", "≥"), ("\\alpha", "α"), ("\\gamma", "γ"),
       ("\\sigma", "σ"), ("\\rho", "ρ"), ("\\kappa", "κ"), ("\\Delta", "Δ"), ("\\lambda", "λ"), ("\\top", "ᵀ"), ("\\to", "→"),
       ("\\approx", "≈"), ("\\odot", "⊙"), ("\\in", "∈"), ("\\circ", "°"), ("\\dagger", "†"),
       ("\\bar p", "p̄"), ("\\hat d", "d̂"), ("\\,", " "), ("\\cdot", "·")]


def inline_math(m):
    """Simple inline math -> Unicode text (shows in every Word viewer); display equations stay as Word equations."""
    t = m.group(1)
    t = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", t)
    t = t.replace("{", "").replace("}", "") if "^{" not in t and "_{" not in t else t
    for a, b in SYM:
        t = t.replace(a, b)
    t = re.sub(r"\^\{([^}]*)\}", lambda x: x.group(1).translate(SUP), t)
    t = re.sub(r"\^([0-9])", lambda x: x.group(1).translate(SUP), t)
    t = re.sub(r"_\{\\?([^}]*)\}", lambda x: x.group(1).translate(SUB) if x.group(1).isdigit() else "\\textsubscript{" + x.group(1) + "}", t)
    t = re.sub(r"_([0-9])", lambda x: x.group(1).translate(SUB), t)
    t = re.sub(r"_([A-Za-z])", r"\\textsubscript[\1]", t)
    t = t.replace("{", "").replace("}", "").replace("-", "−").replace("^ᵀ", "ᵀ").replace("^°", "°")
    t = re.sub(r"\\textsubscript\[([^\]]*)\]", r"\\textsubscript{\1}", t)
    t = re.sub(r"\\textsubscriptHolm", r"\\textsubscript{Holm}", t)
    return t.replace("<", "\\textless{}").replace(">", "\\textgreater{}").replace("|", "\\textbar{}")


def arch_figure(tex):
    m = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", tex, re.S)
    if not m:
        return tex
    os.makedirs(BUILD, exist_ok=True)
    doc = ("\\documentclass[border=4pt]{standalone}\\usepackage{amsmath,amssymb,tikz}"
           "\\usetikzlibrary{positioning,arrows.meta,fit,calc}\\begin{document}" + m.group(0) + "\\end{document}")
    open(os.path.join(BUILD, "arch.tex"), "w").write(doc)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "arch.tex"], cwd=BUILD, stdout=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", "arch.pdf", "arch"], cwd=BUILD)
    start = tex.rfind("\\resizebox", 0, m.start())
    end = m.end() + 1 if tex[m.end()] == "}" else m.end()
    return tex[:start] + "\\includegraphics[width=\\textwidth]{" + os.path.join(BUILD, "arch.png") + "}" + tex[end:]


def main():
    tex = open(os.path.join(HERE, "main.tex"), encoding="utf-8").read()
    aux = open(os.path.join(HERE, "main.aux"), encoding="utf-8").read()
    num = dict(re.findall(r"\\bibcite\{([^}]+)\}\{(\d+)\}", aux))
    tex = tex[tex.index("\\begin{document}"):]
    tex = arch_figure(tex)
    # numbered citations as plain text
    tex = re.sub(r"~?\\cite\{([^}]+)\}",
                 lambda m: " [" + ", ".join(num.get(k.strip(), "?") for k in m.group(1).split(",")) + "]", tex)
    tex = re.sub(r"\\figorbox\{([^}]+)\}\{([^}]+)\}", r"\\includegraphics[width=\2]{\1}", tex)
    tex = re.sub(r"\\IfFileExists\{[^}]+\}\{(\\includegraphics[^}]*\{[^}]+\})\}\{\}", r"\1", tex)
    tex = unwrap(tex, "\\resizebox", 2)
    # cross-references -> numbers from main.aux
    labels = {k: re.sub(r"\\mbox\s*\{([^}]*)\}", r"\1", v) for k, v in
              re.findall(r"\\newlabel\{([^}]+)\}\{\{(\\mbox\s*\{[^}]*\}|[^}]*)\}", aux)}
    tex = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), tex)
    tex = tex.replace("@{}", "")
    # number the captions as in the PDF ("Table III.", "Fig. 2.")
    def number_caption(m):
        env, body = m.group(1), m.group(2)
        lab = re.search(r"\\label\{([^}]+)\}", body)
        n = labels.get(lab.group(1), "") if lab else ""
        prefix = ("Table " if env.startswith("table") else "Fig. ") + n + ". "
        return m.group(0).replace("\\caption{", "\\caption{" + prefix, 1)
    tex = re.sub(r"\\begin\{(table\*?|figure\*?)\}(.*?)\\end\{\1\}", number_caption, tex, flags=re.S)
    tex = re.sub(r"(?<!\\)\$([^$]+)\$", inline_math, tex)
    tex = tex.replace("\\pending{}", "[PENDING]")
    tex = re.sub(r"\\pending\{([^}]*)\}", r"[PENDING: \1]", tex)
    tex = re.sub(r"\\IfFileExists\{IEEEtran.bst\}.*?\n", "", tex)
    tex = tex.replace("\\bibliography{refs}", "")
    tex = re.sub(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", r"\\textbf{Index Terms:} \1", tex, flags=re.S)
    tex = unwrap(tex, "\\IEEEauthorblockN", 0)
    tex = unwrap(tex, "\\IEEEauthorblockA", 0)
    tex = re.sub(r"\\title\{.*?\}\n", "", tex, count=1)
    # reference list from the .bbl
    bbl = open(os.path.join(HERE, "main.bbl"), encoding="utf-8").read()
    items = re.split(r"\\bibitem\{[^}]+\}", bbl)[1:]
    refs = []
    for it in items:
        it = it.split("\\end{thebibliography}")[0]
        it = re.sub(r"\\BIBentry\w+|\\BIBdecl|\\newblock|\\penalty\d+|\\relax", " ", it)
        it = re.sub(r"\\url\{([^}]*)\}", r"\\url{\1}", it)
        refs.append(" ".join(it.split()))
    tex = tex.replace("\\end{document}", "\\section*{References}\n\\begin{enumerate}\n" +
                      "\n".join(f"\\item {r}" for r in refs) + "\n\\end{enumerate}\n\\end{document}")
    head = ("\\documentclass{article}\\usepackage{amsmath,amssymb,graphicx,booktabs,multirow,hyperref}\n"
            "\\title{" + re.search(r"\\title\{(.*?)\}\n", open(os.path.join(HERE, "main.tex")).read()).group(1) + "}\n")
    os.makedirs(BUILD, exist_ok=True)
    src = os.path.join(BUILD, "paper_for_word.tex")
    open(src, "w", encoding="utf-8").write(head + tex)
    subprocess.run(["pandoc", src, "-f", "latex", "-o", OUT, "--number-sections",
                    "--resource-path", HERE], check=True, cwd=HERE)
    full_width_tables(OUT)
    print("->", OUT)


def full_width_tables(path):
    """Tables at 100% page width with autofit, so wide tables do not collapse into narrow columns."""
    import shutil
    import zipfile
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                x = data.decode("utf-8")
                x = re.sub(r"<w:tblW [^>]*/>", '<w:tblW w:type="pct" w:w="5000" />', x)
                x = re.sub(r"<w:tblLayout [^>]*/>", "", x)
                data = x.encode("utf-8")
            zout.writestr(item, data)
    shutil.move(tmp, path)


if __name__ == "__main__":
    sys.exit(main())
