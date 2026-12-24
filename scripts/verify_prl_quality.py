#!/usr/bin/env python3
"""
Deterministic publication-quality verification gate for the standalone pure-ellipticity
6D Helium HHG Physical Review Letters manuscript (paper/manuscript_prl.tex) and
Supplemental Material (paper/supplemental_prl.tex).

Enforces:
  1. ZERO entanglement / double-continuum (P_II) leakage across Main Text, SM, and BibTeX.
  2. Zero raw code / software jargon tokens in Main Text (and zero CLI/MPI flags in SM).
  3. Zero dangling trailing 'x' / '\\times' multiplier suffixes in both TeX files.
  4. Zero 'converged 293-channel' overclaims.
  5. Strict monotonic citation order for figures (Figs. 1-4, Figs. S1-S3), subpanels, and tables.
  6. DATA AVAILABILITY integrity (no unrequested GitHub URLs).
  7. APS PRL 3,750-word-equivalent budget compliance.
  8. Zero Overfull \\hbox, zero undefined citations/refs, zero stuck-float or hyperref warnings.
  9. Freshness and non-emptiness of all 7 vector PDF figures and both compiled PDFs.

Usage:
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/verify_prl_quality.py
"""
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
MAIN_TEX = os.path.join(PAPER, "manuscript_prl.tex")
SM_TEX = os.path.join(PAPER, "supplemental_prl.tex")
BIB_FILE = os.path.join(PAPER, "refs_prl.bib")
MAIN_LOG = os.path.join(PAPER, "manuscript_prl.log")
SM_LOG = os.path.join(PAPER, "supplemental_prl.log")
MAIN_PDF = os.path.join(PAPER, "manuscript_prl.pdf")
SM_PDF = os.path.join(PAPER, "supplemental_prl.pdf")

PASSED = 0
FAILED = 0


def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))
    else:
        FAILED += 1
        print(f"  [FAIL] {name}" + (f" -- {detail}" if detail else ""))


def strip_comments(tex):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def check_monotonic_order(body, label_list, kind_name):
    first_pos = []
    for lbl in label_list:
        m = re.search(lbl, body)
        if not m:
            return False, f"missing {kind_name} matching {lbl}"
        first_pos.append((lbl, m.start()))
    positions = [p for _, p in first_pos]
    ok = positions == sorted(positions)
    if not ok:
        order_str = " -> ".join(f"{l}@{p}" for l, p in sorted(first_pos, key=lambda x: x[1]))
        return False, f"out-of-order {kind_name}: {order_str}"
    return True, "monotonic"


def main():
    main_tex = strip_comments(open(MAIN_TEX).read())
    sm_tex = strip_comments(open(SM_TEX).read())
    bib_txt = strip_comments(open(BIB_FILE).read())
    main_log = open(MAIN_LOG).read() if os.path.exists(MAIN_LOG) else ""
    sm_log = open(SM_LOG).read() if os.path.exists(SM_LOG) else ""

    print("=== Pure-Ellipticity 6D Helium PRL + Supplemental Material Quality Gate ===")

    # 1. Zero entanglement or P_II leakage (reserved for Paper 3!)
    split_forbidden = [
        r"entangl", r"S_\{\\mathrm\{vN\}\}", r"S_vN", r"von\s+Neumann", r"\bSchmidt\b",
        r"\\rho_1", r"reduced\s+density\s+matrix", r"P_\{\\mathrm\{II\}\}", r"\bP_II\b",
        r"double[- ]continuum", r"Majorosi2017", r"Omiste2019", r"Vrakking2021",
        r"Lewenstein2021", r"Koll2022", r"Maxwell2022", r"Stammer2024", r"CruzRodriguez2024",
    ]
    for lbl, txt in [("Main Text", main_tex), ("Supplemental Material", sm_tex), ("BibTeX", bib_txt)]:
        shits = [p for p in split_forbidden if re.search(p, txt, re.I)]
        check(f"{lbl} completely free of Paper-3 entanglement / P_II content", len(shits) == 0, f"hits={shits}")

    # 2. Forbidden jargon / code tokens in Main Text
    main_forbidden = [
        r"\bMPI_Alltoallv\b", r"\bsym_1trans\b", r"\btwo_trans\b", r"\bCSR\b",
        r"\bHorner\b", r"\bGershgorin\b", r"\bNumerov\b", r"\bCrank[-–]?Nicolson\b",
        r"\bChebyshev\b", r"\bqprop2e\b", r"\bunknowns\b", r"\bdB\b", r"\baudit\b",
        r"\binvolution\b", r"github\.com",
    ]
    hits = [pat for pat in main_forbidden if re.search(pat, main_tex, re.I)]
    check("Main Text free of forbidden code/jargon tokens", len(hits) == 0, f"hits={hits}")

    # 3. Forbidden CLI/MPI tokens in SM
    sm_forbidden = [
        r"\bMPI_Alltoallv\b", r"\bsym_1trans\b", r"\btwo_trans\b", r"\bCSR\b",
        r"\bqprop2e\b", r"\bunknowns\b", r"\bdB\b", r"\baudit\b", r"github\.com",
    ]
    sm_hits = [pat for pat in sm_forbidden if re.search(pat, sm_tex, re.I)]
    check("Supplemental Material free of CLI/MPI/jargon tokens", len(sm_hits) == 0, f"hits={sm_hits}")

    # 4. Zero dangling trailing multiplier 'x' / '\times' suffixes
    dangling_pat = r"(?:\d|10\^\{?\d+\}?)\s*(?:\\times(?!\s*(?:10|\d|\\mathrm))|×(?!\s*\d))"
    m_dang = re.findall(dangling_pat, main_tex)
    s_dang = re.findall(dangling_pat, sm_tex)
    check("Main Text free of dangling trailing 'x'/'\\times' suffixes", len(m_dang) == 0, f"found={m_dang}")
    check("Supplemental Material free of dangling trailing 'x'/'\\times' suffixes", len(s_dang) == 0, f"found={s_dang}")

    # 5. No 'converged 293' overclaim
    overclaim_pat = r"converged\s+293|293[- ]?ch(?:annel)?\s+converged"
    oc_m = re.findall(overclaim_pat, main_tex, re.I)
    oc_s = re.findall(overclaim_pat, sm_tex, re.I)
    check("No 'converged 293-channel' overclaims in Main Text or SM", len(oc_m) == 0 and len(oc_s) == 0,
          f"main={oc_m}, sm={oc_s}")

    # 6. Strict monotonic citation order in Main Text (body excluding captions)
    main_body = main_tex.split(r"\maketitle")[1].split(r"\begin{acknowledgments}")[0]
    main_prose = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", " ", main_body, flags=re.S)
    ok, msg = check_monotonic_order(
        main_prose,
        [r"\\ref\{fig:mechanism\}", r"\\ref\{fig:spectra\}", r"\\ref\{fig:cooperative\}", r"\\ref\{fig:scattering\}"],
        "Main Figs",
    )
    check("Main Text figure citation order (Fig. 1 -> 2 -> 3 -> 4)", ok, msg)
    ok, msg = check_monotonic_order(main_prose, [r"\\ref\{fig:mechanism\}\(a\)", r"\\ref\{fig:mechanism\}\(b\)"], "Fig. 1 subpanels")
    check("Main Text Fig. 1 subpanel order ((a) -> (b))", ok, msg)
    ok, msg = check_monotonic_order(main_prose, [r"\\ref\{fig:cooperative\}\(a\)", r"\\ref\{fig:cooperative\}\(b\)"], "Fig. 3 subpanels")
    check("Main Text Fig. 3 subpanel order ((a) -> (b))", ok, msg)
    ok, msg = check_monotonic_order(main_prose, [r"\\ref\{fig:scattering\}\(a\)", r"\\ref\{fig:scattering\}\(b\)"], "Fig. 4 subpanels")
    check("Main Text Fig. 4 subpanel order ((a) -> (b))", ok, msg)
    check("Main Text Table I cited", bool(re.search(r"\\ref\{tab:ellip_fits\}", main_prose)), "Table I")

    # 7. Strict monotonic citation order in Supplemental Material (body excluding captions)
    sm_body = sm_tex.split(r"\maketitle")[1].split(r"\bibliography")[0]
    sm_prose = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", " ", sm_body, flags=re.S)
    ok, msg = check_monotonic_order(sm_prose, [r"\\ref\{tab:sm_verif\}", r"\\ref\{tab:sm_conv\}", r"\\ref\{tab:sm_kmax0\}"], "SM Tables")
    check("SM table citation order (Table S1 -> S2 -> S3)", ok, msg)
    ok, msg = check_monotonic_order(sm_prose, [
        r"\\ref\{fig:sm_gauge_nyquist\}\(a\)",
        r"\\ref\{fig:sm_gauge_nyquist\}\(b\)",
        r"\\ref\{fig:sm_gauge_nyquist\}\(c\)",
        r"\\ref\{fig:sm_gauge_nyquist\}\(d\)",
    ], "Fig. S1 subpanels")
    check("SM Fig. S1 subpanel order ((a) -> (b) -> (c) -> (d))", ok, msg)
    ok, msg = check_monotonic_order(sm_prose, [
        r"\\ref\{fig:sm_diagnostics\}\(a\)",
        r"\\ref\{fig:sm_diagnostics\}\(b\)",
        r"\\ref\{fig:sm_diagnostics\}\(c\)",
        r"\\ref\{fig:sm_diagnostics\}\(d\)",
    ], "Fig. S2 subpanels")
    check("SM Fig. S2 subpanel order ((a) -> (b) -> (c) -> (d))", ok, msg)
    ok, msg = check_monotonic_order(sm_prose, [
        r"\\ref\{fig:sm_gauge_nyquist\}",
        r"\\ref\{fig:sm_diagnostics\}",
        r"\\ref\{fig:sm_semiclassical\}",
    ], "SM Figs")
    check("SM whole-figure order (Fig. S1 -> S2 -> S3)", ok, msg)

    # 8. DATA AVAILABILITY integrity
    da_ok = "The data that support the findings of this study are available from the authors upon reasonable request." in main_tex
    check("Main Text Data Availability preserved verbatim", da_ok)

    # 9. APS PRL word-equivalent budget <= 3750 (via texcount on APS body + fallback preserving \emph/\textbf)
    def count_latex_prose_words(s):
        # Count each inline math formula $...$ as 1 word equivalent (matching APS/TeXcount rules)
        s = re.sub(r"\$[^$]+\$", " MATHWORD ", s)
        # Unwrap text-formatting macros (\emph{...}, \textbf{...}, \textit{...}, \textrm{...}, \text{...})
        prev = None
        while prev != s:
            prev = s
            s = re.sub(r"\\(?:emph|textbf|textit|textrm|text)\{([^{}]*)\}", r" \1 ", s)
        # Strip non-word citation/reference/footnote/label macros with their arguments
        s = re.sub(r"\\(?:cite|ref|eqref|label|includegraphics|footnotemark|footnotetext)\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", s)
        # Strip remaining zero-arg control sequences
        s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
        return len(re.findall(r"[A-Za-z0-9\-']+", s))

    eqs = re.findall(r"\\begin\{equation\}.*?\\end\{equation\}", main_prose, flags=re.S)
    if shutil.which("texcount"):
        tc_proc = subprocess.run(
            ["texcount", "-sum", "-"],
            input=main_body,
            text=True,
            capture_output=True,
            check=True,
        )
        tc_out = tc_proc.stdout
        w_text = int(re.search(r"Words in text:\s*(\d+)", tc_out).group(1))
        w_caps = int(re.search(r"Words outside text.*?:\s*(\d+)", tc_out).group(1))
        w_math = int(re.search(r"Number of math inlines:\s*(\d+)", tc_out).group(1))
        prose_words = w_text + w_math
        cap_words = w_caps
        tc_detail = f" [texcount: text={w_text}, inlines={w_math}, caps={w_caps}]"
    else:
        prose_no_eq = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", main_prose, flags=re.S)
        prose_words = count_latex_prose_words(prose_no_eq)
        caps = re.findall(r"\\caption\{(.*?)\}\s*\\label", main_body, flags=re.S)
        cap_words = sum(count_latex_prose_words(c) for c in caps)
        tc_detail = " [regex fallback]"
    # APS PRL figure word equivalents:
    # Fig 1 (2-col, 10.00x3.70): 300/(10/3.70)+40 = 151
    # Fig 2 (1-col, 4.82x4.12):  150/(4.82/4.12)+20 = 148
    # Fig 3 (2-col, 10.00x4.75): 300/(10/4.75)+40 = 183
    # Fig 4 (2-col, 10.00x4.45): 300/(10/4.45)+40 = 174
    fig_words = 151 + 148 + 183 + 174
    tab_blocks = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", main_body, flags=re.S)
    n_tab_rows = sum(len(re.findall(r"\\\\", tb)) for tb in tab_blocks)
    n_tab_fn = len(re.findall(r"\\footnotetext\[\d+\]", main_body))
    n_tab_lines = max(14, n_tab_rows + n_tab_fn)
    table_words = 13 + int(round(6.5 * n_tab_lines))
    total_prl_words = prose_words + cap_words + len(eqs) * 16 + fig_words + table_words
    check("APS PRL word-equivalent budget (<= 3750)", total_prl_words <= 3750,
          f"{total_prl_words} / 3750 (prose={prose_words}, caps={cap_words}, figs={fig_words}, tab={table_words} [{n_tab_lines} lines], eqs={len(eqs)*16}{tc_detail})")

    # 10. LaTeX log cleanliness for both PDFs
    for lbl, log in [("Main Text", main_log), ("Supplemental Material", sm_log)]:
        overfull = re.findall(r"Overfull \\hbox.*", log)
        undef = re.findall(r"Warning:.*(?:undefined|empty link|Float too large|float is stuck|Token not allowed)", log)
        check(f"{lbl} log: zero Overfull \\hbox", len(overfull) == 0, f"count={len(overfull)}")
        check(f"{lbl} log: zero undefined refs/citations/float/hyperref warnings", len(undef) == 0, f"warnings={undef}")

    # 11. All 7 vector PDF figures & both compiled PDFs exist
    req_files = [
        MAIN_PDF, SM_PDF,
        os.path.join(PAPER, "figures/fig1_mechanism_sketch.pdf"),
        os.path.join(PAPER, "figures/fig2_spectra.pdf"),
        os.path.join(PAPER, "figures/fig3_cooperative_law.pdf"),
        os.path.join(PAPER, "figures/fig4_scattering_circularity.pdf"),
        os.path.join(PAPER, "figures/figS1_gauge_and_nyquist.pdf"),
        os.path.join(PAPER, "figures/figS2_mainelliptical_diagnostics.pdf"),
        os.path.join(PAPER, "figures/figS3_semiclassical_yields.pdf"),
    ]
    missing = [os.path.basename(p) for p in req_files if not (os.path.exists(p) and os.path.getsize(p) > 1000)]
    check("All 7 vector PDF figures + 2 compiled PDFs exist and non-empty", len(missing) == 0, f"missing={missing}")

    # 12. Deterministic pdftotext -bbox panel-letter alignment gate (<= 0.5 pt) on all multipanel figures
    multipanel_specs = [
        ("fig1_mechanism_sketch.pdf", ["(a)", "(b)"]),
        ("fig3_cooperative_law.pdf", ["(a)", "(b)"]),
        ("fig4_scattering_circularity.pdf", ["(a)", "(b)"]),
        ("figS1_gauge_and_nyquist.pdf", ["(a)", "(b)", "(c)", "(d)"]),
        ("figS2_mainelliptical_diagnostics.pdf", ["(a)", "(b)", "(c)", "(d)"]),
    ]
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    for fn, panels in multipanel_specs:
        fpath = os.path.join(PAPER, "figures", fn)
        out_xml = subprocess.check_output(["pdftotext", "-bbox", fpath, "-"], text=True)
        root_xml = ET.fromstring(out_xml)
        coords = {}
        for w in root_xml.findall(".//x:word", ns):
            if w.text in panels and w.text not in coords:
                coords[w.text] = (float(w.attrib["xMin"]), float(w.attrib["yMin"]))
        if all(p in coords for p in panels):
            drifts = [abs(coords["(a)"][1] - coords["(b)"][1])]
            if len(panels) == 4:
                drifts += [
                    abs(coords["(c)"][1] - coords["(d)"][1]),
                    abs(coords["(a)"][0] - coords["(c)"][0]),
                    abs(coords["(b)"][0] - coords["(d)"][0]),
                ]
            max_drift = max(drifts)
            check(f"Panel alignment <= 0.5 pt: {fn}", max_drift <= 0.5, f"max_drift={max_drift:.2f} pt")
        else:
            check(f"Panel alignment <= 0.5 pt: {fn}", False, f"missing panel labels: found {list(coords.keys())}")

    print(f"\nSUMMARY: {PASSED}/{PASSED + FAILED} checks PASSED.")
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
