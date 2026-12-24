#!/usr/bin/env python3
"""
Deterministic publication-quality verification gate for the standalone pure-ellipticity
6D Helium HHG Physical Review Letters manuscript (paper/manuscript_prl.tex) and
Supplemental Material (paper/supplemental_prl.tex).

Enforces:
  1. ZERO entanglement / double-continuum (P_II) leakage across Main Text, SM, and BibTeX.
  2. Zero raw code / CLI / Lean / software jargon tokens or raw filenames in Main Text & SM.
  3. Zero dangling trailing 'x' / '\\times' multiplier suffixes in both TeX files.
  4. Zero 'converged 293-channel' overclaims.
  5. Strict monotonic citation order for figures, subpanels, and tables (verified dynamically
     against compiled .aux numbering as well as core Figs. 1-4 / S1-S3).
  6. DATA AVAILABILITY integrity (verbatim APS statement, zero GitHub URLs).
  7. True official APS PRL 3,750-word-equivalent budget compliance using texcount +
     dynamically measured PDF MediaBox aspect ratios with APS's exact formulas:
       - Single-column figure: 150 / (width/height) + 20
       - Double-column figure*: 300 / (0.5 * width/height) + 40
  8. Zero LaTeX fatal errors, zero Overfull \\hbox (> 1.0 pt; warns on > 0), zero undefined
     or multiply-defined refs/citations, zero float/hyperref warnings, and PDF freshness.
  9. Zero subplot titles, print-legible figure font thresholds (panel >= 14.5 pt,
     axis >= 12.5 pt, ticks >= 10.8 pt, legends >= 10.0 pt), and strict 0.00 pt (<= 0.05 pt)
     panel-letter alignment via pdftotext -bbox.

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
SCRIPTS = os.path.join(ROOT, "scripts")
MAIN_TEX = os.path.join(PAPER, "manuscript_prl.tex")
SM_TEX = os.path.join(PAPER, "supplemental_prl.tex")
BIB_FILE = os.path.join(PAPER, "refs_prl.bib")
MAIN_LOG = os.path.join(PAPER, "manuscript_prl.log")
SM_LOG = os.path.join(PAPER, "supplemental_prl.log")
MAIN_AUX = os.path.join(PAPER, "manuscript_prl.aux")
SM_AUX = os.path.join(PAPER, "supplemental_prl.aux")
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


def check_dynamic_aux_order(prose, aux_path, prefix, kind_name):
    """Verify monotonic first-citation order for every figure/table label in the .aux file."""
    if not os.path.exists(aux_path):
        return False, f"missing {os.path.basename(aux_path)}"
    aux_txt = open(aux_path).read()
    # REVTeX writes \newlabel{fig:foo}{{1}{2}{...}} or {{S1}{4}{...}}
    entries = []
    for m in re.finditer(r"\\newlabel\{(" + re.escape(prefix) + r"[^}]+)\}\{\{([^}]+)\}", aux_txt):
        lbl, num_str = m.group(1), m.group(2)
        if "@" in lbl:
            continue
        entries.append((lbl, num_str))
    if not entries:
        return True, "none"
    first_pos = []
    for lbl, num_str in entries:
        m = re.search(r"\\ref\{" + re.escape(lbl) + r"\}", prose)
        if not m:
            return False, f"uncited {kind_name} {lbl} ({num_str})"
        first_pos.append((f"{lbl}[{num_str}]", m.start()))
    positions = [p for _, p in first_pos]
    if positions != sorted(positions):
        order_str = " -> ".join(f"{l}@{p}" for l, p in sorted(first_pos, key=lambda x: x[1]))
        return False, f"out-of-order {kind_name}: {order_str}"
    return True, f"{len(entries)} {kind_name} strictly monotonic"


def pdf_page_size_pts(pdf_path):
    out = subprocess.check_output(["pdfinfo", pdf_path], text=True)
    m = re.search(r"Page size:\s*([0-9.]+)\s*x\s*([0-9.]+)\s*pts", out)
    if not m:
        raise RuntimeError(f"Could not parse Page size from pdfinfo for {pdf_path}")
    return float(m.group(1)), float(m.group(2))


def compute_aps_figure_words(main_body):
    """Parse figure / figure* environments and compute official APS PRL word equivalents."""
    fig_blocks = re.findall(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", main_body, flags=re.S)
    total = 0
    details = []
    included_paths = []
    for env, content in fig_blocks:
        m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", content)
        if not m:
            continue
        rel_path = m.group(1)
        pdf_path = os.path.join(PAPER, rel_path if rel_path.endswith(".pdf") else rel_path + ".pdf")
        included_paths.append(pdf_path)
        w_pts, h_pts = pdf_page_size_pts(pdf_path)
        aspect = w_pts / h_pts
        if env == "figure*":
            # Official APS PRL double-column formula: 300 / (0.5 * aspect) + 40
            words = int(round(300.0 / (0.5 * aspect) + 40.0))
        else:
            # Official APS PRL single-column formula: 150 / aspect + 20
            words = int(round(150.0 / aspect + 20.0))
        total += words
        details.append(f"{os.path.basename(pdf_path)}({env},ar={aspect:.2f})={words}")
    return total, details, included_paths


def check_figure_script_typography(script_path):
    """AST-based audit of figure script for zero subplot titles and print-legible font thresholds."""
    import ast
    src = open(script_path).read()
    tree = ast.parse(src, filename=script_path)
    issues = []

    def num_val(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        return None

    def kw_num(call, name):
        for kw in call.keywords:
            if kw.arg == name:
                return num_val(kw.value)
        return None

    for node in ast.walk(tree):
        # Check dict literals for rcParams font thresholds
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    val = num_val(v)
                    if val is None:
                        continue
                    if k.value == "axes.labelsize" and val < 12.5:
                        issues.append(f"L{k.lineno}: axes.labelsize={val} < 12.5 pt")
                    elif k.value in ("xtick.labelsize", "ytick.labelsize") and val < 10.8:
                        issues.append(f"L{k.lineno}: {k.value}={val} < 10.8 pt")
                    elif k.value == "legend.fontsize" and val < 10.0:
                        issues.append(f"L{k.lineno}: legend.fontsize={val} < 10.0 pt")

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr == "set_title":
                issues.append(f"L{node.lineno}: subplot .set_title() forbidden")
            elif attr == "legend":
                fs = kw_num(node, "fontsize")
                if fs is not None and fs < 10.0:
                    issues.append(f"L{node.lineno}: legend fontsize={fs} < 10.0 pt")
            elif attr in ("set_xlabel", "set_ylabel", "set_label"):
                fs = kw_num(node, "fontsize")
                if fs is not None and fs < 12.5:
                    issues.append(f"L{node.lineno}: {attr} fontsize={fs} < 12.5 pt")
            elif attr == "tick_params":
                ls = kw_num(node, "labelsize")
                if ls is not None and ls < 10.8:
                    issues.append(f"L{node.lineno}: tick labelsize={ls} < 10.8 pt")
            elif attr == "text" and len(node.args) >= 3:
                arg2 = node.args[2]
                if isinstance(arg2, ast.Constant) and isinstance(arg2.value, str) and re.fullmatch(r"\([a-d]\)", arg2.value.strip()):
                    fs = kw_num(node, "fontsize")
                    if fs is not None and fs < 14.5:
                        issues.append(f"L{node.lineno}: panel label {arg2.value} fontsize={fs} < 14.5 pt")

    return issues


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

    # 2. Forbidden jargon / code / CLI / raw-filename / Lean tokens in Main Text
    common_forbidden = [
        r"\bMPI_Alltoallv\b", r"\bsym_1trans\b", r"\btwo_trans\b", r"\bCSR\b",
        r"\bqprop1e\b", r"\bqprop2e(?:_ellip)?\b", r"\bunknowns\b",
        r"\bdB\b", r"\baudit\b", r"\blive\b", r"\binvolution\b",
        r"\bprlimit\b", r"\bflock\b", r"\bscipy\b", r"\bnumpy\b", r"\bmatplotlib\b",
        r"github\.com",
        r"\b[A-Za-z0-9_]+\.(?:py|cpp|hpp|csv|json|lean|sh)\b",
        r"\bEllipticalHHG\b", r"\bcoherency_sum_psd\b", r"\bcooperative_halfwidth_",
        r"\bstokes_coherency_", r"\bxy_dipole_preserves_",
    ]
    main_forbidden = common_forbidden + [
        r"\bHorner\b", r"\bGershgorin\b", r"\bNumerov\b", r"\bCrank[-–]?Nicolson\b",
        r"\bChebyshev\b",
    ]
    hits = [pat for pat in main_forbidden if re.search(pat, main_tex, re.I)]
    check("Main Text free of forbidden code/CLI/jargon/filename tokens", len(hits) == 0, f"hits={hits}")

    sm_hits = [pat for pat in common_forbidden if re.search(pat, sm_tex, re.I)]
    check("Supplemental Material free of forbidden code/CLI/jargon/filename tokens", len(sm_hits) == 0, f"hits={sm_hits}")

    # 3. Zero dangling trailing multiplier 'x' / '\times' suffixes
    dangling_pat = r"(?:\d|10\^\{?\d+\}?)\s*(?:\\times(?!\s*(?:10|\d|\\mathrm))|×(?!\s*\d))"
    m_dang = re.findall(dangling_pat, main_tex)
    s_dang = re.findall(dangling_pat, sm_tex)
    check("Main Text free of dangling trailing 'x'/'\\times' suffixes", len(m_dang) == 0, f"found={m_dang}")
    check("Supplemental Material free of dangling trailing 'x'/'\\times' suffixes", len(s_dang) == 0, f"found={s_dang}")

    # 4. No 'converged 293' overclaim
    overclaim_pat = r"converged\s+293|293[- ]?ch(?:annel)?\s+converged"
    oc_m = re.findall(overclaim_pat, main_tex, re.I)
    oc_s = re.findall(overclaim_pat, sm_tex, re.I)
    check("No 'converged 293-channel' overclaims in Main Text or SM", len(oc_m) == 0 and len(oc_s) == 0,
          f"main={oc_m}, sm={oc_s}")

    # 5. Strict monotonic citation order in Main Text (body excluding captions)
    main_body = main_tex.split(r"\maketitle")[1].split(r"\begin{acknowledgments}")[0]
    main_prose = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", " ", main_body, flags=re.S)
    ok, msg = check_dynamic_aux_order(main_prose, MAIN_AUX, "fig:", "Main Figs")
    check("Main Text figure citation order (dynamic .aux monotonic)", ok, msg)
    ok, msg = check_dynamic_aux_order(main_prose, MAIN_AUX, "tab:", "Main Tables")
    check("Main Text table citation order (dynamic .aux monotonic)", ok, msg)
    ok, msg = check_monotonic_order(main_prose, [r"\\ref\{fig:mechanism\}\(a\)", r"\\ref\{fig:mechanism\}\(b\)"], "Fig. 1 subpanels")
    check("Main Text Fig. 1 subpanel order ((a) -> (b))", ok, msg)
    ok, msg = check_monotonic_order(main_prose, [r"\\ref\{fig:cooperative\}\(a\)", r"\\ref\{fig:cooperative\}\(b\)"], "Fig. 3 subpanels")
    check("Main Text Fig. 3 subpanel order ((a) -> (b))", ok, msg)
    ok, msg = check_monotonic_order(main_prose, [r"\\ref\{fig:scattering\}\(a\)", r"\\ref\{fig:scattering\}\(b\)"], "Fig. 4 subpanels")
    check("Main Text Fig. 4 subpanel order ((a) -> (b))", ok, msg)

    # 6. Strict monotonic citation order in Supplemental Material (body excluding captions)
    sm_body = sm_tex.split(r"\maketitle")[1].split(r"\bibliography")[0]
    sm_prose = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", " ", sm_body, flags=re.S)
    ok, msg = check_dynamic_aux_order(sm_prose, SM_AUX, "tab:", "SM Tables")
    check("SM table citation order (dynamic .aux monotonic)", ok, msg)
    ok, msg = check_dynamic_aux_order(sm_prose, SM_AUX, "fig:", "SM Figs")
    check("SM whole-figure citation order (dynamic .aux monotonic)", ok, msg)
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
    if re.search(r"\\ref\{fig:sm_conv_stokes\}", sm_prose):
        ok, msg = check_monotonic_order(sm_prose, [
            r"\\ref\{fig:sm_conv_stokes\}\(a\)",
            r"\\ref\{fig:sm_conv_stokes\}\(b\)",
            r"\\ref\{fig:sm_conv_stokes\}\(c\)",
            r"\\ref\{fig:sm_conv_stokes\}\(d\)",
        ], "Fig. S4 subpanels")
        check("SM Fig. S4 subpanel order ((a) -> (b) -> (c) -> (d))", ok, msg)

    # 7. DATA AVAILABILITY integrity
    da_ok = "The data that support the findings of this study are available from the authors upon reasonable request." in main_tex
    check("Main Text Data Availability preserved verbatim", da_ok)

    # 8. True official APS PRL word-equivalent budget <= 3750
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
        raise RuntimeError("texcount is required for official APS PRL word-count verification")

    fig_words, fig_details, main_fig_paths = compute_aps_figure_words(main_body)
    tab_blocks = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", main_body, flags=re.S)
    n_tab_rows = sum(len(re.findall(r"\\\\", tb)) for tb in tab_blocks)
    n_tab_fn = len(re.findall(r"\\footnotetext\[\d+\]", main_body))
    n_tab_lines = max(14, n_tab_rows + n_tab_fn)
    table_words = 13 + int(round(6.5 * n_tab_lines))
    total_prl_words = prose_words + cap_words + len(eqs) * 16 + fig_words + table_words
    check("Official APS PRL word-equivalent budget (<= 3750)", total_prl_words <= 3750,
          f"{total_prl_words} / 3750 (prose={prose_words}, caps={cap_words}, figs={fig_words} [{' + '.join(fig_details)}], tab={table_words} [{n_tab_lines} lines], eqs={len(eqs)*16}{tc_detail})")

    # 9. LaTeX log cleanliness & PDF freshness for both PDFs
    for lbl, tex_p, pdf_p, log in [
        ("Main Text", MAIN_TEX, MAIN_PDF, main_log),
        ("Supplemental Material", SM_TEX, SM_PDF, sm_log),
    ]:
        fatal = re.findall(r"^! .*$", log, flags=re.M)
        overfull_all = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)
        overfull_gt1 = [float(x) for x in overfull_all if float(x) > 1.0]
        undef = re.findall(
            r"Warning:.*(?:undefined|multiply[- ]defined|empty link|Float too large|float is stuck|Token not allowed)",
            log,
        )
        fresh = os.path.exists(pdf_p) and (os.path.getmtime(pdf_p) + 1.0 >= os.path.getmtime(tex_p))
        check(f"{lbl} PDF freshly compiled and zero fatal LaTeX errors", fresh and len(fatal) == 0,
              f"fresh={fresh}, fatal={len(fatal)}")
        check(f"{lbl} log: zero Overfull \\hbox > 1.0 pt", len(overfull_gt1) == 0,
              f"total={len(overfull_all)}, gt1pt={overfull_gt1}")
        check(f"{lbl} log: zero undefined/multiply-defined/float/hyperref warnings", len(undef) == 0,
              f"warnings={undef}")

    # 10. All included vector PDF figures & both compiled PDFs exist and are non-empty
    sm_fig_matches = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", sm_body)
    sm_fig_paths = [os.path.join(PAPER, p if p.endswith(".pdf") else p + ".pdf") for p in sm_fig_matches]
    req_files = [MAIN_PDF, SM_PDF] + main_fig_paths + sm_fig_paths
    missing = [os.path.basename(p) for p in req_files if not (os.path.exists(p) and os.path.getsize(p) > 1000)]
    check(f"All {len(main_fig_paths)+len(sm_fig_paths)} vector PDF figures + 2 compiled PDFs exist and non-empty",
          len(missing) == 0, f"missing={missing}")

    # 11. Strict 0.00 pt (<= 0.05 pt) pdftotext -bbox panel-letter alignment gate on all multipanel figures
    multipanel_specs = [
        ("fig1_mechanism_sketch.pdf", ["(a)", "(b)"]),
        ("fig3_cooperative_law.pdf", ["(a)", "(b)"]),
        ("fig4_scattering_circularity.pdf", ["(a)", "(b)"]),
        ("figS1_gauge_and_nyquist.pdf", ["(a)", "(b)", "(c)", "(d)"]),
        ("figS2_mainelliptical_diagnostics.pdf", ["(a)", "(b)", "(c)", "(d)"]),
    ]
    # Auto-detect any additional SM multipanel PDFs (e.g., figS4_*.pdf)
    for fp in sm_fig_paths:
        bn = os.path.basename(fp)
        if bn not in {s[0] for s in multipanel_specs} and bn != "figS3_semiclassical_yields.pdf" and os.path.exists(fp):
            out_xml = subprocess.check_output(["pdftotext", "-bbox", fp, "-"], text=True)
            found = [p for p in ["(a)", "(b)", "(c)", "(d)"] if f">{p}<" in out_xml]
            if len(found) in (2, 4):
                multipanel_specs.append((bn, found))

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
            check(f"Panel alignment 0.00 pt (<= 0.05 pt): {fn}", max_drift <= 0.05, f"max_drift={max_drift:.2f} pt")
        else:
            check(f"Panel alignment 0.00 pt (<= 0.05 pt): {fn}", False, f"missing panel labels: found {list(coords.keys())}")

    # 12. Deterministic zero-subplot-title and print-legible font thresholds on figure scripts
    for sname in ("make_fig1_sketch.py", "make_prl_figures.py", "make_sm_figures.py"):
        spath = os.path.join(SCRIPTS, sname)
        if os.path.exists(spath):
            issues = check_figure_script_typography(spath)
            check(f"Figure typography & zero subplot titles: {sname}", len(issues) == 0,
                  "clean" if not issues else "; ".join(issues))

    print(f"\nSUMMARY: {PASSED}/{PASSED + FAILED} checks PASSED.")
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
