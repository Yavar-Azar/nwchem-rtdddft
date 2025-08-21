# NWChem TDDFT Visualizer — robust & polished
# --------------------------------------------
# Features:
# - Upload NWChem TDDFT output, parse excitations & contributions
# - Robust parser handles symmetry labels like a', a"
# - Combines X & Y amplitudes per (Occ, Virt) as |X|^2 + |Y|^2
# - Stick spectrum + broadened spectrum in a single plot
# - Unit toggle (nm / eV), eV axis inverted (high E left)
# - Visible-spectrum color background (380–780 nm)
# - HOMO/LUMO mapping for contributions
# - CSV and figure downloads

import io
import re
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ---------- Constants & unit helpers ----------
EV_NM = 1239.8419843320026  # Planck*c in nm·eV

def ev_to_nm(e):
    e = np.asarray(e, dtype=float)
    return EV_NM / e

def nm_to_ev(lam_nm):
    lam_nm = np.asarray(lam_nm, dtype=float)
    return EV_NM / lam_nm

def nice_float(x, digits=4):
    try:
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)

# ---------- Robust NWChem TDDFT parser ----------
def parse_nwchem_tddft(text: str):
    """
    Parse NWChem TDDFT excitations from output text.

    Handles:
    - Block style:
        Root   N singlet a" ...   <energy> eV
        Dipole Oscillator Strength  <f_dipole>
        Total Oscillator Strength   <f_total>
        Occ.  xx  a'  ---  Virt.  yy  a"    <amp> X|Y
        (X and Y lines may both appear for the same pair; we combine |amp|^2)
    - Inline style:
        Root 1: <energy> eV  f = <f>
          69 -> 70   0.80
          68 -> 70   0.17
    """
    lines = text.splitlines()
    N = len(lines)
    i = 0
    excitations = []

    # Headers
    root_header_eV = re.compile(r'^\s*Root\s+(\d+).*?([0-9]*\.?[0-9]+)\s*eV\b', re.I)
    inline_headers = [
        re.compile(r'^\s*Root\s*(\d+)\s*:\s*([0-9]*\.?[0-9]+)\s*eV.*?f\s*=\s*([0-9]*\.?[0-9]+)', re.I),
        re.compile(r'^\s*Excited\s+state\s*(\d+)\s*:\s*.*?(?:energy|excitation)[^\n]*\(\s*eV\s*\)[^=]*=\s*([0-9]*\.?[0-9]+).*?(?:f\s*=|oscillator\s*strength\s*=)\s*([0-9]*\.?[0-9]+)', re.I),
        re.compile(r'^\s*State\s*(\d+)\s*:\s*.*?=\s*([0-9]*\.?[0-9]+)\s*eV.*?(?:f\s*=|oscillator\s*strength\s*=)\s*([0-9]*\.?[0-9]+)', re.I),
    ]

    # Transitions
    # Inline arrow style "69 -> 70 0.80" or "69 -> 70 80%"
    arrow_re = re.compile(r'^\s*(\d+)\s*\S*\s*->\s*(\d+)\s*\S*\s+([+-]?[0-9]*\.?[0-9]+)\s*(%?)\s*$')
    # Occ/Virt lines with symmetry labels after numbers (e.g., a, b, a', a")
    # Capture optional trailing X/Y component flag
    occvirt_re = re.compile(
        r'Occ\.\s*(\d+)\s*\S*\s*---\s*Virt\.\s*(\d+)\s*\S*\s*([+-]?[0-9]*\.?[0-9]+)\s*([XY])?',
        re.I
    )

    def finalize_from_amp2(amp2_dict):
        if not amp2_dict:
            return []
        tot = sum(amp2_dict.values()) or 1.0
        contribs = [
            {"mo_from": i, "mo_to": j, "weight": 100.0 * val / tot}
            for (i, j), val in amp2_dict.items()
        ]
        contribs.sort(key=lambda d: d["weight"], reverse=True)
        return contribs

    while i < N:
        line = lines[i]

        # Try inline style first
        matched_inline = False
        for pat in inline_headers:
            m = pat.match(line)
            if m:
                idx = int(m.group(1))
                energy = float(m.group(2))
                f = float(m.group(3))
                j = i + 1
                weights = {}  # sum fractional weights per pair
                while j < N:
                    s = lines[j]
                    if any(p.match(s) for p in inline_headers) or root_header_eV.match(s):
                        break
                    ma = arrow_re.match(s)
                    if ma:
                        a, b, val, pct = ma.groups()
                        key = (int(a), int(b))
                        v = float(val)
                        if pct == "%":
                            weights[key] = weights.get(key, 0.0) + (v / 100.0)
                        else:
                            weights[key] = weights.get(key, 0.0) + v
                    j += 1
                tot = sum(weights.values()) or 1.0
                contribs = [
                    {"mo_from": k[0], "mo_to": k[1], "weight": 100.0 * v / tot}
                    for k, v in weights.items()
                ]
                contribs.sort(key=lambda d: d["weight"], reverse=True)
                excitations.append({"idx": idx, "energy_eV": energy, "f": f, "contribs": contribs})
                i = j
                matched_inline = True
                break
        if matched_inline:
            continue

        # Block header style: Root ... eV
        mroot = root_header_eV.match(line)
        if mroot:
            idx = int(mroot.group(1))
            energy = float(mroot.group(2))
            j = i + 1
            block_lines = [line]
            while j < N and not any(p.match(lines[j]) for p in inline_headers) and not root_header_eV.match(lines[j]):
                block_lines.append(lines[j])
                j += 1
            block = "\n".join(block_lines)

            # Oscillator strength preference: Dipole → Total → f=
            f = 0.0
            m_dip = re.search(r'Dipole\s+Oscillator\s+Strength\s+([0-9]*\.?[0-9]+)', block, re.I)
            m_tot = re.search(r'Total\s+Oscillator\s+Strength\s+([0-9]*\.?[0-9]+)', block, re.I)
            if m_dip:
                f = float(m_dip.group(1))
            elif m_tot:
                f = float(m_tot.group(1))
            else:
                m_f = re.search(r'(?:f\s*=|oscillator\s*strength\s*=)\s*([0-9]*\.?[0-9]+)', block, re.I)
                if m_f:
                    f = float(m_f.group(1))

            # Collect Occ/Virt amplitudes; combine X & Y components by summing squares
            amp2 = {}
            matched_any = False
            for tm in re.finditer(occvirt_re, block):
                a, b, val, comp = tm.groups()
                key = (int(a), int(b))
                amp2[key] = amp2.get(key, 0.0) + float(val) ** 2
                matched_any = True

            if matched_any:
                contribs = finalize_from_amp2(amp2)
            else:
                # Fallback: arrow style within block
                weights = {}
                for ma in re.finditer(arrow_re, block):
                    a, b, val, pct = ma.groups()
                    key = (int(a), int(b))
                    v = float(val)
                    if pct == "%":
                        weights[key] = weights.get(key, 0.0) + (v / 100.0)
                    else:
                        weights[key] = weights.get(key, 0.0) + v
                tot = sum(weights.values()) or 1.0
                contribs = [
                    {"mo_from": k[0], "mo_to": k[1], "weight": 100.0 * v / tot}
                    for k, v in weights.items()
                ]
                contribs.sort(key=lambda d: d["weight"], reverse=True)

            excitations.append({"idx": idx, "energy_eV": energy, "f": f, "contribs": contribs})
            i = j
        else:
            i += 1

    return excitations

# ---------- HOMO/LUMO helpers ----------
def infer_homo_index(excitations):
    from_indices = []
    for ex in excitations:
        for c in ex.get("contribs", []):
            from_indices.append(c["mo_from"])
    if not from_indices:
        return None
    return int(max(from_indices))

def label_mo(mo_idx, homo_idx):
    if homo_idx is None:
        return f"MO {mo_idx}"
    if mo_idx == homo_idx:
        return "HOMO"
    if mo_idx == homo_idx + 1:
        return "LUMO"
    if mo_idx < homo_idx:
        return f"HOMO-{homo_idx - mo_idx}"
    else:
        return f"LUMO+{mo_idx - homo_idx - 1}"

def build_contrib_table(ex, homo_idx, top_n=None, min_pct=0.0):
    rows = []
    total = sum(c["weight"] for c in ex.get("contribs", [])) or 1.0
    for c in ex.get("contribs", []):
        pct = 100.0 * (c["weight"] / total)
        if pct < min_pct:
            continue
        rows.append({
            "From": label_mo(c["mo_from"], homo_idx),
            "To": label_mo(c["mo_to"], homo_idx),
            "From (MO #)": c["mo_from"],
            "To (MO #)": c["mo_to"],
            "Contribution (%)": pct,
        })
    rows.sort(key=lambda r: r["Contribution (%)"], reverse=True)
    if top_n is not None:
        rows = rows[:top_n]
    return pd.DataFrame(rows)

# ---------- Spectra ----------
def gaussian(x, mu, fwhm):
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def convolve_spectrum_eV(energies_eV, strengths, fwhm_eV=0.3, n_points=12000, pad=1.0):
    e_min = max(1e-6, float(min(energies_eV)) - pad)
    e_max = float(max(energies_eV)) + pad
    grid = np.linspace(e_min, e_max, int(n_points))
    y = np.zeros_like(grid)
    for E, f in zip(energies_eV, strengths):
        y += f * gaussian(grid, E, fwhm_eV)
    return grid, y

def to_wavelength_axis(e_grid, y_vals, nm_min=180.0, nm_max=800.0, n_points=5000):
    lam_grid = np.linspace(nm_min, nm_max, int(n_points))
    e_from_nm = nm_to_ev(lam_grid)
    y_interp = np.interp(e_from_nm, e_grid, y_vals, left=0.0, right=0.0)
    return lam_grid, y_interp

# ---------- Visible-spectrum background ----------
def wavelength_to_rgb(wl):
    """Rough mapping of 380–780 nm to RGBA for a pleasant background."""
    gamma = 0.8
    if wl < 380 or wl > 780:
        return (1, 1, 1, 0)
    if wl < 440:
        r, g, b = -(wl - 440) / (440 - 380), 0.0, 1.0
    elif wl < 490:
        r, g, b = 0.0, (wl - 440) / (490 - 440), 1.0
    elif wl < 510:
        r, g, b = 0.0, 1.0, -(wl - 510) / (510 - 490)
    elif wl < 580:
        r, g, b = (wl - 510) / (580 - 510), 1.0, 0.0
    elif wl < 645:
        r, g, b = 1.0, -(wl - 645) / (645 - 580), 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    if wl < 420:
        factor = 0.3 + 0.7 * (wl - 380) / (420 - 380)
    elif wl > 700:
        factor = 0.3 + 0.7 * (780 - wl) / (780 - 700)
    else:
        factor = 1.0
    r = (r * factor) ** gamma
    g = (g * factor) ** gamma
    b = (b * factor) ** gamma
    return (r, g, b, 0.35)

def draw_visible_background_nm(ax, x_min, x_max, y_min, y_max):
    xs = np.linspace(max(380, x_min), min(780, x_max), 400)
    if xs.size <= 1:
        return
    grad = np.zeros((2, xs.size, 4))
    for i, wl in enumerate(xs):
        grad[:, i, :] = wavelength_to_rgb(wl)
    ax.imshow(grad, extent=[xs.min(), xs.max(), y_min, y_max], aspect='auto', origin='lower')

def draw_visible_background_eV(ax, x_min, x_max, y_min, y_max):
    nm_vis = np.linspace(380, 780, 400)
    ev_vis = EV_NM / nm_vis
    grad = np.zeros((2, ev_vis.size, 4))
    for i, wl in enumerate(nm_vis):
        grad[:, i, :] = wavelength_to_rgb(wl)
    ax.imshow(grad, extent=[ev_vis.max(), ev_vis.min(), y_min, y_max], aspect='auto', origin='lower')

# ---------- Styling ----------
FANCY_CSS = """
<style>
.big-number { font-size: 2.2rem; font-weight: 800; line-height: 1.1; }
.badge { display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px; background: #eef2ff; color: #3730a3; font-weight: 600; margin-left: 0.5rem; }
.contrib-box { padding: 0.8rem 1rem; border-radius: 0.8rem; border: 1px solid #e5e7eb; background: #fafafa; }
.figure-caption { font-size: 0.9rem; color: #6b7280; margin-top: 0.3rem; }
</style>
"""

# ---------- App ----------
st.set_page_config(page_title="NWChem TDDFT Visualizer", layout="wide")
st.title("🔬 NWChem TDDFT Visualizer")
st.markdown(FANCY_CSS, unsafe_allow_html=True)

with st.sidebar:
    st.header("Settings ⚙️")
    fwhm_unit = st.radio("Broadening FWHM unit", ("eV", "nm"), index=0)
    if fwhm_unit == "eV":
        fwhm_ev = st.slider("FWHM (eV)", 0.05, 1.0, 0.30, 0.01)
        fwhm_nm = None
    else:
        fwhm_nm = st.slider("FWHM (nm)", 1, 200, 20, 1)
        fwhm_ev = None
    nm_min, nm_max = st.slider("Wavelength window (nm)", 120, 1200, (180, 800), step=1)
    top_k = st.slider("Show top N contributions", 1, 15, 8)
    min_pct = st.slider("Minimum contribution (%)", 0.0, 20.0, 1.0, 0.5)

st.write("Upload your NWChem TDDFT output file (.out/.nwo) 👇")
file = st.file_uploader("Upload file", type=["out", "nwo", "txt", "log"], accept_multiple_files=False)

demo = st.checkbox("Try with a tiny demo block (if you don't have a file yet)")
demo_text = """
  ----------------------------------------------------------------------------
  Root   5 singlet a              0.186464711 a.u.                5.0740 eV 
  ----------------------------------------------------------------------------
     Transition Moments    X  0.62622   Y -0.00029   Z -0.00047
     Dipole Oscillator Strength                    0.0487490294
     Total Oscillator Strength                     0.0487490560
     Occ.   39  a   ---  Virt.   46  a    0.13938 X
     Occ.   41  a   ---  Virt.   45  a    0.05877 X
     Occ.   42  a   ---  Virt.   45  a    0.75800 X
     Occ.   42  a   ---  Virt.   47  a   -0.15328 X
     Occ.   44  a   ---  Virt.   46  a    0.61598 X
  ----------------------------------------------------------------------------
"""

text = None
if file is not None:
    text = file.read().decode("utf-8", errors="ignore")
elif demo:
    text = demo_text

if not text:
    st.info("👆 Upload a file or enable the demo to proceed.")
    st.stop()

excitations = parse_nwchem_tddft(text)
if not excitations:
    st.error("I couldn't find TDDFT excitations in the file. Please verify the file is a NWChem TDDFT output.")
    st.stop()

# Build table of excitations
df = pd.DataFrame([{
    "State": ex["idx"],
    "Energy (eV)": ex["energy_eV"],
    "Wavelength (nm)": float(ev_to_nm(ex["energy_eV"])),
    "Osc. strength (f)": ex["f"],
    "# of contribs": len(ex.get("contribs", [])),
} for ex in excitations]).sort_values("State")

# HOMO handling
default_homo = infer_homo_index(excitations)
with st.expander("HOMO/LUMO settings", expanded=True):
    if default_homo is not None:
        st.caption(f"Guessed HOMO index (from transitions): {default_homo}")
    homo_idx = st.number_input("HOMO index (1-based) — override if needed", value=int(default_homo or 1), min_value=1, step=1)

# Summary
colA, colB, colC, colD = st.columns(4)
with colA:
    st.markdown(f"<div class='big-number'>{len(df)}<span class='badge'>states</span></div>", unsafe_allow_html=True)
with colB:
    lam_min_id = df["Wavelength (nm)"].idxmin()
    st.markdown(f"<div class='big-number'>{nice_float(df.loc[lam_min_id, 'Wavelength (nm)'])} nm<span class='badge'>shortest λ</span></div>", unsafe_allow_html=True)
with colC:
    lam_max_id = df["Wavelength (nm)"].idxmax()
    st.markdown(f"<div class='big-number'>{nice_float(df.loc[lam_max_id, 'Wavelength (nm)'])} nm<span class='badge'>longest λ</span></div>", unsafe_allow_html=True)
with colD:
    max_f_id = df["Osc. strength (f)"].idxmax()
    st.markdown(f"<div class='big-number'>{nice_float(df.loc[max_f_id, 'Osc. strength (f)'])}<span class='badge'>max f</span></div>", unsafe_allow_html=True)

st.subheader("📋 Excitations table")
st.dataframe(df, use_container_width=True, hide_index=True)

energies = df["Energy (eV)"].values
strengths = df["Osc. strength (f)"].values

# ---------- Combined spectrum plot ----------
st.subheader("📈 Spectrum")
plot_unit = st.radio("Plot axis", ("nm (wavelength)", "eV (energy)"), index=0, horizontal=True)
show_sticks = st.checkbox("Show stick spectrum", value=True, help="Toggle vertical bars for oscillator strengths.")

# Convert FWHM to eV if given in nm (approx around median λ)
if fwhm_ev is None and fwhm_nm is not None:
    lam_med = float(np.median(ev_to_nm(energies)))
    ev_per_nm = EV_NM / (lam_med ** 2)
    fwhm_ev_eff = fwhm_nm * ev_per_nm
else:
    fwhm_ev_eff = fwhm_ev if fwhm_ev is not None else 0.30

# Convolution in energy domain, then interpolate to wavelength if needed
e_grid, y_e = convolve_spectrum_eV(energies, strengths, fwhm_eV=fwhm_ev_eff)
lam_grid, y_nm = to_wavelength_axis(e_grid, y_e, nm_min=float(nm_min), nm_max=float(nm_max))

fig, ax = plt.subplots(figsize=(10, 4.8))

if plot_unit.startswith("nm"):
    ax.plot(lam_grid, y_nm, linewidth=1.8)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_xlim(float(nm_min), float(nm_max))
    y_top = max(1e-9, float(np.max(y_nm))) * 1.1
    draw_visible_background_nm(ax, float(nm_min), float(nm_max), 0, y_top)
    if show_sticks:
        lam_sticks = ev_to_nm(energies)
        scale = (y_top / max(1e-9, float(np.max(strengths)))) * 0.95
        for lam, fval in zip(lam_sticks, strengths):
            if lam >= nm_min and lam <= nm_max:
                ax.vlines(lam, 0, fval * scale, linewidth=1.2)
    ax.set_ylim(0, y_top)
else:
    ax.plot(e_grid, y_e, linewidth=1.8)
    ax.set_xlabel("Energy (eV)")
    x_min, x_max = float(np.min(e_grid)), float(np.max(e_grid))
    ax.set_xlim(x_max, x_min)  # invert axis: high E on left
    y_top = max(1e-9, float(np.max(y_e))) * 1.1
    draw_visible_background_eV(ax, x_min, x_max, 0, y_top)
    if show_sticks:
        scale = (y_top / max(1e-9, float(np.max(strengths)))) * 0.95
        for E, fval in zip(energies, strengths):
            ax.vlines(E, 0, fval * scale, linewidth=1.2)
    ax.set_ylim(0, y_top)

ax.grid(True, linestyle=":", alpha=0.5)
st.pyplot(fig, use_container_width=True)
st.markdown("<div class='figure-caption'>Gaussian-broadened spectrum with optional oscillator-strength sticks. In eV view, the x-axis is inverted (high energy on the left). A visible-spectrum color band is shown under 380–780 nm.</div>", unsafe_allow_html=True)

# ---------- Downloads ----------
csv_buf = io.StringIO()
df.to_csv(csv_buf, index=False)
st.download_button("⬇️ Download excitations CSV", data=csv_buf.getvalue(), file_name="excitations.csv", mime="text/csv")

img_combined = io.BytesIO()
fig.savefig(img_combined, format="png", dpi=200, bbox_inches="tight")
img_combined.seek(0)
st.download_button("⬇️ Download spectrum plot (PNG)", data=img_combined, file_name="spectrum_combined.png", mime="image/png")

# ---------- MO contribution explorer ----------
st.subheader("🧮 MO contribution explorer")
states = [ex["idx"] for ex in excitations]
state_labels = [f"State {ex['idx']}  (E={nice_float(ex['energy_eV'])} eV / {nice_float(ev_to_nm(ex['energy_eV']))} nm,  f={nice_float(ex['f'])})" for ex in excitations]
selected_label = st.selectbox("Pick an excitation", state_labels, index=0)
selected_idx = states[state_labels.index(selected_label)]
ex_selected = next(ex for ex in excitations if ex["idx"] == selected_idx)

contrib_df = build_contrib_table(ex_selected, homo_idx=homo_idx, top_n=top_k, min_pct=min_pct)
total_pct_shown = float(contrib_df["Contribution (%)"].sum()) if ("Contribution (%)" in contrib_df.columns and not contrib_df.empty) else 0.0

c1, c2 = st.columns([1.2, 1])
with c1:
    st.markdown("<div class='contrib-box'>", unsafe_allow_html=True)
    st.markdown(f"**State {ex_selected['idx']}**  •  **E = {nice_float(ex_selected['energy_eV'])} eV**  •  **λ = {nice_float(ev_to_nm(ex_selected['energy_eV']))} nm**  •  **f = {nice_float(ex_selected['f'])}**")
    st.dataframe(contrib_df, use_container_width=True, hide_index=True)
    st.markdown(f"Showing top {len(contrib_df)} contributions (sum = {nice_float(total_pct_shown)} %).")
    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    fig3, ax3 = plt.subplots(figsize=(6, 4.5))
    if not contrib_df.empty and "Contribution (%)" in contrib_df.columns:
        labels = [f"{r['From']} → {r['To']}" for _, r in contrib_df.iterrows()]
        ax3.barh(labels[::-1], contrib_df["Contribution (%)"][::-1].values)
        ax3.set_xlabel("Contribution (%)")
        ax3.set_ylabel("Transition (HOMO/LUMO notation)")
    st.pyplot(fig3, use_container_width=True)

with st.expander("HOMO/LUMO mapping quick guide", expanded=False):
    st.markdown("""
    - **HOMO** = Highest Occupied Molecular Orbital (index = HOMO index).
    - **LUMO** = Lowest Unoccupied Molecular Orbital (index = HOMO index + 1).
    - **HOMO-n** means n orbitals below HOMO; **LUMO+m** means m orbitals above LUMO.
    - You can override the HOMO index in *HOMO/LUMO settings* if the guess is off.
    """)

with st.expander("Bonus utilities", expanded=False):
    st.markdown("**Peak finder** – shows the strongest lines in a wavelength window.")
    w1, w2 = st.columns(2)
    with w1:
        wmin = st.number_input("Window min (nm)", value=float(nm_min), step=1.0)
    with w2:
        wmax = st.number_input("Window max (nm)", value=float(nm_max), step=1.0)
    mask = (df["Wavelength (nm)"] >= wmin) & (df["Wavelength (nm)"] <= wmax)
    st.dataframe(df.loc[mask].sort_values("Osc. strength (f)", ascending=False).head(10), use_container_width=True, hide_index=True)
    st.caption("Results are based on oscillator strengths f and do not include solvent or vibronic effects.")

st.success("Ready. Explore your spectra and contributions. 🚀")
