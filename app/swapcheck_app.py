"""SwapCheck demo app (Streamlit).

    streamlit run app/swapcheck_app.py --server.maxUploadSize 1024

Upload a reference (large) model, one or more candidate (small) models, and validation images with label masks.
The real SwapCheck audit runs in a separate process; the page then shows each candidate's verdict and report.
"""
import json, sys, time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core

VERDICT_COLOUR = {"SWAP": "#1B7F4B", "DON'T SWAP": "#C0392B", "NOT ENOUGH EVIDENCE": "#6B7280"}
st.set_page_config(page_title="SwapCheck", page_icon="🔍", layout="wide")


def badge(verdict):
    c = VERDICT_COLOUR.get(verdict, "#444")
    return (f'<span style="background:{c};color:white;padding:3px 12px;border-radius:12px;font-weight:600;'
            f'font-size:0.95em">{verdict}</span>')


st.title("SwapCheck")
st.caption("Can a smaller segmentation model replace the large one? SwapCheck checks whether it recognises objects "
           "for the same reasons, on your own images, and explains every verdict.")

with st.sidebar:
    st.header("Settings")
    settings = {
        "n_images": st.slider("Images to audit", 20, 200, 80, 10, help="More images: tighter confidence intervals, longer run."),
        "acc_margin": st.number_input("Max accuracy drop (mIoU points)", 0.5, 10.0, 2.0, 0.5),
        "agreement": st.number_input("Min pixel agreement (%)", 80.0, 100.0, 95.0, 0.5),
        "delta": st.number_input("Shortcut flag line δ (confidence drop)", 0.01, 0.20, 0.03, 0.01),
        "min_regions": st.number_input("Min objects per pattern", 5, 50, 15, 1),
        "K": st.number_input("Patterns to discover (K)", 8, 48, 24, 4),
    }
    st.divider()
    st.markdown("**How it decides**\n\n1. Accuracy and pixel agreement vs the reference\n"
                "2. ShortcutFinder discovers look-alike patterns next to objects\n"
                "3. Each pattern is erased: does the candidate lose more confidence than the reference?\n\n"
                "Any failed check ⇒ **DON'T SWAP**. A sham alarm ⇒ **NOT ENOUGH EVIDENCE**.")
    runs = core.previous_runs()
    if runs:
        st.divider()
        pick = st.selectbox("Open a previous run", ["—"] + [f"{p.parent.name} {p.name}" for p in runs])
        if pick != "—":
            st.session_state["result"] = str(runs[[f"{p.parent.name} {p.name}" for p in runs].index(pick)] / "out")

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("1 · Reference (large) model")
    ref_up = st.file_uploader("Model folder as .zip", type="zip", key="ref")
with c2:
    st.subheader("2 · Candidate (small) models")
    cand_ups = st.file_uploader("One or more models as .zip", type="zip", accept_multiple_files=True, key="cands")
    recipes = {f.name: st.selectbox(f"Compression to apply · {f.name}", list(core.RECIPES), key="r_" + f.name)
               for f in cand_ups or []}
with c3:
    st.subheader("3 · Your validation images")
    data_up = st.file_uploader("Dataset as .zip (images/ + labels/)", type="zip", key="data")

ready = ref_up is not None and bool(cand_ups) and data_up is not None
if st.button("Run SwapCheck", type="primary", disabled=not ready, use_container_width=True):
    with st.status("Preparing the audit…", expanded=True) as status:
        try:
            run_dir = core.prepare_run(ref_up, [(f.name, f, recipes[f.name]) for f in cand_ups], data_up, settings, log=st.write)
            status.update(label="Running SwapCheck…")
            box, lines, t0 = st.empty(), [], time.time()
            def show(line):
                lines.append(line)
                box.code("\n".join(lines[-14:]) + f"\n\n[{(time.time() - t0) / 60:.1f} min]", language="text")
            out = core.run_audit(run_dir, on_line=show)
            status.update(label=f"Done in {(time.time() - t0) / 60:.1f} min", state="complete", expanded=False)
            st.session_state["result"] = str(out)
        except Exception as e:
            status.update(label="The audit could not run", state="error")
            st.error(str(e))

out = st.session_state.get("result")
if out and (Path(out) / "decision_record.json").exists():
    out = Path(out)
    rec = json.loads((out / "decision_record.json").read_text())
    st.divider()
    st.header("Verdicts")
    best = rec.get("recommendation", {}).get("smallest_swap")
    st.markdown(f"**Recommended:** `{best}`, the smallest candidate that passed every check." if best
                else "**No candidate passed every check.** Keep the reference model.")
    for c in rec["candidates"]:
        s1 = c["stage1"]
        size = c.get("savings_vs_reference", {}).get("size_ratio")
        names = {int(k): v for k, v in rec.get("class_names", {}).items()}
        flagged = [p for p in c.get("patterns", []) if p.get("flagged")]
        if flagged:
            p = flagged[0]
            reason = (f"shortcut found: recognises {names.get(p['cls'], 'objects')} partly by {p['label']} "
                      f"(loses {100 * p['est']:.1f} points more confidence than the reference when they are erased)")
        elif c.get("reasons"):
            reason = c["reasons"][0]
        else:
            reason = "passed every check: same behaviour as the reference, no shortcut found"
        st.markdown(f'{badge(c["verdict"])} &nbsp; **{c["id"]}** · accuracy {s1["miou_gap"]:+.2f} mIoU · '
                    f'agreement {100 * (1 - s1["disagreement"]):.1f} %' + (f' · size ×{size:.2f} of the reference' if size else "")
                    + f'<br><span style="color:#555;font-size:0.92em">{reason}</span>', unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    d1.download_button("Download full report (PDF)", (out / "swapcheck_report.pdf").read_bytes(), "swapcheck_report.pdf",
                       use_container_width=True)
    d2.download_button("Download decision record (JSON)", (out / "decision_record.json").read_bytes(),
                       "decision_record.json", use_container_width=True)
    tabs = st.tabs(["Summary"] + [c["id"] for c in rec["candidates"]])
    with tabs[0]:
        st.image(str(out / "summary.png"), use_column_width=True)
    for t, c in zip(tabs[1:], rec["candidates"]):
        with t:
            st.markdown(badge(c["verdict"]), unsafe_allow_html=True)
            st.image(str(out / f"candidate_{c['id']}.png"), use_column_width=True)
