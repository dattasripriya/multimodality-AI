"""Streamlit demo:  streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from ramf import imaging as im
from ramf.data import CLINICAL, make_case, to_patch
from ramf.model import overlay
from ramf.pipeline import Pipeline

ART = Path(__file__).parent / "artifacts"
LABELS = {"age": "Age (years)", "breast_density": "Breast density (1–4)", "family_history": "Family history",
          "palpable_lump": "Palpable lump", "lesion_size_mm": "Lesion size (mm)", "prior_biopsy": "Prior biopsy"}
MODELS = {"proposed": "Proposed (quality-aware gate)", "softmax": "Softmax gate, with quality", "gated": "Softmax gate, no quality", "concat": "Concatenation",
          "image": "Image only", "clinical": "Clinical only", "proposed_no_enhancement": "Proposed, no enhancement"}

st.set_page_config(page_title="Reliability-aware breast cancer classification", layout="wide")


@st.cache_resource(show_spinner="Loading ResNet-50 and the fusion model…")
def pipeline(stamp):
    return Pipeline(ART / "model.pt")


if not (ART / "model.pt").exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()
pipe = pipeline((ART / "model.pt").stat().st_mtime)

st.title("Reliability-aware breast cancer classification")
st.caption("Research prototype. Not a medical device; do not use it for diagnosis."
           + (" **This model was trained on synthetic images, so its output on a real mammogram is meaningless.**"
              if pipe.source == "synthetic" else f" Trained on {pipe.source}."))
tab_case, tab_results, tab_method = st.tabs(["Analyse a case", "Robustness results", "How it works"])

with st.sidebar:
    st.header("Mammogram")
    has_img = st.toggle("Image available", True, key="has_img")
    source = st.radio("Source", ["Synthetic case", "Upload"], horizontal=True, disabled=not has_img)
    case_id = st.number_input("Synthetic case number", 0, 239, 3, key="case",
                              help="These cases come from the test set; the model never trained on them.")
    base, clin0, label = make_case(30_000 + int(case_id))
    if source == "Upload":
        label = None
        up = st.file_uploader("Mammogram patch (PNG, JPG, TIFF)", ["png", "jpg", "jpeg", "tif", "tiff"])
        base = to_patch(np.array(Image.open(up))) if up else None
    st.subheader("Simulate degradation")
    blur = st.slider("Blur (σ, pixels)", 0.0, 5.0, 0.0, 0.5, key="blur", disabled=not has_img)
    noise = st.slider("Noise (std)", 0.0, 0.30, 0.0, 0.01, key="noise", disabled=not has_img)
    contrast = st.slider("Contrast kept", 0.1, 1.0, 1.0, 0.05, key="contrast", disabled=not has_img)

    st.header("Clinical record")
    has_clin = st.toggle("Clinical data available", True, key="has_clin")
    known = st.multiselect("Known fields", CLINICAL, CLINICAL, format_func=LABELS.get, key="known", disabled=not has_clin)
    clin = np.full(len(CLINICAL), np.nan, np.float32)
    for i, f in enumerate(CLINICAL):
        if not has_clin or f not in known:
            continue
        k, v = f"{f}_{case_id}", int(clin0[i])
        if f in ("family_history", "palpable_lump", "prior_biopsy"):
            clin[i] = st.checkbox(LABELS[f], bool(v), key=k)
        else:
            lo, hi = {"age": (25, 90), "breast_density": (1, 4), "lesion_size_mm": (3, 60)}[f]
            clin[i] = st.number_input(LABELS[f], lo, hi, v, key=k)

with tab_case:
    img = im.corrupt(base, blur, noise, contrast) if has_img and base is not None else None
    if has_img and base is None:
        st.info("Upload an image in the sidebar, or switch the image off to use clinical data alone.")
    r = pipe(img, clin)

    if "prob" not in r:
        st.warning(f"**{r['decision']}.** {r['reason']} Turn on the image or the clinical record in the sidebar.")
    else:
        a, b, c = st.columns(3, gap="large")
        with a:
            st.subheader(r["decision"])
            st.write(r["reason"])
            if label is not None:
                st.caption(f"True label of this synthetic case: {'malignant' if label else 'benign'}")
        with b:
            st.metric("Probability of malignancy", f"{r['prob']:.0%}", f"± {r['std']:.0%} (1 std)", delta_color="off", delta_arrow="off")
            st.progress(r["prob"])
            st.caption(f"Decision threshold {pipe.threshold:.0%}. The spread comes from 40 Monte-Carlo dropout passes.")
        with c:
            st.markdown("**How much each input counts**")
            st.progress(r["w_img"], f"Image: {r['w_img']:.0%}")
            st.progress(r["w_clin"], f"Clinical: {r['w_clin']:.0%}")

        st.divider()
        if img is not None:
            cols = st.columns(3)
            cols[0].image(img, "Image as received", width="stretch", clamp=True)
            cols[1].image(r["enhanced"], "Enhanced: " + " → ".join(r["steps"]), width="stretch", clamp=True)
            cols[2].image(overlay(r["enhanced"], r["cam"]), "Grad-CAM: regions that raise the malignancy score", width="stretch", clamp=True)
        q_col, e_col = st.columns(2, gap="large")
        with q_col:
            st.markdown("**Input reliability**")
            if r["quality"]:
                for k, name in (("overall", "Overall image quality"), ("sharpness", "Sharpness"), ("noise", "Freedom from noise"), ("contrast", "Contrast")):
                    st.progress(r["quality"][k], f"{name}: {r['quality'][k]:.0%}")
            else:
                st.write("The image is missing, so its weight is 0.")
            st.progress(float(np.isfinite(clin).mean()), f"Clinical completeness: {np.isfinite(clin).mean():.0%}")
        with e_col:
            st.markdown("**Effect of each clinical field**")
            if r["effects"]:
                s = pd.Series({LABELS[k]: v * 100 for k, v in r["effects"].items()}, name="Change in probability (points)")
                st.bar_chart(s, horizontal=True, color="#0F6E78", height=260, sort=False)
                st.caption("Change in malignancy probability from knowing the field, compared with leaving it blank.")
            else:
                st.write("No clinical data was provided.")

with tab_results:
    f = ART / "results.json"
    if not f.exists():
        st.info("Run `python train.py` to produce the results.")
    else:
        res = json.loads(f.read_text())
        st.subheader("Performance under degraded and missing inputs")
        st.caption(f"{res['n_test']} test cases; mean ± std over {res['seeds']} training seeds. Data: {res['source']}."
                   + (" These numbers show that the pipeline works. They are not evidence of clinical accuracy." if res["source"] == "synthetic" else ""))
        metric = st.radio("Metric", ["auc", "balanced_accuracy"], horizontal=True,
                          format_func={"auc": "ROC AUC", "balanced_accuracy": "Balanced accuracy"}.get)
        conds = list(res["auc"]["proposed"])
        st.dataframe(pd.DataFrame({MODELS[m]: {c: "{:.3f} ± {:.3f}".format(*v[c]) if c in v else "no input" for c in conds}
                                   for m, v in res[metric].items()}).loc[conds], width="stretch")
        st.subheader("Weight the proposed model gives the image")
        st.bar_chart(pd.Series(res["image_weight"], name="Mean image weight"), horizontal=True, color="#0F6E78", sort=False)
        st.caption("The rest goes to the clinical record. If the bars barely change between clean and degraded images, the gate is not yet adapting to image quality.")

with tab_method:
    st.markdown("""
1. **Score quality.** Sharpness, noise and contrast are measured on the image as received and combined into one 0–1 score. Clinical reliability is the share of fields filled in.
2. **Enhance.** Non-Local Means runs if the image is noisy, Richardson–Lucy if it is blurred, then CLAHE. Denoising goes first because the other two steps amplify noise.
3. **Encode.** A frozen, ImageNet-pretrained ResNet-50 encodes the image. An MLP encodes the clinical fields and which ones are missing.
4. **Fuse.** Each encoding passes through its own 0–1 gate, driven by content, quality and availability. A missing input gets a weight of exactly 0. The app shows the two gates as relative shares.
5. **Explain and check.** Grad-CAM highlights image regions, field occlusion shows clinical effects, and Monte-Carlo dropout estimates uncertainty. Uncertain cases are referred to a radiologist.
""")
