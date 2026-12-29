# Reliability-aware multimodal breast cancer classification (prototype)

Prototype of the framework in the AIML Team 02 abstract. It combines a mammogram patch with clinical data,
and still gives a prediction when one of them is missing.

> **The included model is trained on synthetic images**, because CBIS-DDSM and INbreast are not bundled.
> Its scores show that the pipeline works. They are not evidence of clinical accuracy and must not be
> reported as CBIS-DDSM or INbreast results.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

ResNet-50 weights (about 100 MB) download on first use.

| Command | What it does |
|---|---|
| `python train.py` | Rebuilds features, model and results. Slow on a CPU the first time; features are then cached in `artifacts/`. |
| `python -m pytest tests` | Runs the tests |

After changing `ramf/data.py`, `ramf/imaging.py` or the encoder, delete `artifacts/features_*.npz` before retraining.

## Abstract to code

| Abstract | Code |
|---|---|
| CLAHE, NLM, Richardson-Lucy | `ramf/imaging.py`: `enhance` |
| Quality assessment | `ramf/imaging.py`: `quality` |
| ResNet-50 features | `ramf/model.py`: `ImageEncoder` (pretrained, frozen) |
| MLP for clinical data | `ramf/model.py`: `FusionNet.clin` |
| Quality-Aware Gated Attention Fusion | `ramf/model.py`: `FusionNet.forward` |
| Missing modalities | masked gates, plus modality dropout in `train.py` |
| Explainable AI | `grad_cam`, `clinical_effects` |
| Uncertainty | `mc_predict` (Monte-Carlo dropout), with referral in `ramf/pipeline.py` |
| Degradation tests and baselines | `train.py`, output in `artifacts/results.json` |

Fusion weights: `g = sigmoid(gate(h_img, h_clin, availability, quality) + alpha * log(quality) + 2)`, one gate per modality,
then `concat(g_img * h_img, g_clin * h_clin)`. A missing modality is masked, so its weight is exactly 0.
The first version used a softmax gate, which averages the encodings; it scored lower and is kept as a baseline.

One change from the abstract: the order is NLM, Richardson-Lucy, CLAHE. CLAHE and deconvolution amplify noise,
so denoising goes first. NLM and Richardson-Lucy run only when noise or blur is detected.

## Use real data

Make a CSV with one row per lesion patch and run `python train.py --manifest my_data.csv`:

```
image_path,label,patient_id,age,breast_density,family_history,palpable_lump,lesion_size_mm,prior_biopsy
C:/data/p1.png,1,P_00001,,3,,,,
```

- `label`: 1 = malignant, 0 = benign. Leave unknown clinical values blank.
- Convert DICOM files to PNG or TIFF first. Splits are made by patient.
- CBIS-DDSM's CSVs give breast density, but not age, family history or most of the other fields here. Change
  `CLINICAL` in `ramf/data.py` (and the labels in `app.py`) to the fields you really have.
- Do not use the BI-RADS assessment as an input without discussing it: it is the radiologist's own suspicion
  score, so it partly gives away the answer.

## Limits

- **The gate does not yet adapt to image quality.** The mean image weight stays at about 0.50 for clean, blurred and
  noisy images (`image_weight` in `artifacts/results.json`). It adapts only when a modality is missing.
- **The proposed fusion ties with plain concatenation** (within 0.007 AUC in every condition). Do not claim it is better.
- Grad-CAM does not always highlight the lesion; check it before using a heatmap as evidence.

- ResNet-50 is frozen. Fine-tuning on real mammograms needs a GPU.
- Images are resized to 160 px for the encoder, so Grad-CAM maps are coarse (5 x 5, upsampled).
- The quality score is hand-designed and calibrated on clean training images.
