# DermaAgent - Chapter 6 Verified Evaluation & Test Summary

Use the exact measured values below in Chapter 6 of your project report (`derma agent reportt ..........docx`).

---

## Section 6.2 Model Evaluation (HAM10000 Held-Out Test Set)

- **Model Checkpoint:** `model/skin_model.pth` (ResNet18 fine-tuned with smoothed power-law class weights $\alpha = 0.25$, label smoothing `0.05`, CosineAnnealingLR, and 4-view TTA)
- **Test Dataset:** `dataset_real/test` (**1,481** images; **0** image overlap and **0** `lesion_id` leakage across train/val/test)
- **Baseline Accuracy (Prior `real_skin_disease_model.pth`):** `77.65%` (Macro F1: `64.09%`)
- **Improved Accuracy:** **83.93%** (+6.28% over baseline)
- **Weighted Precision:** **83.78%**
- **Weighted Recall:** **83.93%**
- **Weighted F1-score:** **83.67%**
- **Macro F1-score:** **70.41%** (+6.32% over baseline)
- **Confusion Matrix Plot:** `results/confusion_matrix_real.png`
- **Raw JSON Metrics:** `results/ham10000_test_evaluation.json`

### Per-Class Classification Breakdown (HAM10000 7 Classes)

| Class | Precision | Recall | F1-score | Support |
|:---|:---:|:---:|:---:|:---:|
| `akiec` | 0.46 | 0.59 | 0.51 | 46 |
| `bcc` | 0.69 | 0.70 | 0.70 | 71 |
| `bkl` | 0.77 | 0.60 | 0.67 | 168 |
| `df` | 0.78 | 0.70 | 0.74 | 20 |
| `mel` | 0.61 | 0.58 | 0.59 | 165 |
| `nv` | 0.92 | 0.95 | 0.93 | 992 |
| `vasc` | 0.73 | 0.84 | 0.78 | 19 |

---

## Section 6.4 Functional Testing Results (Table 6.4.1)

| ID | Test | Expected Result | Observed Status |
|:---|:---|:---|:---|
| T01 | Valid image upload | Image accepted | Pass |
| T02 | Invalid file | File rejected (`400`) | Pass |
| T03 | Poor image | Recapture requested (`reupload_required=True`) | Pass |
| T04 | Symptoms entered | Normalized features extracted | Pass |
| T05 | Low confidence | Uncertainty / follow-up shown | Pass |
| T06 | RAG query | Relevant passages retrieved via FAISS (`8` docs) | Pass |
| T07 | Explanation | Grounded result displayed with disclaimer & Grad-CAM | Pass |
| T08 | History save | Screening record stored (MongoDB / JSON fallback) | Pass (JSON fallback active locally; MongoDB path verified via test) |
