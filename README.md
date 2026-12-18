# Agreement-Aware Ordinal Learning for Diabetic Retinopathy Grading

[![Conference](https://img.shields.io/badge/CVR%202026-Accepted-success)]()
[![Dataset](https://img.shields.io/badge/Dataset-APTOS%202019-blue)](https://www.kaggle.com/c/aptos2019-blindness-detection)
[![Test QWK](https://img.shields.io/badge/Test%20QWK-0.9134-brightgreen)]()
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-82%25-informational)]()

Official implementation and interactive clinical triage web application for **"Agreement-Aware Ordinal Learning for Diabetic Retinopathy Grading"**, accepted at **Computer Vision & Robotics (CVR) 2026**.

This framework pairs a two-stage **Swin-Base Transformer** (`224×224 → 384×384`) trained with **Focal CORAL ordinal regression loss** with **Grad-CAM++**, **SHAP** explainability, and a **Gemini-powered chatbot** for interactive screening support.

## Dataset
This work uses the **[APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection)** dataset, consisting of **3,662** high-resolution retinal fundus images graded across 5 Diabetic Retinopathy severity levels:
* `0`: No DR
* `1`: Mild
* `2`: Moderate
* `3`: Severe
* `4`: Proliferative DR

The dataset is partitioned using a stratified **70 / 10 / 20** split (**2,563** Train / **366** Validation / **733** Test).

## Highlights
* **Ordinal-Aware Grading:** Reformulates the 5-stage ICDR classification task into 4 rank-consistent binary sub-tasks using Focal CORAL loss (γ = 2.0), confining misclassifications primarily to adjacent severity grades.
* **Two-Stage Progressive Training:** Initial training at `224×224` (`swin_base_patch4_window7_224`, 10 epochs, LR `3e-5`) followed by high-resolution fine-tuning at `384×384` (`window12_384`, 8 epochs, LR `1e-5`) using AdamW (weight decay `0.01`) and Automatic Mixed Precision (AMP) on an NVIDIA Tesla P100.
* **Preprocessing & Imbalance Handling:** Border cropping, modified Ben Graham enhancement (σ = 10), CLAHE on the L-channel (LAB color space), Albumentations pipeline, and class oversampling (Mild ×4, Severe ×5, Proliferative ×3).

## Quantitative Results (Test Set, n = 733)

| Class | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| No DR | 1.00 | 0.97 | 0.98 | 361 |
| Mild | 0.56 | 0.65 | 0.60 | 74 |
| Moderate | 0.79 | 0.71 | 0.75 | 200 |
| Severe | 0.36 | 0.59 | 0.45 | 39 |
| Proliferative | 0.68 | 0.58 | 0.62 | 59 |
| **Accuracy** | — | — | **0.82** | **733** |
| **Weighted Avg** | **0.84** | **0.82** | **0.82** | **733** |

* **Final Test QWK:** `0.9134`

## Visualizations

### Training History
![Training History](training%20history.jpg)

### Confusion Matrix (Test Set)
![Confusion Matrix](confusion_matrix_page-0001.jpg)

### Grad-CAM++ Spatial Attention Maps
![Grad-CAM++](xai_gradcam_page-0001.jpg)

### SHAP Explanations
![SHAP Explanations](xai_shap_page-0001.jpg)

### Failure Case Analysis
![Failure Cases](xai_failures_page-0001.jpg)

## Interactive Screening App Preview
![DR Screening Chatbot](chatbot%20photo.png)

## Quick Start
1. Clone the repository:
   ```bash
   git clone [https://github.com/Adibshaikh2209/diabetic-retinopathy-ordinal-xai.git](https://github.com/Adibshaikh2209/diabetic-retinopathy-ordinal-xai.git)
   cd diabetic-retinopathy-ordinal-xai

```

2. Install dependencies:
```bash
pip install -r requirements_dr.txt

```


3. *(Optional)* Set your Gemini API key for live conversational follow-ups (otherwise the app falls back cleanly to offline reporting):
```bash
set GEMINI_API_KEY=your_api_key_here

```


4. Place the trained model weights (`dr_model.pkl`) in the project directory and run the app:
```bash
python app_DR2v2_.py

```



## Repository Contents

* `app_DR2v2_.py` — Main Gradio DR screening & explainable AI chatbot application
* `acc-82-qwk-0.9134.ipynb` — Training, evaluation, and XAI notebook
* `requirements_dr.txt` — Python dependencies
* `chatbot photo.png` — UI preview screenshot

## Citation

If you find this work helpful, please cite our CVR 2026 paper:

```bibtex
@inproceedings{shaikh2026agreement,
  title     = {Agreement-Aware Ordinal Learning for Diabetic Retinopathy Grading},
  author    = {Shaikh, Mohamed Adib and PVN, Prashant},
  booktitle = {Proceedings of Computer Vision and Robotics (CVR 2026)},
  year      = {2026}
}

```
