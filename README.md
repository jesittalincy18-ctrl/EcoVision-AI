# EcoVision AI — AI and Cloud Applications Final Project

**Project title:** EcoVision AI: An Intelligent Waste Material Classification and Recycling Guidance Web Application

A solo project using Google Teachable Machine, TensorFlow SavedModel, Python, Streamlit, GitHub and Streamlit Community Cloud.

## Features
- Upload image or camera capture
- Four-class material prediction: plastic, paper, metal, glass
- Class-score chart and adjustable display threshold
- General recycling guidance for the predicted material
- Temporary session history and CSV export
- Evaluation script for unseen test images and out-of-distribution examples

## Dataset preparation
Run `python prepare_dataset.py` to download and organize TrashNet into four classes. Paper and cardboard are combined as `Paper & Cardboard`; the original `trash` class is excluded from training. The script creates train/validation/test folders and a `teachable_machine_upload/` directory. Upload only the latter to Teachable Machine; preserve `dataset/test/` for final independent evaluation.

Original dataset: [Gary Thung and Mindy Yang — TrashNet](https://github.com/garythung/trashnet). Cite the original dataset in your report and check the source repository's terms before redistributing its images.

## Quick start
Read [SETUP.md](SETUP.md) before running. The trained model is deliberately not included: train it in Teachable Machine and place the extracted folder at `model.savedmodel/`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Evaluation
```bash
python evaluate.py
```
The evaluation script expects held-out images in `dataset/test/<class-name>/`. It writes predictions, a confusion matrix and a summary under `results/`.

## Important limitations
The model is a closed-set classifier. It can force an unrelated image into one of its four classes. Confidence is not proof of correctness, and the threshold is not calibrated. The app provides general sorting advice only; local recycling rules take precedence. It must not be used for automated waste-facility control or safety-critical decisions.

## Before submission
- [ ] Train and export the actual model.
- [ ] Verify class order and preprocessing.
- [ ] Add varied held-out test photographs.
- [ ] Run `python evaluate.py` and insert real metrics into the report.
- [ ] Test the local app and public deployment.
- [ ] Replace all bracketed placeholders in the report and slides.
