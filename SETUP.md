# EcoVision AI — setup and training guide

## 1. Prepare the public dataset
1. Install Python 3.10 or 3.11.
2. From this `source/` folder, run `python prepare_dataset.py`.
3. The script downloads the public TrashNet resized archive, combines `paper` and `cardboard` into `Paper & Cardboard`, and excludes the original `trash` class from the four-class model.
4. It creates a deterministic 70% train / 15% validation / 15% held-out test split using random seed 42.
5. Upload only the four class folders inside `teachable_machine_upload/` to Teachable Machine. Never upload `dataset/test/`; that folder is reserved for independent evaluation.
6. The original TrashNet dataset has 2,527 images across six classes. The exact four-class counts after combining paper/cardboard and excluding trash are printed by the script. See the original authors' repository and cite it in your report.

## 2. Train the model
1. Open https://teachablemachine.withgoogle.com/ and choose **Image Project → Standard image model**.
2. Create four classes with these exact names: `Plastic`, `Paper`, `Metal`, `Glass`.
3. Collect varied photographs for each class. Include different object shapes, colours, backgrounds, lighting, distances and orientations. Avoid near-duplicate frames.
4. Aim for at least 80–150 images per class if feasible. Keep a separate test set of images that are NEVER uploaded to Teachable Machine.
5. Train with the default settings initially. Record the training configuration and the date.
6. Export the model as **TensorFlow → Keras** (SavedModel export). Download and extract the complete exported folder.
7. Rename the extracted model directory to `model.savedmodel` and place it next to `app.py`. It must contain `saved_model.pb` and the `variables/` folder.
8. Keep the class order in `labels.txt` identical to Teachable Machine's label order. If the export supplies a labels file, use that exact order.

## 3. Prepare data for evaluation
Put unseen test photos in folders matching the exact class names:
```
dataset/test/Plastic/
dataset/test/Paper/
dataset/test/Metal/
dataset/test/Glass/
```
Put images that are not one of the four classes in `ood/`. Do not put training images in the test folders.

## 4. Run locally
Use Python 3.11 or a version supported by the installed TensorFlow wheel:
```
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## 5. Evaluate
```
python evaluate.py
```
This creates `results/predictions.csv`, `results/ood_predictions.csv`, `results/confusion_matrix.png`, and `results/summary.txt`. Report only results produced by your actual held-out test images.

## 6. Deploy
1. Push the complete source folder to a GitHub repository.
2. Ensure `app.py`, `requirements.txt`, `labels.txt`, and the complete `model.savedmodel/` directory are committed.
3. Open https://share.streamlit.io/ → Create app → select your repository, branch `main`, and main file `app.py`.
4. Set the Python version to the one you tested. Deploy and read the build log.
5. Test the public URL on a phone and a different browser.

## Important notes
- The app expects a Teachable Machine SavedModel signature with a 224×224 RGB input scaled to [-1, 1]. Verify this against the exact export. If your export's input size, preprocessing, or signature differs, adjust `preprocess()` and test it before reporting results.
- A four-class closed-set classifier will force unfamiliar inputs into one of its trained classes. The confidence slider is not an OOD detector.
- This repository intentionally does not include a trained model or fabricated accuracy results. You must train/export your own model and evaluate it.
