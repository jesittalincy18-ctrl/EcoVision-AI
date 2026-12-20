"""Evaluate EcoVision AI on held-out images arranged by class folder.

Expected structure:
dataset/test/plastic/*.jpg
dataset/test/paper/*.jpg
dataset/test/metal/*.jpg
dataset/test/glass/*.jpg
ood/*.jpg  # images that are not one of the trained categories

Run: python evaluate.py
"""
import os, csv
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

MODEL_DIR="model.savedmodel"; LABELS_PATH="labels.txt"
TEST_DIR="dataset/test"; OOD_DIR="ood"; OUT="results"
os.makedirs(OUT, exist_ok=True)

def load():
    model=tf.saved_model.load(MODEL_DIR); infer=model.signatures["serving_default"]
    in_name=list(infer.structured_input_signature[1].keys())[0]
    out_name=list(infer.structured_outputs.keys())[0]
    labels={}
    with open(LABELS_PATH,encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if line:
                i,n=line.split(" ",1); labels[int(i)]=n.strip()
    return infer,in_name,out_name,labels

def predict(bundle, image):
    infer, in_name, out_name, labels=bundle
    image=ImageOps.fit(image.convert("RGB"),(224,224),Image.Resampling.LANCZOS)
    x=np.expand_dims((np.asarray(image,dtype=np.float32)/127.5)-1.0,0)
    p=infer(**{in_name:tf.convert_to_tensor(x)})[out_name].numpy()[0]
    idx=int(np.argmax(p))
    return labels[idx],float(p[idx]),{labels[i]:float(p[i]) for i in range(len(p))}

def main():
    bundle=load(); labels=[bundle[3][i] for i in sorted(bundle[3])]
    y_true=[]; y_pred=[]; rows=[]
    for actual in labels:
        folder=os.path.join(TEST_DIR,actual)
        if not os.path.isdir(folder): continue
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith((".jpg",".jpeg",".png")): continue
            pred,score,probs=predict(bundle,Image.open(os.path.join(folder,fn)))
            y_true.append(actual); y_pred.append(pred)
            rows.append({"image":f"{actual}/{fn}","actual":actual,"predicted":pred,
                         "confidence":round(score,4),"correct":pred==actual})
    if not rows:
        raise SystemExit("No test images found. Add unseen images under dataset/test/<class-name>/.")
    with open(os.path.join(OUT,"predictions.csv"),"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    accuracy=float(np.mean(np.array(y_true)==np.array(y_pred)))
    cm=confusion_matrix(y_true,y_pred,labels=labels)
    fig,ax=plt.subplots(figsize=(7,6))
    ConfusionMatrixDisplay(cm,display_labels=labels).plot(ax=ax,cmap="Greens",colorbar=False,xticks_rotation=25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT,"confusion_matrix.png"),dpi=180); plt.close(fig)
    report=classification_report(y_true,y_pred,labels=labels,zero_division=0)
    with open(os.path.join(OUT,"summary.txt"),"w",encoding="utf-8") as f:
        f.write(f"held-out images: {len(rows)}\naccuracy: {accuracy:.4f}\n\n{report}\n")
    ood=[]
    if os.path.isdir(OOD_DIR):
        for fn in sorted(os.listdir(OOD_DIR)):
            if fn.lower().endswith((".jpg",".jpeg",".png")):
                pred,score,_=predict(bundle,Image.open(os.path.join(OOD_DIR,fn)))
                ood.append({"image":fn,"actual":"outside trained classes","predicted":pred,"confidence":round(score,4)})
    with open(os.path.join(OUT,"ood_predictions.csv"),"w",newline="",encoding="utf-8") as f:
        fields=["image","actual","predicted","confidence"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(ood)
    print(f"Held-out accuracy: {accuracy:.2%} ({len(rows)} images)")
    print(f"Results written to {OUT}/. OOD results are descriptive; a closed-set classifier may still be confidently wrong.")

if __name__=="__main__": main()
