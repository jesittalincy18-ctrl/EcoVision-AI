"""
Download and prepare the public TrashNet dataset for EcoVision AI.

Output:
  dataset/train/<class>/       70% stratified split
  dataset/validation/<class>/  15% stratified split
  dataset/test/<class>/        15% stratified split (keep out of Teachable Machine)
  teachable_machine_upload/<class>/  train + validation images

Paper and cardboard are combined into one application class.
The original TrashNet 'trash' class is excluded from the four-class model.
"""
from pathlib import Path
from collections import defaultdict
import hashlib, random, shutil, urllib.request, zipfile

URL = "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"
ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "trashnet_dataset.zip"
EXTRACT = ROOT / "trashnet_extracted"
OUT = ROOT / "dataset"
TM_OUT = ROOT / "teachable_machine_upload"
SEED = 42
RATIOS = (0.70, 0.15, 0.15)
EXTS = {".jpg", ".jpeg", ".png"}

def download():
    if not ARCHIVE.exists():
        print("Downloading TrashNet archive (~dataset-sized download; may take a while)...")
        request = urllib.request.Request(URL, headers={"User-Agent": "EcoVisionAI-dataset-preparation/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, open(ARCHIVE, "wb") as f:
            shutil.copyfileobj(response, f)
    print(f"Archive: {ARCHIVE} ({ARCHIVE.stat().st_size:,} bytes)")

def extract():
    if not EXTRACT.exists():
        EXTRACT.mkdir(parents=True)
        with zipfile.ZipFile(ARCHIVE) as z:
            z.extractall(EXTRACT)
    candidates = [p for p in EXTRACT.rglob("plastic") if p.is_dir()]
    if not candidates:
        # Case-insensitive fallback
        candidates = [p for p in EXTRACT.rglob("*") if p.is_dir() and p.name.lower() == "plastic"]
    if not candidates:
        raise RuntimeError("Could not locate the 'plastic' class folder in the extracted archive.")
    return candidates[0].parent

def main():
    download()
    class_root = extract()
    mapping = {
        "plastic": "Plastic",
        "paper": "Paper & Cardboard",
        "cardboard": "Paper & Cardboard",
        "metal": "Metal",
        "glass": "Glass",
    }
    grouped = defaultdict(list)
    for folder in class_root.iterdir():
        if not folder.is_dir() or folder.name.lower() not in mapping:
            continue
        target = mapping[folder.name.lower()]
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in EXTS:
                grouped[target].append(p)

    expected = ["Plastic", "Paper & Cardboard", "Metal", "Glass"]
    missing = [c for c in expected if not grouped[c]]
    if missing:
        raise RuntimeError(f"Missing expected image classes: {missing}")

    # Clean only generated output folders, never the downloaded archive.
    for p in [OUT, TM_OUT]:
        if p.exists():
            shutil.rmtree(p)
    rng = random.Random(SEED)
    summary = {}
    for cls in expected:
        items = sorted(grouped[cls], key=lambda p: str(p).lower())
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * RATIOS[0])
        n_val = int(n * RATIOS[1])
        split_items = {
            "train": items[:n_train],
            "validation": items[n_train:n_train+n_val],
            "test": items[n_train+n_val:],
        }
        for split, paths in split_items.items():
            dest = OUT / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for i, original in enumerate(paths):
                # Stable, collision-resistant output filename
                digest = hashlib.sha1(str(original).encode("utf-8")).hexdigest()[:8]
                shutil.copy2(original, dest / f"{cls.lower().replace(' ','_').replace('&','and')}_{i:04d}_{digest}{original.suffix.lower()}")
        # Teachable Machine receives only non-test images. It will make its own
        # internal validation split, so the separate held-out test stays untouched.
        tm_dest = TM_OUT / cls
        tm_dest.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation"):
            for f in (OUT / split / cls).iterdir():
                shutil.copy2(f, tm_dest / f.name)
        summary[cls] = {k: len(v) for k, v in split_items.items()}

    print("\nEcoVision AI dataset preparation complete.")
    print("Random seed:", SEED)
    print("Split ratios: train 70%, validation 15%, held-out test 15%")
    print("Class counts:")
    for cls, counts in summary.items():
        print(f"  {cls:20s} train={counts['train']:4d} validation={counts['validation']:4d} test={counts['test']:4d} total={sum(counts.values()):4d}")
    print("\nUpload teachable_machine_upload/ class folders to Teachable Machine.")
    print("NEVER upload dataset/test/ to Teachable Machine. Keep it held out for final evaluation.")
    print("Excluded original class: trash. It can later be used as one OOD test source, but it is not a trained class.")

if __name__ == "__main__":
    main()
