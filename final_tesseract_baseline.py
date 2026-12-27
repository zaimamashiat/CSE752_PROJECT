
import pandas as pd
import pytesseract
import unicodedata
import re
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import jiwer

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

INPUT_FILE = "pairs.csv"
OUTPUT_FILE = "final_tesseract_predictions.csv"
METRICS_FILE = "final_tesseract_metrics.csv"

IMAGE_DIR = Path("ocr_images")

def normalize(text):
    if pd.isna(text):
        return ""

    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\u200d", "").replace("\u200c", "")
    return re.sub(r"\s+", " ", text).strip()

df = pd.read_csv(INPUT_FILE)

print("Total dataset rows:", len(df))

predictions = []
errors = []

for _, row in tqdm(df.iterrows(), total=len(df), desc="Running Tesseract"):

    image_path = IMAGE_DIR / (str(row["image_name"]) + ".png")

    prediction = ""

    try:
        if not image_path.exists():
            raise FileNotFoundError(str(image_path))

        image = Image.open(image_path).convert("RGB")

        prediction = pytesseract.image_to_string(
            image,
            lang="ben+eng",
            config="--oem 1 --psm 7"
        )

    except Exception as e:
        errors.append({
            "line_id": row["line_id"],
            "error": str(e)
        })

    predictions.append({
        "doc_id": row["doc_id"],
        "line_id": row["line_id"],
        "split": row["split"],
        "image_name": row["image_name"],
        "ground_truth": row["gt"],
        "ground_truth_normalized": normalize(row["gt"]),
        "prediction": prediction,
        "prediction_normalized": normalize(prediction),
        "empty": not normalize(prediction)
    })

result = pd.DataFrame(predictions)

result.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# Evaluate all rows, including empty OCR predictions.
metrics = []

for split in ["train", "val", "test", "overall"]:

    if split == "overall":
        subset = result
    else:
        subset = result[result["split"] == split]

    references = subset["ground_truth_normalized"].tolist()
    hypotheses = subset["prediction_normalized"].tolist()

    total = len(subset)

    exact = sum(
        ref == pred
        for ref, pred in zip(references, hypotheses)
    )

    metrics.append({
        "split": split,
        "total_lines": total,
        "nonempty_predictions": sum(bool(p) for p in hypotheses),
        "empty_predictions": sum(not p for p in hypotheses),
        "CER": jiwer.cer(references, hypotheses),
        "WER": jiwer.wer(references, hypotheses),
        "Exact_Match": exact / total if total else 0,
        "Exact_Matches": exact
    })

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    METRICS_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nFINAL TESSERACT BASELINE")
print("=" * 75)

print(metrics_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

if errors:
    pd.DataFrame(errors).to_csv(
        "tesseract_processing_errors.csv",
        index=False
    )
    print("\nProcessing errors:", len(errors))
    print("See tesseract_processing_errors.csv")
else:
    print("\nAll images processed successfully.")

print("\nSaved:", OUTPUT_FILE)
print("Saved:", METRICS_FILE)
