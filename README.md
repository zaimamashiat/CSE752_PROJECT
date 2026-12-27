
# Bangla OCR Evaluation

A Tesseract-based OCR baseline for printed Bangla text recognition.

## Dataset
- Source: [Bangla OCR Dataset](https://huggingface.co/datasets/arobin79/bangla-ocr-validation_data_printed)
- Total samples: 1,314 line images
- Train: 956
- Validation: 179
- Test: 179

## OCR Configuration
- Engine: Tesseract 5.5.3
- Language: Bengali + English (`ben+eng`)
- OEM: 1
- PSM: 7
- Input: Original images without additional preprocessing

## Results

| Split | CER | WER | Exact Match |
|---|---:|---:|---:|
| Train | 21.45% | 39.76% | 8.79% |
| Validation | 14.99% | 24.55% | 20.67% |
| Test | 16.64% | 26.65% | 23.46% |
| Overall | 19.62% | 35.28% | 12.40% |

## Evaluation Metrics
- Character Error Rate (CER)
- Word Error Rate (WER)
- Exact Match

## Run

Install dependencies:

```bash
pip install pandas pillow tqdm jiwer pytesseract
