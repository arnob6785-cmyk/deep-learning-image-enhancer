# Evaluation and Analysis — CSE 445

This folder contains the code for the **Evaluation and Analysis** part of the project.

## Tasks covered

1. Calculate PSNR and SSIM.
2. Compare Bicubic, Basic SRCNN, Fine-tuned SRCNN, and Residual SRCNN.
3. Generate metric graphs and side-by-side visual results.
4. Generate an evaluation report in Markdown.

## Project structure

```text
Evaluation_Analysis/
├── scripts/
│   ├── evaluate.py
│   ├── create_graphs.py
│   ├── create_visual_results.py
│   └── generate_report.py
├── requirements.txt
└── README.md
```

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU evaluation, install the PyTorch build that matches your CUDA environment from the official PyTorch installation page. CPU evaluation is also supported.

## 2. Required model files

Put the trained model weights in one folder, for example `models/`:

- `srcnn_model.pth`
- `srcnn_model_finetuned.pth`
- `residual_srcnn.pth`

These are the exact checkpoint filenames and model architectures used in the supplied notebook.

## 3. Dataset structure

Put high-resolution ground-truth images in a folder, for example:

```text
data/
└── High_res/
    ├── image_001.jpg
    ├── image_002.jpg
    └── ...
```

The evaluation script creates a synthetic low-resolution image by downsampling each HR image by 2x using Bicubic interpolation, then upscales it back to the original size. This makes a consistent Bicubic baseline and SRCNN input.

## 4. Run evaluation (PSNR, SSIM, method comparison)

```bash
python scripts/evaluate.py \
  --hr_dir data/High_res \
  --weights_dir models \
  --output_dir results/existing_50
```

For another test set:

```bash
python scripts/evaluate.py \
  --hr_dir data/New_Test/HR \
  --weights_dir models \
  --output_dir results/new_10
```

Optional: use `--scale 4` for 4x downsampling. Use the same scale when comparing methods and datasets.

Outputs:
- `individual_results.csv` — PSNR and SSIM for each image and method.
- `average_results.csv` — average PSNR and SSIM for each method.
- `Bicubic/`, `Basic_SRCNN/`, `Fine-tuned_SRCNN/`, `Residual_SRCNN/` — generated prediction images.

## 5. Create graphs

```bash
python scripts/create_graphs.py \
  --results results/existing_50/average_results.csv results/new_10/average_results.csv \
  --labels "Existing 50 Images" "New 10 Images" \
  --output_dir results/graphs
```

Outputs: `PSNR_comparison.png`, `SSIM_comparison.png`, and `combined_comparison.csv`.

If only one dataset is evaluated, pass only its CSV and one label.

## 6. Create visual comparison images

```bash
python scripts/create_visual_results.py \
  --hr_dir data/High_res \
  --prediction_dir results/existing_50 \
  --output_dir results/visual_results \
  --samples 5
```

Each output compares Original HR, Bicubic, Basic SRCNN, Fine-tuned SRCNN, and Residual SRCNN.

## 7. Generate the evaluation report

```bash
python scripts/generate_report.py \
  --results results/existing_50/average_results.csv results/new_10/average_results.csv \
  --labels "Existing 50 Images" "New 10 Images" \
  --output results/evaluation_report.md
```

The report is generated from the CSV files, so it reflects the results from the actual run.

## Important notes

- The scripts evaluate the trained checkpoints; they do not train the SRCNN models.
- The checkpoint architecture must match the notebook architecture.
- The HR image is the ground truth. Bicubic and SRCNN predictions are compared against it.
- PSNR is reported in dB. SSIM is a unitless value, normally between 0 and 1.
- The notebook's independent 10-image values were already calculated in that notebook. To reproduce them from scratch, run `evaluate.py` on the same 10 HR images with the same three checkpoint files and 2x scale.
