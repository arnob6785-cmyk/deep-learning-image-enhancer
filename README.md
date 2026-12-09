# Image Enhancement Using SRCNN and Residual SRCNN

## Project Overview

This project explores deep learning-based image enhancement using SRCNN and Residual SRCNN architectures.

The objective is to improve image quality by learning the mapping between supplied low-quality (LR) images and corresponding high-quality (HR) images.

## Dataset

- Total HR images: 50
- Total LR images: 50
- Training pairs: 40
- Validation pairs: 10
- Image format: JPEG
- Image color mode: RGB

The dataset was divided into training and validation sets using a fixed random seed (42).

## Methodology

### 1. Dataset Preparation

The HR and LR image filenames were checked to ensure matching pairs.

The dataset was split into:
- 40 training pairs
- 10 validation pairs

### 2. Provided LR Baseline

The supplied LR images were evaluated against their corresponding HR images.

The average PSNR and SSIM were calculated.

Note: The supplied LR and HR images had matching dimensions. Therefore, this experiment uses the provided LR images as the baseline rather than claiming a separately generated bicubic degradation baseline.

### 3. SRCNN

The SRCNN model contains three convolutional layers:

- First layer: 3 input channels, 64 output channels, 9x9 kernel.
- Second layer: 64 input channels, 32 output channels, 1x1 kernel.
- Third layer: 32 input channels, 3 output channels, 5x5 kernel.

ReLU activation is used after the first two convolutional layers.

Training configuration:
- Optimizer: Adam
- Learning rate: 0.0001
- Loss function: Mean Squared Error (MSE)
- Epochs: 20
- Patch size: 64x64
- Batch size: 8

### 4. Residual SRCNN

Residual SRCNN uses the same convolutional architecture but adds the predicted residual to the input image.

The output is calculated as:

Output = Input + Residual

The final convolutional layer is initialized with zero weights and bias.

Training uses the same dataset split and configuration as SRCNN.

## Evaluation Metrics

### PSNR

Peak Signal-to-Noise Ratio measures pixel-level reconstruction quality.

Higher PSNR generally indicates lower reconstruction error.

### SSIM

Structural Similarity Index measures similarity in image structure, luminance, and contrast.

Higher SSIM indicates greater structural similarity.

## Experimental Results

Evaluation was performed on 10 validation images.

| Method | PSNR (dB) | SSIM |
|---|---:|---:|
| Provided LR Baseline | 23.1330 | 0.5927 |
| SRCNN | 23.3451 | 0.5974 |
| Residual SRCNN | 23.9269 | 0.6302 |

## Conclusion

Among the three evaluated methods, Residual SRCNN achieved the highest average PSNR and SSIM.

Compared with the provided LR baseline:
- PSNR improved by 0.7939 dB.
- SSIM improved by 0.0375.

The results indicate that residual learning improved image reconstruction quality on the selected validation set.

## Output Files

- models/srcnn_best.pth
- models/residual_srcnn_best.pth
- outputs/bicubic_metrics.json
- outputs/srcnn_metrics.json
- outputs/residual_srcnn_metrics.json
- outputs/final_comparison.json
- outputs/model_comparison.png
- outputs/visual_comparison.png
- outputs/training_history.json
- outputs/residual_training_history.json

## Technologies Used

- Python
- PyTorch
- NumPy
- Pillow
- Matplotlib (not required by the current comparison script)

## Limitations

- The dataset contains only 50 image pairs.
- Evaluation uses 10 validation images.
- Training was performed on CPU.
- The supplied LR and HR images have matching dimensions.
- The reported baseline is the supplied LR baseline, not a separately generated bicubic baseline.