# Results already recorded in the supplied notebook

These values are copied from the executed output of `Cse445_Evaluation.ipynb`. They are reference results, not a substitute for rerunning the scripts on the same data and checkpoints.

## Existing 50 images

| Method | Average PSNR (dB) | Average SSIM |
|---|---:|---:|
| Bicubic | 28.0079 | 0.8421 |
| Basic SRCNN | 24.4948 | 0.7508 |
| Fine-tuned SRCNN | 25.8316 | 0.7840 |
| Residual SRCNN | 28.4951 | 0.8573 |

## New independent 10 images

| Method | Average PSNR (dB) | Average SSIM |
|---|---:|---:|
| Bicubic | 25.8334 | 0.7811 |
| Basic SRCNN | 23.4407 | 0.6820 |
| Fine-tuned SRCNN | 24.3758 | 0.7169 |
| Residual SRCNN | 26.2087 | 0.8038 |

## Brief analysis

Residual SRCNN achieved the highest average PSNR and SSIM in both recorded evaluations. On the existing 50-image set, it exceeded Bicubic by 0.4872 dB PSNR and 0.0152 SSIM. On the new 10-image set, it exceeded Bicubic by 0.3753 dB PSNR and 0.0227 SSIM.

Basic SRCNN and Fine-tuned SRCNN scored below Bicubic in these recorded evaluations. Therefore, the results support the conclusion that the Residual SRCNN variant was the strongest of the four tested methods in these experiments; they do not support claiming that every SRCNN variant outperformed Bicubic.
