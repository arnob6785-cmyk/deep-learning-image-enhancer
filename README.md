\# Image Enhancement Using SRCNN, Fine-tuned SRCNN and Residual SRCNN



\## 1. Project Overview



This project explores deep learning-based image enhancement using SRCNN, Fine-tuned SRCNN, and Residual SRCNN architectures.



The main objective is to improve image reconstruction quality by learning the mapping between supplied low-quality (LR) images and corresponding high-quality (HR) images.



The project compares four methods:

\- Provided LR Baseline

\- Basic SRCNN

\- Fine-tuned SRCNN

\- Residual SRCNN



\## 2. Dataset



\- Total HR images: 50

\- Total LR images: 50

\- Training pairs: 40

\- Validation pairs: 10

\- Image format: JPEG

\- Image color mode: RGB



The dataset was divided into training and validation sets using a fixed random seed (42).



All HR and LR image filenames were checked to ensure matching image pairs.



\## 3. Methodology



\### 3.1 Dataset Preparation



The dataset was organized into HR and LR folders.



The dataset was split into:

\- 40 training pairs

\- 10 validation pairs



The same dataset split was used for training and evaluation of all models.



\### 3.2 Provided LR Baseline



The supplied LR images were evaluated against their corresponding HR images.



The average PSNR and SSIM were calculated to establish a baseline for comparison.



Note: The supplied LR and HR images have matching dimensions. Therefore, this experiment uses the provided LR images as the baseline rather than claiming a separately generated bicubic degradation baseline.



\### 3.3 SRCNN



The SRCNN model contains three convolutional layers:



\- First layer: 3 input channels, 64 output channels, 9x9 kernel.

\- Second layer: 64 input channels, 32 output channels, 1x1 kernel.

\- Third layer: 32 input channels, 3 output channels, 5x5 kernel.



ReLU activation is used after the first two convolutional layers.



Training configuration:

\- Optimizer: Adam

\- Learning rate: 0.0001

\- Loss function: Mean Squared Error (MSE)

\- Epochs: 20

\- Patch size: 64x64

\- Batch size: 8



\### 3.4 Fine-tuned SRCNN



The best checkpoint of the basic SRCNN model was used as the initial model for further fine-tuning.



The model was trained for 30 additional epochs using the training dataset.



Fine-tuning configuration:

\- Initial model: Basic SRCNN best checkpoint

\- Optimizer: Adam

\- Learning rate: 0.0001

\- Loss function: Mean Squared Error (MSE)

\- Fine-tuning epochs: 30

\- Patch size: 64x64

\- Batch size: 8



The best checkpoint was selected based on validation loss.



The final model was saved as:

`models/srcnn\_finetuned\_best.pth`



\### 3.5 Residual SRCNN



Residual SRCNN uses the same convolutional architecture but adds the predicted residual to the input image.



The output is calculated as:



Output = Input + Residual



The final convolutional layer is initialized with zero weights and bias.



Training uses the same dataset split and training configuration as the basic SRCNN model.



\## 4. Evaluation Metrics



\### 4.1 PSNR



Peak Signal-to-Noise Ratio measures pixel-level reconstruction quality.



Higher PSNR generally indicates lower reconstruction error.



\### 4.2 SSIM



Structural Similarity Index measures similarity in image structure, luminance, and contrast.



Higher SSIM indicates greater structural similarity.



All models were evaluated using the same 10 validation images.



\## 5. Experimental Results



The following table presents the average evaluation results.



| Method | PSNR (dB) | SSIM |

|---|---:|---:|

| Provided LR Baseline | 23.1330 | 0.5927 |

| Basic SRCNN | 23.3451 | 0.5974 |

| Fine-tuned SRCNN | 23.6688 | 0.6140 |

| Residual SRCNN | 23.9269 | 0.6302 |



\### 5.1 Performance Analysis



\- Basic SRCNN improved PSNR by 0.2121 dB compared with the provided LR baseline.

\- Fine-tuned SRCNN improved PSNR by 0.3237 dB compared with basic SRCNN.

\- Residual SRCNN achieved the highest PSNR and SSIM among all evaluated methods.



\### 5.2 Best Model



Residual SRCNN achieved the best overall performance:



\- Average PSNR: 23.9269 dB

\- Average SSIM: 0.6302



Compared with the provided LR baseline:

\- PSNR improved by 0.7939 dB.

\- SSIM improved by 0.0375.



\## 6. Conclusion



This project evaluated three deep learning models for image enhancement: Basic SRCNN, Fine-tuned SRCNN, and Residual SRCNN.



The experimental results show that all three models improved the evaluation metrics compared with the provided LR baseline.



Fine-tuning improved the performance of the basic SRCNN model.



Among the evaluated models, Residual SRCNN achieved the highest average PSNR and SSIM.



These findings demonstrate the potential of fine-tuning and residual learning for improving image reconstruction quality on the selected validation dataset.



\## 7. Output Files



\### Models

\- `models/srcnn\_best.pth`

\- `models/srcnn\_finetuned\_best.pth`

\- `models/residual\_srcnn\_best.pth`



\### Evaluation Results

\- `outputs/bicubic\_metrics.json`

\- `outputs/srcnn\_metrics.json`

\- `outputs/finetuned\_srcnn\_metrics.json`

\- `outputs/residual\_srcnn\_metrics.json`

\- `outputs/final\_comparison.json`



\### Training History

\- `outputs/training\_history.json`

\- `outputs/finetuning\_history.json`

\- `outputs/residual\_training\_history.json`



\### Visual Results

\- `outputs/comparison.jpg`

\- `outputs/model\_comparison.png`

\- `outputs/visual\_comparison.png`

\- `outputs/finetuned\_srcnn/`



\### Source Code

\- `src/train\_srcnn.py`

\- `src/finetune\_srcnn.py`

\- `src/train\_residual\_srcnn.py`

\- `src/evaluate\_srcnn.py`

\- `src/evaluate\_finetuned\_srcnn.py`

\- `src/evaluate\_residual\_srcnn.py`

\- `src/compare\_models.py`



\## 8. Technologies Used



\- Python

\- PyTorch

\- NumPy

\- Pillow

\- Matplotlib



\## 9. Limitations



\- The dataset contains only 50 image pairs.

\- Evaluation uses 10 validation images.

\- Training was performed on CPU.

\- The supplied LR and HR images have matching dimensions.

\- The reported baseline is the supplied LR baseline, not a separately generated bicubic baseline.

\- Results may vary with different datasets, random seeds, and training configurations.

