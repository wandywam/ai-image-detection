# AI-Generated Image Detection Using Convolutional Neural Networks

CECS 456: Machine Learning  
CSULB 2026

This project investigates the effectiveness and robustness of convolutional neural networks in distinguishing real images from AI-generated images using the CIFAKE dataset.

Three model configurations are evaluated:

1. Custom CNN trained from scratch
2. Pretrained ResNet18 with a frozen feature extractor
3. Partially fine-tuned ResNet18

Each model is evaluated on clean images, JPEG compressed images, and images with Gaussian blur.

## Dataset

The CIFAKE dataset contains 120,000 real and AI generated RGB images at 32 × 32 pixels.

Dataset: (https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)

To reduce leaking, duplicates were identified with SHA256 hashes. 1,336 duplicate images were removed from the original dataset. The new dataset contains 118,664 unique images.

Split : Images
- Training : 78,961 
- Validation : 19,741 
- Testing : 19,962 
- Total : 118,664 

80/20 training-validation split created using seed 67.

Labels:
- FAKE: 0
- REAL: 1

## Architectures

### CNN

The CNN consists of three convolutional blocks with 32, 64, and 128 output channels. Each block includes convolution, batch normalization, ReLU activation, and max pooling. The classifier consists of a fully connected hidden layer with 128 units, ReLU activation, dropout with probability 0.5, and a two-class output layer. Trainable parameters: 356,226.

### Frozen ResNet18

ResNet18 uses the pretrained ImageNet weights. All original layers frozen, and final fully connected layer is replaced with a two class classifier. Trainable parameters: 1,026.

### Fine-Tuned ResNet18

The best frozen ResNet18 checkpoint is used to initialize the fine-tuned configuration. The final residual block and classification layer are unfrozen and trained using reduced learning rate. Trainable parameters: 8,394,754.

## Installation

The project was created with Python 3.13.9 on M1 MacBook with MPS.

Clone the repository and go to the project directory:
- git clone https://github.com/wandywam/ai-image-detection.git
- cd ai-image-detection

Create and activate a virtual environment:
- python -m venv .venv
- source .venv/bin/activate

On Windows: .venv\Scripts\activate

Install the required dependencies: python -m pip install -r requirements.txt

## Dataset Setup

Download CIFAKE from Kaggle and extract the dataset into the following directory structure:

data/
- train/
- -  FAKE/
- -  REAL/
- test/
- -  FAKE/
- -  REAL/

Generate the deduplicated dataset indices: python deduplicate.py

Verify dataset sizes and class mappings: python dataset.py

Verify that no exact duplicate images remain across the dataset partitions:python check_dataset.py

## Training

Train the custom CNN: python train.py --model cnn --epochs 10 --batch-size 64 --lr 0.001

Train the frozen ResNet18: python train.py --model resnet18 --epochs 10 --batch-size 64 --lr 0.001

Fine-tune ResNet18 using the best frozen checkpoint: python train.py --model resnet18_finetuned --epochs 5 --batch-size 64 --lr 0.0001 

All models use the Adam optimizer and cross-entropy loss. The checkpoint with the highest validation accuracy is retained for evaluation.

The random seed is set to 67.

## Evaluation

Evaluate all models under all experimental conditions: python evaluate.py --model all --modification all

Evaluate a specific model and condition: python evaluate.py --model cnn --modification clean

Conditions:

- Clean: original images without additional degradation
- JPEG: JPEG compression with quality 30
- Blur: Gaussian blur with radius 1 pixel

All conditions use the same 19,962 held out test images.

Evaluation metrics include accuracy, precision, recall, F1 score, ROC-AUC, and confusion matrices. FAKE is treated as the positive class.

## Experimental Results

| Model | Condition | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| Custom CNN | Clean | 95.27% | 0.9531 | 0.9911 |
| Custom CNN | JPEG | 91.27% | 0.9081 | 0.9777 |
| Custom CNN | Blur | 66.88% | 0.5343 | 0.8021 |
| Frozen ResNet18 | Clean | 88.63% | 0.8848 | 0.9557 |
| Frozen ResNet18 | JPEG | 84.81% | 0.8338 | 0.9386 |
| Frozen ResNet18 | Blur | 62.60% | 0.4070 | 0.9034 |
| Fine-Tuned ResNet18 | Clean | 94.23% | 0.9422 | 0.9862 |
| Fine-Tuned ResNet18 | JPEG | 91.32% | 0.9086 | 0.9777 |
| Fine-Tuned ResNet18 | Blur | 63.65% | 0.4312 | 0.9294 |

The custom CNN achieved the highest clean test accuracy. Fine-tuning improved ResNet18 across all three conditions.

JPEG compression moderately reduced performance, while Gaussian blur substantially reduced fake image detection recall. Under blur, fine-tuned ResNet18 retained a relatively high ROC-AUC despite low accuracy at default threshold.

## Visualizations

Generate learning curves, robustness comparisons, confusion matrices, ROC curves, and recall plots: python visualize.py

Generate representative correct and incorrect predictions and paired Gaussian blur failure examples: python error_analysis.py

Generated figures are stored in: results/figures/

## Individual Image Prediction

Classify an individual image using a trained model: python predict.py --image "path/to/image.jpg" --model cnn

Apply Gaussian blur before prediction: python predict.py --image "path/to/image.jpg" --model cnn --modification blur

Use fine-tuned ResNet18: python predict.py --image "path/to/image.jpg" --model resnet18_finetuned

The script displays the predicted class and softmax probabilities for both classes.

## Limitations

- CIFAKE images have a low resolution of 32 × 32 pixels.
- Performance on other image generators and external datasets has not been established.
- Only exact pixel duplicates were removed; near duplicate images may remain.
- Only one JPEG compression quality and one Gaussian blur radius were evaluated.
- Fine-tuned ResNet18 received additional training and used a different learning rate.
- Results are based on a single random seed.

## References

- CIFAKE dataset: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
- He et al., Deep Residual Learning for Image Recognition: https://arxiv.org/abs/1512.03385
- PyTorch: https://pytorch.org/
- Torchvision ResNet18: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
- Scikit-learn: https://scikit-learn.org/