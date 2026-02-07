# Flower Image Classifier

A deep learning project that trains an image classifier to recognize 102 different flower species using PyTorch and transfer learning. This project is part of the Udacity AI Programming with Python Nanodegree.

## Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
  - [Training](#training)
  - [Prediction](#prediction)
- [Features](#features)
- [Technical Details](#technical-details)
- [Results](#results)

## Overview

This project develops, trains, and deploys a neural network capable of classifying images of flowers into 102 different species. The classifier uses transfer learning with pretrained models from PyTorch's model zoo (such as DenseNet121, VGG13, etc.) and achieves high accuracy through fine-tuning and data augmentation.

The project includes:
- A **Jupyter Notebook** for interactive development and experimentation
- A **command-line training script** (`train.py`) for scalable model training
- A **prediction script** (`predict.py`) for inference on new images

## Project Structure

```
image_classifier_project/
├── Image Classifier Project.ipynb  # Jupyter notebook with full development workflow
├── train.py                         # Command-line training script
├── predict.py                       # Command-line prediction script
├── cat_to_name.json                 # Mapping of category labels to flower names
├── flower_data.tar.gz               # Compressed dataset (102 flower categories)
├── assets/                          # Project assets
│   ├── Flowers.png                  # Sample flower images visualization
│   └── inference_example.png        # Example prediction output
└── README.md                        # This file
```

## Dataset

The dataset contains images of 102 flower categories. The data is organized into training, validation, and test sets:

- **Training set**: Used to train the model
- **Validation set**: Used for hyperparameter tuning and model selection
- **Test set**: Used for final model evaluation

The `cat_to_name.json` file maps numeric category labels to human-readable flower names (e.g., "21" → "fire lily", "3" → "canterbury bells").

## Model Architecture

The classifier uses **transfer learning** with pretrained convolutional neural networks:

### Supported Architectures
- **DenseNet121** (default)
- **VGG13**
- **ResNet** variants
- Other torchvision models

### Custom Classifier

The pretrained feature extractor is frozen, and a custom classifier is trained:

```python
classifier = nn.Sequential(OrderedDict([
    ("fc1", nn.Linear(input_features, hidden_units)),
    ("relu1", nn.ReLU(inplace=True)),
    ("drop1", nn.Dropout(p=0.5)),
    ("fc2", nn.Linear(hidden_units, 102)),  # 102 flower classes
]))
```

**Key components:**
- Input layer size matches the pretrained model's feature dimensions
- Hidden layer with ReLU activation and dropout (50%)
- Output layer with 102 classes (one per flower species)

## Installation

### Prerequisites
- Python 3.10+
- PyTorch 1.7+
- torchvision
- CUDA/MPS (optional, for GPU acceleration)

### Setup

1. Clone or download this repository
2. Install required packages:

```bash
pip install torch torchvision
pip install pillow numpy tqdm
```

3. Extract the dataset:

```bash
tar -xzf flower_data.tar.gz
```

This will create a `flowers/` directory with `train/`, `valid/`, and `test/` subdirectories.

## Usage

### Training

Train a new model using the command-line interface:

#### Basic Usage
```bash
python train.py flowers/
```

#### Advanced Options
```bash
python train.py flowers/ \
    --save_dir checkpoints \
    --arch densenet121 \
    --learning_rate 0.003 \
    --hidden_units 512 \
    --epochs 20 \
    --gpu
```

**Arguments:**
- `data_dir` (required): Path to the dataset directory
- `--save_dir`: Directory to save model checkpoints (default: current directory)
- `--arch`: Model architecture - densenet121, vgg13, etc. (default: densenet121)
- `--learning_rate`: Learning rate for optimizer (default: 0.003)
- `--hidden_units`: Number of hidden units in classifier (default: 512)
- `--epochs`: Number of training epochs (default: 20)
- `--gpu`: Enable GPU acceleration (CUDA or MPS on Apple Silicon)

**Example output:**
```
Using GPU: CUDA
Loading model architecture: densenet121
Classifier Input Features: 1024

Epoch 1/20
------------------------------
Train 1/20: 100%|████████████| Loss: 2.3456 | Acc: 0.432
train | Loss: 2.2134 | Acc: 0.4521
Valid 1/20: 100%|████████████| Loss: 1.8765 | Acc: 0.612
valid | Loss: 1.8234 | Acc: 0.6234
...
Best val Acc: 0.8456
Test Loss: 0.5432  |  Test Acc: 0.8567
Test Accuracy (%): 85.67
Checkpoint saved to: ./checkpoint.pth
```

### Prediction

Use a trained model to predict flower species from an image:

#### Basic Usage
```bash
python predict.py path/to/image checkpoint.pth
```

#### Advanced Options
```bash
python predict.py flowers/test/1/image_06743.jpg checkpoint.pth \
    --top_k 5 \
    --category_names cat_to_name.json \
    --gpu
```

**Arguments:**
- `input` (required): Path to input image
- `checkpoint` (required): Path to model checkpoint
- `--top_k`: Return top K most likely classes (default: 5)
- `--category_names`: JSON file mapping categories to names (default: cat_to_name.json)
- `--gpu`: Use GPU for inference

**Example output:**
```
pink primrose: 0.9234
hard-leaved pocket orchid: 0.0456
canterbury bells: 0.0234
sweet pea: 0.0045
english marigold: 0.0023
```

## Features

### Data Augmentation
The training pipeline includes comprehensive data augmentation to improve model generalization:
- Random rotation (±15°)
- Random resized crop (224×224)
- Random horizontal flip
- Color jitter (brightness, contrast, saturation, hue)
- Normalization (ImageNet statistics)

### Training Optimizations
- **Mixed Precision Training**: Automatic mixed precision (AMP) for CUDA devices
- **Learning Rate Scheduling**: StepLR scheduler (decay by 0.1 every 5 epochs)
- **AdamW Optimizer**: With weight decay for regularization
- **Progress Tracking**: Real-time progress bars with tqdm
- **Model Checkpointing**: Saves best model based on validation accuracy

### Hardware Support
- **CUDA**: NVIDIA GPU support
- **MPS**: Apple Silicon GPU support (M1/M2/M3)
- **CPU**: Fallback for systems without GPU

### Image Processing
The `process_image()` function in `predict.py`:
1. Resizes image to 256×256 (maintains aspect ratio)
2. Center crops to 224×224
3. Normalizes pixel values (0-1 range)
4. Applies ImageNet normalization
5. Transposes to PyTorch format (C×H×W)

## Technical Details

### Model Checkpoint Structure
Saved checkpoints (`.pth` files) contain:
- Model architecture name
- Model state dictionary (trained weights)
- Class-to-index mapping
- Optimizer state
- Training hyperparameters (epochs, hidden units)
- Complete classifier structure

### Loss Function
Cross-Entropy Loss for multi-class classification

### Validation Strategy
- Training set: Model parameter updates
- Validation set: Hyperparameter tuning and model selection
- Test set: Final unbiased evaluation

### Image Preprocessing
All images are preprocessed to match the pretrained model's requirements:
- Size: 224×224 pixels
- Normalization: Mean=[0.485, 0.456, 0.406], Std=[0.229, 0.224, 0.225]
- Color space: RGB

## Results

The trained model achieves:
- **Validation Accuracy**: ~84-86%
- **Test Accuracy**: ~85-87% (varies by architecture and hyperparameters)

Sample predictions are shown in `assets/inference_example.png`.

![Inference Example](assets/inference_example.png)

---

## Acknowledgments

- **Dataset**: [102 Category Flower Dataset](http://www.robots.ox.ac.uk/~vgg/data/flowers/102/)
- **Framework**: PyTorch
- **Pretrained Models**: torchvision model zoo
- **Project**: Udacity AI Programming with Python Nanodegree

## License

This project is part of the Udacity AI Programming with Python Nanodegree program.
