# Imports here
import json
import os
import copy
import numpy as np
from collections import OrderedDict, Counter
from tqdm.auto import tqdm
from PIL import Image, UnidentifiedImageError

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.cuda.amp import GradScaler, autocast
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

def get_input_args():

    parser = argparse.ArgumentParser(description='Predict flower name from an image along with the probability of that name.')

    # 1. Basic usage: python predict.py /path/to/image checkpoint
    parser.add_argument('input', type=str, help='Path to the image')
    parser.add_argument('checkpoint', type=str, help='Path to the checkpoint file')
    
    # 2. Options
    parser.add_argument('--top_k', type=int, default=5, help='Return top K most likely classes')
    parser.add_argument('--category_names', type=str, default='cat_to_name.json', help='Path to a JSON file mapping categories to real names')
    parser.add_argument('--gpu', action='store_true', help='Use GPU for inference')
    
    return parser.parse_args()

def load_checkpoint(filepath, device="cpu"):

    checkpoint = torch.load(filepath, map_location=device, weights_only=False)

    arch = checkpoint.get("arch", "densenet121")

    try:
        model_fn = getattr(models, arch)
    except AttributeError:
        raise ValueError(f"Unsupported architecture: {arch}")

    try:
        # Try loading with default weights if available (newer torchvision)
        weights_enum = getattr(models, f"{arch.upper()}_Weights", None)
        if weights_enum:
             model = model_fn(weights=weights_enum.DEFAULT)
        else:
             model = model_fn(pretrained=True)
    except Exception:
         # Fallback
        model = model_fn(pretrained=True)

    # Freeze feature extractor
    for param in model.features.parameters():
        param.requires_grad = False

    if 'classifier' in checkpoint:
        model.classifier = checkpoint['classifier']
    elif 'classifier_input' in checkpoint and 'classifier_layers' in checkpoint:
        in_features = checkpoint["classifier_input"]
        L = checkpoint["classifier_layers"]

        classifier = nn.Sequential(OrderedDict([
            ("fc1", nn.Linear(in_features, L["fc1"])),
            ("relu1", nn.ReLU(inplace=True)),
            ("drop1", nn.Dropout(p=0.5)),

            ("fc2", nn.Linear(L["fc1"], L["fc2"])),
            ("relu2", nn.ReLU(inplace=True)),
            ("drop2", nn.Dropout(p=0.3)),

            ("fc_out", nn.Linear(L["fc2"], L["output"])),
        ]))
        model.classifier = classifier
    else:
         # Generic fallback if neither (might fail or need default)
         print("Warning: No classifier information found in checkpoint. Using default or architecture's classifier.")
         pass # Assume the model loading already handled it or it's simple

    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.class_to_idx = checkpoint["class_to_idx"]
    model.idx_to_class = {v: k for k, v in model.class_to_idx.items()}

    optimizer = optim.AdamW(model.classifier.parameters(), lr=3e-4, weight_decay=1e-2)
    if "optimizer_state" in checkpoint:
        try:
             optimizer.load_state_dict(checkpoint["optimizer_state"])
        except Exception as e:
             print(f"Warning: Could not load optimizer state: {e}")

    return model, optimizer

def process_image(image):

    # Load image from disk if a file path is provided
    if isinstance(image, str):
        img = Image.open(image).convert("RGB")
    else:
        img = image.convert("RGB")

    img.thumbnail((256, 256), Image.Resampling.LANCZOS)

    width, height = img.size
    left = int((width - 224) / 2)
    top = int((height - 224) / 2)
    right = left + 224
    bottom = top + 224

    img = img.crop((left, top, right, bottom))

    np_image = np.array(img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    np_image = (np_image - mean) / std
    np_image = np_image.transpose((2, 0, 1))

    return np_image

def predict(image_path, model, topk=5):

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    model.eval()


    np_image = process_image(image_path)  # C x H x W
    img_tensor = torch.from_numpy(np_image).unsqueeze(0)  # 1 x C x H x W
    img_tensor = img_tensor.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        outputs = model(img_tensor)                  # logits
        probs_tensor = torch.softmax(outputs, dim=1)  # convert logits → probs

    top_probs, top_indices = probs_tensor.topk(topk, dim=1)

    top_probs = top_probs.squeeze().cpu().numpy()
    top_indices = top_indices.squeeze().cpu().numpy()

    # Ensure 1D arrays even if topk=1
    if np.isscalar(top_probs):
        top_probs = np.array([top_probs])
        top_indices = np.array([top_indices])


    if hasattr(model, "idx_to_class"):
        idx_to_class = model.idx_to_class
    else:
        class_to_idx = model.class_to_idx
        idx_to_class = {v: k for k, v in class_to_idx.items()}

    top_classes = [idx_to_class[int(idx)] for idx in top_indices]

    return top_probs.tolist(), top_classes

def main():
    args = get_input_args()
    
    # Device configuration
    device = torch.device("cpu")
    if args.gpu:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            # print("Using GPU: CUDA") 
        elif torch.backends.mps.is_available():
             device = torch.device("mps")
             # print("Using GPU: MPS")
        else:
            print("GPU requested but not available. Using CPU.")
    else:
        print("Using CPU")

    try:
        model, _ = load_checkpoint(args.checkpoint, device)
    except FileNotFoundError:
        print(f"Error: Checkpoint file '{args.checkpoint}' not found.")
        return
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    try:
        top_probs, top_classes = predict(args.input, model, args.top_k)
    except FileNotFoundError:
        print(f"Error: Image file '{args.input}' not found.")
        return
    except Exception as e:
        print(f"Error during prediction: {e}")
        return

    # Map categories to names if provided
    cat_to_name = None
    if args.category_names:
        try:
            with open(args.category_names, 'r') as f:
                cat_to_name = json.load(f)
        except FileNotFoundError:
            print(f"Warning: Category names file '{args.category_names}' not found. Using class labels.")
        except json.JSONDecodeError:
             print(f"Warning: Error decoding '{args.category_names}'. Using class labels.")

    
    # If mapping is available, convert classes to names
    if cat_to_name:
        flower_names = [cat_to_name.get(str(cls), str(cls)) for cls in top_classes]
    else:
        flower_names = top_classes

    for i in range(len(top_probs)):
        print(f"{flower_names[i]}: {top_probs[i]:.4f}")

if __name__ == "__main__":
    main()