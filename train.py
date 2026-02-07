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
    parser = argparse.ArgumentParser(description='Train a new network on a data set')
    
    parser.add_argument('data_dir', type=str, help='Path to the data directory')
    
    parser.add_argument('--save_dir', type=str, default='.', help='Directory to save checkpoints')
    
    parser.add_argument('--arch', type=str, default='densenet121', help='Model architecture (e.g., vgg13, densenet121)')
    
    parser.add_argument('--learning_rate', type=float, default=0.003, help='Learning rate')
    parser.add_argument('--hidden_units', type=int, default=512, help='Number of hidden units')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    
    parser.add_argument('--gpu', action='store_true', help='Use GPU for training if available')
    
    return parser.parse_args()

def train_model(model, criterion, optimizer, dataloaders, dataset_sizes, device,
                num_epochs=10, scheduler=None):
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    use_amp = (device.type == "cuda")
    scaler = GradScaler(enabled=use_amp)

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 30)

        for phase in ["train", "valid"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            loader = dataloaders[phase]

            progress_bar = tqdm(
                loader,
                desc=f"{phase.capitalize()} {epoch+1}/{num_epochs}",
                leave=True
            )

            for inputs, labels in progress_bar:
                inputs, labels = inputs.to(device), labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    if use_amp and phase == "train":
                        with autocast():
                            outputs = model(inputs)
                            loss = criterion(outputs, labels)
                    else:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)

                    _, preds = torch.max(outputs, 1)

                    if phase == "train":
                        if use_amp:
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels).item()

                batch_acc = (preds == labels).float().mean().item()
                progress_bar.set_postfix(
                    loss=f"{loss.item():.4f}",
                    acc=f"{batch_acc:.3f}"
                )

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects / dataset_sizes[phase]

            print(f"{phase:5} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

            if phase == "train" and scheduler is not None:
                scheduler.step()

            if phase == "valid" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

    print(f"\nBest val Acc: {best_acc:.4f}")
    if best_acc > 0:
        model.load_state_dict(best_model_wts)
    return model

def evaluate_on_test(model, dataloader, dataset_size, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0

    use_amp = (device.type == "cuda")

    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Testing", leave=True)

        for inputs, labels in progress_bar:
            inputs = inputs.to(device)
            labels = labels.to(device)

            if use_amp:
                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            _, preds = torch.max(outputs, 1)

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels).item()

            batch_acc = (preds == labels).float().mean().item()
            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{batch_acc:.3f}",
            )

    test_loss = running_loss / dataset_size
    test_acc = running_corrects / dataset_size

    return test_loss, test_acc

def main():
    args = get_input_args()
    
    # Device configuration
    device = torch.device("cpu")
    if args.gpu:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print("Using GPU: CUDA")
        elif torch.backends.mps.is_available():
             device = torch.device("mps")
             print("Using GPU: MPS")
        else:
            print("GPU requested but not available. Using CPU.")
    else:
        print("Using CPU")

    data_dir = args.data_dir
    train_dir = os.path.join(data_dir, 'train')
    valid_dir = os.path.join(data_dir, 'valid')
    test_dir = os.path.join(data_dir, 'test')

    # Define transforms
    data_transforms = {
        "train": transforms.Compose([
            transforms.RandomRotation(15),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        "valid": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        "test": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
    }

    # Load datasets
    image_datasets = {
        "train": datasets.ImageFolder(train_dir, transform=data_transforms["train"]),
        "valid": datasets.ImageFolder(valid_dir, transform=data_transforms["valid"]),
        "test": datasets.ImageFolder(test_dir, transform=data_transforms["test"]),
    }

    # Dataloaders
    use_cuda = device.type == "cuda"
    num_workers = 0 
    dataloaders = {
        "train": DataLoader(image_datasets["train"], batch_size=32, shuffle=True,
                            num_workers=num_workers, pin_memory=use_cuda, drop_last=True),
        "valid": DataLoader(image_datasets["valid"], batch_size=32, shuffle=True,
                            num_workers=num_workers, pin_memory=use_cuda),
        "test": DataLoader(image_datasets["test"], batch_size=32, shuffle=True,
                           num_workers=num_workers, pin_memory=use_cuda),
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in image_datasets}
    class_names = image_datasets["train"].classes

    # Load Label Mapping
    with open('cat_to_name.json', 'r') as f:
        cat_to_name = json.load(f)

    # Load Pretrained Model
    print(f"Loading model architecture: {args.arch}")
    try:
        # Dynamically load the model from torchvision.models
        model_fn = getattr(models, args.arch)
        # Check if Weights enum exists, otherwise load without weights (deprecated but functional) or use default
        # Ideally using the specific weights enum is best, but generic is harder.
        # Fallback to 'DEFAULT' weights if available or no weights argument for older torch versions
        try:
             weights = getattr(models, f"{args.arch.upper()}_Weights").DEFAULT
             model = model_fn(weights=weights)
        except AttributeError:
             # Fallback for models without new Weights API or mismatched naming
             model = model_fn(pretrained=True)
    except AttributeError:
        print(f"Error: Architecture '{args.arch}' not found in torchvision.models")
        return

    # Freeze parameters
    for param in model.features.parameters():
        param.requires_grad = False
    
    input_features = 0
    if hasattr(model, 'classifier'):
        if isinstance(model.classifier, nn.Sequential):
             # VGG, AlexNet
             input_features = model.classifier[0].in_features
        elif isinstance(model.classifier, nn.Linear):
             # DenseNet
             input_features = model.classifier.in_features
        else:
             # Fallback or complex case
             print("Warning: Could not auto-detect classifier input features. Assuming DenseNet/VGG pattern.")
             try:
                 input_features = model.classifier.in_features
             except:
                  input_features = model.classifier[0].in_features
    elif hasattr(model, 'fc'):
        # ResNet
        input_features = model.fc.in_features
    else:
        print("Error: Could not identify classifier layer for this architecture.")
        return

    print(f"Classifier Input Features: {input_features}")
    
    classifier = nn.Sequential(OrderedDict([
        ("fc1", nn.Linear(input_features, args.hidden_units)),
        ("relu1", nn.ReLU(inplace=True)),
        ("drop1", nn.Dropout(p=0.5)),
        ("fc2", nn.Linear(args.hidden_units, args.hidden_units // 2 if args.hidden_units > 512 else 512)),
        ("relu2", nn.ReLU(inplace=True)),
    ]))
    
    
    classifier = nn.Sequential(OrderedDict([
        ("fc1", nn.Linear(input_features, args.hidden_units)),
        ("relu1", nn.ReLU(inplace=True)),
        ("drop1", nn.Dropout(p=0.5)),
        ("fc2", nn.Linear(args.hidden_units, 102)), # Output 102 classes
    ]))

    if hasattr(model, 'classifier'):
        model.classifier = classifier
    elif hasattr(model, 'fc'):
        model.fc = classifier
    
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.classifier.parameters() if hasattr(model, 'classifier') else model.fc.parameters(),
        lr=args.learning_rate, 
        weight_decay=1e-2
    )
    
    scheduler = lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # Train Model
    model = train_model(
        model,
        criterion,
        optimizer,
        dataloaders,
        dataset_sizes,
        device,
        num_epochs=args.epochs,
        scheduler=scheduler,
    )

    # Evaluate
    test_loss, test_acc = evaluate_on_test(
        model,
        dataloaders["test"],
        dataset_sizes["test"],
        criterion,
        device,
    )

    print(f"\nTest Loss: {test_loss:.4f}  |  Test Acc: {test_acc:.4f}")
    print(f"Test Accuracy (%): {test_acc * 100:.2f}")

    # Save Checkpoint
    checkpoint_path = os.path.join(args.save_dir, "checkpoint.pth")
    
    # Needs to handle potentially missing attributes if we genericized too much, 
    # but for consistent saving we can save the args used to create it.
    checkpoint = {
        "arch": args.arch,
        "class_to_idx": image_datasets["train"].class_to_idx,
        "state_dict": model.state_dict(),
        "epochs": args.epochs,
        "optimizer_state": optimizer.state_dict(),
        "hidden_units": args.hidden_units,
        "classifier": classifier, # Save the whole classifier structure easier for loading
    }
    
    torch.save(checkpoint, checkpoint_path)
    print("Checkpoint saved to:", checkpoint_path)

if __name__ == "__main__":
    main()