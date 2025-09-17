"""
Dataset loading and preprocessing for Chest X-Ray Pneumonia Detection
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from config import Config

class ChestXRayDataset(Dataset):
    def __init__(self, data_dir, transform=None, split='train'):
        """
        Args:
            data_dir (string): Directory with all the images
            transform (callable, optional): Optional transform to be applied on a sample
            split (string): 'train', 'val', or 'test'
        """
        self.data_dir = data_dir
        self.transform = transform
        self.split = split
        
        # Load image paths and labels
        self.image_paths, self.labels = self._load_dataset()
        
    def _load_dataset(self):
        """Load dataset from directory structure"""
        image_paths = []
        labels = []
        
        # Expected directory structure:
        # data_dir/
        #   NORMAL/
        #   PNEUMONIA/
        
        normal_dir = os.path.join(self.data_dir, 'NORMAL')
        pneumonia_dir = os.path.join(self.data_dir, 'PNEUMONIA')
        
        # Load normal images (label = 0)
        if os.path.exists(normal_dir):
            for img_name in os.listdir(normal_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(normal_dir, img_name))
                    labels.append(0)
        
        # Load pneumonia images (label = 1)
        if os.path.exists(pneumonia_dir):
            for img_name in os.listdir(pneumonia_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(pneumonia_dir, img_name))
                    labels.append(1)
        
        return image_paths, labels
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_transforms(split='train'):
    """Get data transforms for different splits"""
    
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=Config.MEAN, std=Config.STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=Config.MEAN, std=Config.STD)
        ])

def create_data_loaders(data_dir, batch_size=32, val_split=0.2, test_split=0.1):
    """Create train, validation, and test data loaders"""
    
    # Create full dataset
    full_dataset = ChestXRayDataset(
        data_dir=data_dir,
        transform=get_transforms('train')  # Will be updated per split
    )
    
    # Split dataset
    total_size = len(full_dataset)
    test_size = int(test_split * total_size)
    val_size = int(val_split * (total_size - test_size))
    train_size = total_size - val_size - test_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, 
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Update transforms for each split
    train_dataset.dataset.transform = get_transforms('train')
    val_dataset.dataset.transform = get_transforms('val')
    test_dataset.dataset.transform = get_transforms('test')
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True if Config.DEVICE.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True if Config.DEVICE.type == 'cuda' else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True if Config.DEVICE.type == 'cuda' else False
    )
    
    return train_loader, val_loader, test_loader

def get_class_weights(data_dir):
    """Calculate class weights for imbalanced dataset"""
    dataset = ChestXRayDataset(data_dir)
    labels = np.array(dataset.labels)
    
    # Count samples per class
    unique, counts = np.unique(labels, return_counts=True)
    
    # Calculate weights (inverse frequency)
    total_samples = len(labels)
    class_weights = total_samples / (len(unique) * counts)
    
    return torch.FloatTensor(class_weights)

class MedicalImageDataset(Dataset):
    """Generic medical image dataset class"""
    def __init__(self, csv_file, img_dir, transform=None):
        """
        Args:
            csv_file (string): Path to csv file with annotations
            img_dir (string): Directory with all the images
            transform (callable, optional): Optional transform to be applied on a sample
        """
        self.img_labels = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
    
    def __len__(self):
        return len(self.img_labels)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = Image.open(img_path).convert('RGB')
        label = self.img_labels.iloc[idx, 1]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

if __name__ == "__main__":
    # Test dataset loading
    data_dir = Config.get_data_path()
    
    if os.path.exists(data_dir):
        print(f"Loading dataset from: {data_dir}")
        
        # Create data loaders
        train_loader, val_loader, test_loader = create_data_loaders(
            data_dir, 
            batch_size=Config.BATCH_SIZE
        )
        
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        print(f"Test samples: {len(test_loader.dataset)}")
        
        # Test batch loading
        for images, labels in train_loader:
            print(f"Batch shape: {images.shape}")
            print(f"Labels shape: {labels.shape}")
            break
            
        # Calculate class weights
        weights = get_class_weights(data_dir)
        print(f"Class weights: {weights}")
    else:
        print(f"Data directory not found: {data_dir}")
        print("Please download the dataset first.")