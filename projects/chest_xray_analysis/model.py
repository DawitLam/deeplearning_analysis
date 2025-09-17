"""
Model architecture for Chest X-Ray Pneumonia Detection

This implementation is based on standard deep learning architectures:
- ResNet: He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.
- Transfer Learning: Standard PyTorch torchvision implementation with custom modifications

All code written from scratch for educational purposes.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from config import Config

class ChestXRayClassifier(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(ChestXRayClassifier, self).__init__()
        
        # Load pre-trained ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Get the number of features from the last layer
        num_features = self.backbone.fc.in_features
        
        # Replace the classifier head
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

class AdvancedChestXRayClassifier(nn.Module):
    """Advanced model with attention mechanism"""
    def __init__(self, num_classes=2, pretrained=True):
        super(AdvancedChestXRayClassifier, self).__init__()
        
        # Load pre-trained ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Remove the final pooling and fc layers
        self.features = nn.Sequential(*list(self.backbone.children())[:-2])
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(512, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        # Extract features
        features = self.features(x)  # [batch_size, 2048, 7, 7]
        
        # Apply attention
        attention_weights = self.attention(features)  # [batch_size, 1, 7, 7]
        attended_features = features * attention_weights  # Broadcasting
        
        # Global pooling
        pooled_features = self.global_pool(attended_features)  # [batch_size, 2048, 1, 1]
        pooled_features = pooled_features.view(pooled_features.size(0), -1)  # [batch_size, 2048]
        
        # Classification
        output = self.classifier(pooled_features)
        
        return output, attention_weights

def get_model(model_type="basic", num_classes=2, pretrained=True):
    """Factory function to get model"""
    if model_type == "basic":
        return ChestXRayClassifier(num_classes, pretrained)
    elif model_type == "advanced":
        return AdvancedChestXRayClassifier(num_classes, pretrained)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def count_parameters(model):
    """Count the number of trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Test model creation
    model = get_model("basic")
    print(f"Basic model parameters: {count_parameters(model):,}")
    
    advanced_model = get_model("advanced")
    print(f"Advanced model parameters: {count_parameters(advanced_model):,}")
    
    # Test forward pass
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)
        print(f"Basic model output shape: {output.shape}")
        
        output, attention = advanced_model(dummy_input)
        print(f"Advanced model output shape: {output.shape}")
        print(f"Attention weights shape: {attention.shape}")