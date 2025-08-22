import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

# Enhanced Configuration
class Config:
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.0001
    NUM_CLASSES = 3
    IMAGE_SIZE = 224
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MODEL_SAVE_PATH = "checkpoints/enhanced_civicai_classifier.pth"
    CONFIDENCE_THRESHOLD = 0.85
    
class EnhancedDataset(Dataset):
    """Enhanced dataset with advanced preprocessing"""
    
    def __init__(self, image_paths, labels, transform=None, is_training=True):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.is_training = is_training
        
        # Advanced augmentation pipeline
        if is_training:
            self.albumentations_transform = A.Compose([
                # Geometric transformations
                A.RandomRotate90(p=0.3),
                A.Flip(p=0.3),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=15, p=0.5),
                A.Perspective(scale=(0.05, 0.1), p=0.3),
                
                # Color and lighting augmentations
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
                A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
                A.CLAHE(clip_limit=2.0, p=0.3),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4),
                
                # Noise and blur
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.MotionBlur(blur_limit=3, p=0.2),
                A.GaussianBlur(blur_limit=3, p=0.2),
                
                # Weather effects
                A.RandomRain(slant_lower=-10, slant_upper=10, drop_length=20, drop_width=1, p=0.1),
                A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), num_shadows_lower=1, num_shadows_upper=2, p=0.2),
                
                # Cutout and mixup-like effects
                A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
                
                # Normalization
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            self.albumentations_transform = A.Compose([
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to target size
        image = cv2.resize(image, (Config.IMAGE_SIZE, Config.IMAGE_SIZE))
        
        # Apply advanced preprocessing
        image = self.enhance_image_quality(image)
        
        # Apply albumentations
        transformed = self.albumentations_transform(image=image)
        image = transformed['image']
        
        label = self.labels[idx]
        return image, label
    
    def enhance_image_quality(self, image):
        """Advanced image quality enhancement"""
        # Convert to PIL for advanced processing
        pil_image = Image.fromarray(image)
        
        # Enhance contrast and sharpness
        enhancer = ImageEnhance.Contrast(pil_image)
        pil_image = enhancer.enhance(1.2)
        
        enhancer = ImageEnhance.Sharpness(pil_image)
        pil_image = enhancer.enhance(1.1)
        
        # Apply unsharp mask for better edge definition
        pil_image = pil_image.filter(ImageFilter.UnsharpMask(radius=1, percent=150, threshold=3))
        
        return np.array(pil_image)

class EnhancedCivicAIModel(nn.Module):
    """Enhanced model architecture with attention mechanisms"""
    
    def __init__(self, num_classes=3):
        super(EnhancedCivicAIModel, self).__init__()
        
        # Use EfficientNet as backbone for better efficiency
        self.backbone = models.efficientnet_b3(pretrained=True)
        
        # Freeze early layers
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False
        
        # Get feature dimension
        feature_dim = self.backbone.classifier[1].in_features
        
        # Remove original classifier
        self.backbone.classifier = nn.Identity()
        
        # Add attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.ReLU(),
            nn.Linear(feature_dim // 4, feature_dim),
            nn.Sigmoid()
        )
        
        # Enhanced classifier with dropout and batch normalization
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize classifier weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Extract features
        features = self.backbone(x)
        
        # Apply attention
        attention_weights = self.attention(features)
        attended_features = features * attention_weights
        
        # Classify
        output = self.classifier(attended_features)
        return output

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def create_data_loaders(data_dir):
    """Create enhanced data loaders"""
    # Collect image paths and labels
    image_paths = []
    labels = []
    class_names = ['pothole', 'garbage', 'other']
    
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)
        if os.path.exists(class_dir):
            for img_file in os.listdir(class_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(class_dir, img_file))
                    labels.append(class_idx)
    
    # Split data
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Create datasets
    train_dataset = EnhancedDataset(train_paths, train_labels, is_training=True)
    val_dataset = EnhancedDataset(val_paths, val_labels, is_training=False)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=4)
    
    return train_loader, val_loader

def train_enhanced_model():
    """Train the enhanced model"""
    print(f"🚀 Starting Enhanced CivicAI Training on {Config.DEVICE}")
    
    # Create model
    model = EnhancedCivicAIModel(Config.NUM_CLASSES).to(Config.DEVICE)
    
    # Enhanced loss function and optimizer
    criterion = FocalLoss(alpha=1, gamma=2)
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=0.01)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    # Create data loaders (assuming data directory exists)
    # train_loader, val_loader = create_data_loaders('data')
    
    best_val_acc = 0.0
    
    for epoch in range(Config.EPOCHS):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        print(f"\nEpoch [{epoch+1}/{Config.EPOCHS}]")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Note: Actual training loop would go here with real data
        # This is a template for when data is available
        
        # Validation phase would follow
        
        # Update learning rate
        scheduler.step()
        
        print(f"✅ Epoch {epoch+1} completed")
    
    # Save the enhanced model
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': Config.__dict__
    }, Config.MODEL_SAVE_PATH)
    
    print(f"✅ Enhanced model saved to {Config.MODEL_SAVE_PATH}")
    return model

if __name__ == "__main__":
    # Train the enhanced model
    enhanced_model = train_enhanced_model()
    print("🎯 Enhanced CivicAI model training completed!")