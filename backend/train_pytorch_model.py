# CivicAI Elite Classifier 
# Classes: ["pothole", "garbage", "none"] 

import torch 
import torch.nn as nn 
import torch.optim as optim 
import torchvision.transforms as transforms 
import torchvision.models as models 
import torchvision.datasets as datasets 
from torch.utils.data import DataLoader 
import os 
from PIL import Image 

# ✅ Config 
BATCH_SIZE = 16 
EPOCHS = 15 
LEARNING_RATE = 0.0001 
NUM_CLASSES = 3  # pothole, garbage, none 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") 

# ✅ Data transforms with augmentation 
train_transforms = transforms.Compose([ 
    transforms.Resize((224, 224)), 
    transforms.RandomHorizontalFlip(), 
    transforms.RandomRotation(15), 
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), 
    transforms.ToTensor(), 
    transforms.Normalize([0.485, 0.456, 0.406], 
                         [0.229, 0.224, 0.225]) 
]) 

val_transforms = transforms.Compose([ 
    transforms.Resize((224, 224)), 
    transforms.ToTensor(), 
    transforms.Normalize([0.485, 0.456, 0.406], 
                         [0.229, 0.224, 0.225]) 
]) 

# ✅ Dataset structure: 
# dataset/ 
#   train/ 
#       pothole/ 
#       garbage/ 
#       none/ 
#   val/ 
#       pothole/ 
#       garbage/ 
#       none/ 

train_dataset = datasets.ImageFolder(root="dataset/train", transform=train_transforms) 
val_dataset = datasets.ImageFolder(root="dataset/val", transform=val_transforms) 

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True) 
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False) 

# ✅ Pretrained Model 
model = models.mobilenet_v2(pretrained=True) 
model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES) 
model = model.to(DEVICE) 

# ✅ Loss & Optimizer 
criterion = nn.CrossEntropyLoss() 
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) 

# ✅ Training loop 
for epoch in range(EPOCHS): 
    model.train() 
    running_loss, correct, total = 0, 0, 0 
    
    for imgs, labels in train_loader: 
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE) 

        optimizer.zero_grad() 
        outputs = model(imgs) 
        loss = criterion(outputs, labels) 
        loss.backward() 
        optimizer.step() 

        running_loss += loss.item() 
        _, predicted = torch.max(outputs, 1) 
        correct += (predicted == labels).sum().item() 
        total += labels.size(0) 

    train_acc = 100 * correct / total 
    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {running_loss/len(train_loader):.4f}, Accuracy: {train_acc:.2f}%") 

# ✅ Save Model 
os.makedirs("checkpoints", exist_ok=True) 
torch.save(model.state_dict(), "checkpoints/civicai_classifier.pth") 
print("✅ Model training complete & saved!") 

# ✅ Inference Function 
class_names = ["pothole", "garbage", "none"] 

def predict(image_path, threshold=0.9): 
    model.eval() 
    image = Image.open(image_path).convert("RGB") 
    transform = val_transforms 
    img_tensor = transform(image).unsqueeze(0).to(DEVICE) 

    with torch.no_grad(): 
        outputs = model(img_tensor) 
        probs = torch.softmax(outputs, dim=1) 
        conf, pred = torch.max(probs, 1) 
        conf = conf.item() 
        label = class_names[pred.item()] 

        if conf < threshold: 
            return {"label": "none", "confidence": conf} 
        return {"label": label, "confidence": conf} 

# ✅ Example Predictions 
print(predict("test_images/pothole1.jpg")) 
print(predict("test_images/garbage1.jpg")) 
print(predict("test_images/random_face.jpg"))