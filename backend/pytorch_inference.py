import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import os

class CivicAIClassifier:
    def __init__(self, model_path="checkpoints/civicai_classifier.pth", device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_names = ["pothole", "garbage", "none"]
        self.num_classes = 3
        
        # Initialize model
        self.model = models.mobilenet_v2(pretrained=False)
        self.model.classifier[1] = nn.Linear(self.model.last_channel, self.num_classes)
        
        # Load trained weights if available
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"✅ Loaded PyTorch model from {model_path}")
        else:
            print(f"⚠️ Model file {model_path} not found. Using untrained model.")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def predict(self, image_path=None, image=None, threshold=0.7):
        """Predict class for an image
        
        Args:
            image_path: Path to image file
            image: PIL Image object
            threshold: Confidence threshold for classification
            
        Returns:
            dict: {"label": str, "confidence": float}
        """
        try:
            # Load image
            if image_path:
                image = Image.open(image_path).convert("RGB")
            elif image is None:
                raise ValueError("Either image_path or image must be provided")
            
            # Preprocess
            img_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(img_tensor)
                probs = torch.softmax(outputs, dim=1)
                conf, pred = torch.max(probs, 1)
                conf = conf.item()
                label = self.class_names[pred.item()]
                
                # Apply threshold
                if conf < threshold:
                    return {"label": "none", "confidence": conf}
                
                return {"label": label, "confidence": conf}
                
        except Exception as e:
            print(f"❌ PyTorch prediction error: {e}")
            return {"label": "none", "confidence": 0.0}
    
    def predict_batch(self, image_paths, threshold=0.7):
        """Predict classes for multiple images"""
        results = []
        for path in image_paths:
            result = self.predict(image_path=path, threshold=threshold)
            results.append(result)
        return results

# Global classifier instance
classifier = None

def get_classifier():
    """Get or create global classifier instance"""
    global classifier
    if classifier is None:
        classifier = CivicAIClassifier()
    return classifier

def predict_image_pytorch(image_path=None, image=None, threshold=0.7):
    """Convenience function for single image prediction"""
    clf = get_classifier()
    return clf.predict(image_path=image_path, image=image, threshold=threshold)

if __name__ == "__main__":
    # Test the classifier
    clf = CivicAIClassifier()
    print("PyTorch CivicAI Classifier initialized successfully!")
    print(f"Device: {clf.device}")
    print(f"Classes: {clf.class_names}")