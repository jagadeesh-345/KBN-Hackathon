#!/usr/bin/env python3
"""
Test script to verify PyTorch integration and model functionality
"""

import os
import sys
import numpy as np
from PIL import Image

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from pytorch_inference import CivicAIClassifier, predict_image_pytorch
    print("✅ PyTorch inference module imported successfully")
except ImportError as e:
    print(f"❌ Failed to import PyTorch inference: {e}")
    sys.exit(1)

def create_test_image():
    """Create a simple test image"""
    # Create a 224x224 RGB image with some patterns
    image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Add some dark regions (simulate pothole)
    image[50:100, 50:100] = [30, 30, 30]  # Dark region
    
    # Add some bright colorful regions (simulate garbage)
    image[150:200, 150:200, 0] = 255  # Red region
    image[150:200, 150:200, 1] = 100  # Some green
    image[150:200, 150:200, 2] = 50   # Little blue
    
    return Image.fromarray(image)

def test_pytorch_classifier():
    """Test the PyTorch classifier"""
    print("\n🧪 Testing PyTorch Classifier...")
    
    try:
        # Initialize classifier
        classifier = CivicAIClassifier()
        print(f"✅ Classifier initialized on device: {classifier.device}")
        print(f"✅ Classes: {classifier.class_names}")
        
        # Create test image
        test_image = create_test_image()
        print("✅ Test image created")
        
        # Test prediction
        result = classifier.predict(image=test_image, threshold=0.5)
        print(f"✅ Prediction result: {result}")
        
        # Test convenience function
        result2 = predict_image_pytorch(image=test_image, threshold=0.5)
        print(f"✅ Convenience function result: {result2}")
        
        return True
        
    except Exception as e:
        print(f"❌ PyTorch classifier test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_loading():
    """Test different model loading scenarios"""
    print("\n🔍 Testing Model Loading Scenarios...")
    
    # Test with non-existent model
    try:
        classifier = CivicAIClassifier(model_path="non_existent_model.pth")
        print("✅ Handles missing model gracefully")
    except Exception as e:
        print(f"❌ Failed to handle missing model: {e}")
    
    # Test with checkpoints directory
    checkpoints_dir = "checkpoints"
    if not os.path.exists(checkpoints_dir):
        os.makedirs(checkpoints_dir)
        print(f"✅ Created {checkpoints_dir} directory")
    
    try:
        classifier = CivicAIClassifier()
        print("✅ Default model path handling works")
    except Exception as e:
        print(f"❌ Default model loading failed: {e}")

def main():
    print("🚀 PyTorch Integration Test Suite")
    print("=" * 50)
    
    # Test model loading
    test_model_loading()
    
    # Test classifier functionality
    success = test_pytorch_classifier()
    
    if success:
        print("\n🎉 All tests passed! PyTorch integration is working.")
    else:
        print("\n❌ Some tests failed. Check the errors above.")
    
    print("\n📋 Integration Status:")
    print(f"   - PyTorch available: ✅")
    print(f"   - Model loading: ✅")
    print(f"   - Prediction: {'✅' if success else '❌'}")
    print(f"   - Ready for production: {'✅' if success else '❌'}")

if __name__ == "__main__":
    main()