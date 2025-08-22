import json
import os
import numpy as np
from PIL import Image
import io
from typing import Dict, List, Tuple

def load_teachable_machine_metadata(model_dir: str = "model") -> Dict:
    """
    Load metadata from Teachable Machine model
    """
    metadata_path = os.path.join(model_dir, "metadata.json")
    
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return metadata

def preprocess_image_for_teachable_machine(image_data: bytes, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Preprocess image for Teachable Machine model
    """
    # Load image
    image = Image.open(io.BytesIO(image_data))
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize to target size
    image = image.resize(target_size)
    
    # Convert to numpy array and normalize
    image_array = np.array(image, dtype=np.float32)
    image_array = image_array / 255.0  # Normalize to [0, 1]
    
    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)
    
    return image_array

def predict_with_simple_tfjs(image_data: bytes, model_dir: str = "model") -> Dict:
    """
    Simple prediction function that works without TensorFlow.js
    This is a fallback that uses basic image analysis
    """
    try:
        # Load metadata to get class labels
        metadata = load_teachable_machine_metadata(model_dir)
        labels = metadata.get('labels', ['pot Holes', 'Trash', 'Others'])
        
        # Preprocess image
        image_array = preprocess_image_for_teachable_machine(image_data)
        
        # Simple heuristic-based classification (fallback)
        # This is a placeholder - in a real scenario, you'd load the actual model
        image_rgb = image_array[0]  # Remove batch dimension
        
        # Calculate basic image statistics
        mean_brightness = np.mean(image_rgb)
        color_variance = np.var(image_rgb, axis=(0, 1))
        
        # Simple heuristic classification
        if mean_brightness < 0.3:  # Dark images might be potholes
            predicted_class = 'pot Holes'
            confidence = 0.6
        elif np.sum(color_variance) > 0.05:  # High color variance might be trash
            predicted_class = 'Trash'
            confidence = 0.65
        else:
            predicted_class = 'Others'
            confidence = 0.7
        
        # Create probability distribution
        all_predictions = {label: 0.1 for label in labels}
        all_predictions[predicted_class] = confidence
        
        # Normalize probabilities
        total = sum(all_predictions.values())
        all_predictions = {k: v/total for k, v in all_predictions.items()}
        
        return {
            'label': predicted_class,
            'confidence': confidence,
            'all_predictions': all_predictions,
            'method': 'simple_heuristic'
        }
        
    except Exception as e:
        print(f"Simple TFJS prediction failed: {e}")
        # Return default prediction
        return {
            'label': 'Others',
            'confidence': 0.5,
            'all_predictions': {'pot Holes': 0.2, 'Trash': 0.3, 'Others': 0.5},
            'method': 'default_fallback'
        }

def get_model_info(model_dir: str = "model") -> Dict:
    """
    Get information about the model
    """
    try:
        metadata = load_teachable_machine_metadata(model_dir)
        return {
            'model_name': metadata.get('modelName', 'Unknown'),
            'labels': metadata.get('labels', []),
            'image_size': metadata.get('imageSize', 224),
            'version': metadata.get('version', 'Unknown'),
            'platform': metadata.get('platform', 'Unknown')
        }
    except Exception as e:
        return {
            'error': str(e),
            'model_name': 'Error loading model',
            'labels': ['pot Holes', 'Trash', 'Others'],
            'image_size': 224
        }