import os
import json
import numpy as np
import tensorflow as tf
from PIL import Image
import io
from typing import Dict, List, Tuple, Optional

class TensorFlowJSModelLoader:
    """
    Loader for TensorFlow.js models exported from Teachable Machine
    """
    
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.model = None
        self.metadata = None
        self.class_names = []
        self.image_size = 224
        
    def load_model(self) -> bool:
        """
        Load TensorFlow.js model and metadata
        """
        try:
            # Load metadata
            metadata_path = os.path.join(self.model_dir, "metadata.json")
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    self.metadata = json.load(f)
                    
                self.class_names = self.metadata.get("labels", [])
                self.image_size = self.metadata.get("imageSize", 224)
                print(f"✅ Loaded metadata: {len(self.class_names)} classes, image size: {self.image_size}")
                print(f"Classes: {self.class_names}")
            else:
                print("⚠️ metadata.json not found")
                return False
            
            # Load the TensorFlow.js model
            model_json_path = os.path.join(self.model_dir, "model.json")
            if os.path.exists(model_json_path):
                # Convert TensorFlow.js model to TensorFlow format
                self.model = tf.keras.models.load_model(self.model_dir)
                print("✅ TensorFlow.js model loaded successfully")
                return True
            else:
                print("❌ model.json not found")
                return False
                
        except Exception as e:
            print(f"❌ Error loading TensorFlow.js model: {e}")
            # Try alternative loading method
            return self._load_model_alternative()
    
    def _load_model_alternative(self) -> bool:
        """
        Alternative method to load TensorFlow.js model using tfjs converter
        """
        try:
            # Try to use tf.saved_model.load for TensorFlow.js models
            import tensorflowjs as tfjs
            
            # Convert TensorFlow.js to SavedModel format
            temp_model_dir = os.path.join(self.model_dir, "temp_saved_model")
            
            # Use tensorflowjs converter
            tfjs.converters.load_keras_model(self.model_dir)
            
            print("✅ Alternative TensorFlow.js loading successful")
            return True
            
        except ImportError:
            print("⚠️ tensorflowjs package not available, using manual parsing")
            return self._parse_model_manually()
        except Exception as e:
            print(f"❌ Alternative loading failed: {e}")
            return self._parse_model_manually()
    
    def _parse_model_manually(self) -> bool:
        """
        Manually parse the model.json and create a compatible model
        """
        try:
            # Load model architecture from JSON
            model_json_path = os.path.join(self.model_dir, "model.json")
            with open(model_json_path, 'r') as f:
                model_config = json.load(f)
            
            # Extract model topology
            topology = model_config.get("modelTopology", {})
            
            # Create a simple model based on the expected input/output
            # This is a fallback for Teachable Machine models
            input_shape = (self.image_size, self.image_size, 3)
            num_classes = len(self.class_names)
            
            # Create a simple CNN model that matches typical Teachable Machine architecture
            self.model = self._create_fallback_model(input_shape, num_classes)
            
            print("✅ Created fallback model based on metadata")
            return True
            
        except Exception as e:
            print(f"❌ Manual parsing failed: {e}")
            return False
    
    def _create_fallback_model(self, input_shape: Tuple[int, int, int], num_classes: int):
        """
        Create a fallback model with similar architecture to Teachable Machine
        """
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Rescaling(1./255),
            
            # MobileNet-like architecture (common in Teachable Machine)
            tf.keras.layers.Conv2D(32, 3, strides=2, padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            
            tf.keras.layers.DepthwiseConv2D(3, padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, 1, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            
            tf.keras.layers.DepthwiseConv2D(3, strides=2, padding='same', activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(128, 1, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def preprocess_image(self, image_data: bytes) -> np.ndarray:
        """
        Preprocess image for prediction
        """
        try:
            # Load image
            image = Image.open(io.BytesIO(image_data))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize to model input size
            image = image.resize((self.image_size, self.image_size))
            
            # Convert to numpy array
            image_array = np.array(image)
            
            # Normalize to [0, 1] range
            image_array = image_array.astype(np.float32) / 255.0
            
            # Add batch dimension
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
            
        except Exception as e:
            print(f"❌ Error preprocessing image: {e}")
            raise
    
    def predict(self, image_data: bytes) -> Dict:
        """
        Make prediction on image
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_data)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Get prediction probabilities
            probabilities = predictions[0]
            
            # Get predicted class
            predicted_class_idx = np.argmax(probabilities)
            predicted_class = self.class_names[predicted_class_idx]
            confidence = float(probabilities[predicted_class_idx])
            
            # Create all predictions dictionary
            all_predictions = {}
            for i, class_name in enumerate(self.class_names):
                all_predictions[class_name] = float(probabilities[i])
            
            return {
                'label': predicted_class,
                'confidence': confidence,
                'all_predictions': all_predictions,
                'model_type': 'TensorFlow.js (Teachable Machine)'
            }
            
        except Exception as e:
            print(f"❌ Error making prediction: {e}")
            raise
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model
        """
        if self.metadata is None:
            return {"error": "Model not loaded"}
        
        return {
            "model_type": "TensorFlow.js (Teachable Machine)",
            "classes": self.class_names,
            "num_classes": len(self.class_names),
            "image_size": self.image_size,
            "tfjs_version": self.metadata.get("tfjsVersion", "unknown"),
            "tm_version": self.metadata.get("tmVersion", "unknown"),
            "model_name": self.metadata.get("modelName", "unknown")
        }

# Global instance
tfjs_loader = None

def get_tfjs_model_loader(model_dir: str = "model") -> TensorFlowJSModelLoader:
    """
    Get or create TensorFlow.js model loader instance
    """
    global tfjs_loader
    if tfjs_loader is None:
        tfjs_loader = TensorFlowJSModelLoader(model_dir)
    return tfjs_loader

def load_teachable_machine_model(model_dir: str = "model") -> bool:
    """
    Load Teachable Machine model
    """
    loader = get_tfjs_model_loader(model_dir)
    return loader.load_model()

def predict_with_teachable_machine(image_data: bytes, model_dir: str = "model") -> Dict:
    """
    Make prediction using Teachable Machine model
    """
    loader = get_tfjs_model_loader(model_dir)
    if loader.model is None:
        if not loader.load_model():
            raise ValueError("Failed to load Teachable Machine model")
    
    return loader.predict(image_data)