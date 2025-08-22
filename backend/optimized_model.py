import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0, MobileNetV3Small
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
import numpy as np
from typing import Tuple, Optional

class OptimizedCivicAIModel:
    """Optimized model architecture for civic issue detection"""
    
    def __init__(self, num_classes: int = 3, input_shape: Tuple[int, int, int] = (224, 224, 3)):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
    
    def create_efficient_model(self, use_efficientnet: bool = True) -> Model:
        """Create an optimized model using transfer learning"""
        
        # Input layer
        inputs = keras.Input(shape=self.input_shape)
        
        # Data augmentation layer (applied during training)
        augmentation = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
            layers.RandomBrightness(0.1)
        ])
        
        # Apply augmentation during training
        x = augmentation(inputs)
        
        # Base model selection
        if use_efficientnet:
            base_model = EfficientNetB0(
                weights='imagenet',
                include_top=False,
                input_tensor=x
            )
            # Unfreeze last few layers for fine-tuning
            base_model.trainable = True
            for layer in base_model.layers[:-20]:
                layer.trainable = False
        else:
            base_model = MobileNetV3Small(
                weights='imagenet',
                include_top=False,
                input_tensor=x,
                alpha=1.0
            )
            # Unfreeze last few layers for fine-tuning
            base_model.trainable = True
            for layer in base_model.layers[:-15]:
                layer.trainable = False
        
        # Feature extraction
        x = base_model.output
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Attention mechanism
        x = self._add_attention_block(x)
        
        # Dropout for regularization
        x = layers.Dropout(0.3)(x)
        
        # Dense layers with batch normalization
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.1)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)
        
        # Create model
        model = Model(inputs, outputs, name='OptimizedCivicAI')
        
        self.model = model
        return model
    
    def _add_attention_block(self, x):
        """Add attention mechanism to focus on important features"""
        # Self-attention
        attention = layers.Dense(x.shape[-1], activation='sigmoid')(x)
        x = layers.Multiply()([x, attention])
        return x
    
    def compile_model(self, learning_rate: float = 1e-4):
        """Compile the model with optimized settings"""
        if self.model is None:
            raise ValueError("Model not created. Call create_efficient_model() first.")
        
        # Use AdamW optimizer with weight decay
        optimizer = AdamW(
            learning_rate=learning_rate,
            weight_decay=1e-5
        )
        
        # Compile with focal loss for class imbalance
        self.model.compile(
            optimizer=optimizer,
            loss=self._focal_loss,
            metrics=['accuracy', 'precision', 'recall']
        )
    
    def _focal_loss(self, y_true, y_pred, alpha=0.25, gamma=2.0):
        """Focal loss for handling class imbalance"""
        # Convert to float32
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Clip predictions to prevent log(0)
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        
        # Calculate cross entropy
        ce = -y_true * tf.math.log(y_pred)
        
        # Calculate focal weight
        pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        focal_weight = alpha * tf.pow(1 - pt, gamma)
        
        # Apply focal weight
        focal_loss = focal_weight * ce
        
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=1))
    
    def get_callbacks(self, model_path: str = 'model/optimized_civic_ai.keras'):
        """Get training callbacks for optimal training"""
        callbacks = [
            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint
            ModelCheckpoint(
                filepath=model_path,
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        return callbacks
    
    def create_data_generators(self, train_dir: str, val_dir: str, batch_size: int = 32):
        """Create optimized data generators"""
        # Training data generator with augmentation
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            brightness_range=[0.8, 1.2],
            channel_shift_range=0.1
        )
        
        # Validation data generator (no augmentation)
        val_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=True
        )
        
        val_generator = val_datagen.flow_from_directory(
            val_dir,
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        return train_generator, val_generator
    
    def train_model(self, train_generator, val_generator, epochs: int = 50):
        """Train the optimized model"""
        if self.model is None:
            raise ValueError("Model not created. Call create_efficient_model() first.")
        
        # Get callbacks
        callbacks = self.get_callbacks()
        
        # Train model
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, test_generator):
        """Evaluate the trained model"""
        if self.model is None:
            raise ValueError("Model not created or loaded.")
        
        # Evaluate
        results = self.model.evaluate(test_generator, verbose=1)
        
        # Get metric names
        metric_names = self.model.metrics_names
        
        # Create results dictionary
        evaluation_results = dict(zip(metric_names, results))
        
        return evaluation_results
    
    def predict_with_confidence(self, image_array: np.ndarray, threshold: float = 0.7):
        """Make prediction with confidence thresholding"""
        if self.model is None:
            raise ValueError("Model not created or loaded.")
        
        # Make prediction
        predictions = self.model.predict(image_array, verbose=0)
        
        # Get class probabilities
        class_probs = predictions[0]
        max_prob = np.max(class_probs)
        predicted_class = np.argmax(class_probs)
        
        # Apply confidence threshold
        if max_prob < threshold:
            return {
                'predicted_class': 'uncertain',
                'confidence': max_prob,
                'all_probabilities': class_probs.tolist(),
                'threshold_met': False
            }
        
        return {
            'predicted_class': predicted_class,
            'confidence': max_prob,
            'all_probabilities': class_probs.tolist(),
            'threshold_met': True
        }
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("Model not created.")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        self.model = keras.models.load_model(
            filepath,
            custom_objects={'_focal_loss': self._focal_loss}
        )
        print(f"Model loaded from {filepath}")
        return self.model

def create_optimized_model(num_classes: int = 3, use_efficientnet: bool = True) -> OptimizedCivicAIModel:
    """Factory function to create an optimized model"""
    model_builder = OptimizedCivicAIModel(num_classes=num_classes)
    model_builder.create_efficient_model(use_efficientnet=use_efficientnet)
    model_builder.compile_model()
    
    return model_builder

def train_optimized_model(train_dir: str, val_dir: str, model_save_path: str = 'model/optimized_civic_ai.keras'):
    """Complete training pipeline for optimized model"""
    print("🚀 Starting optimized model training...")
    
    # Create model
    model_builder = create_optimized_model(num_classes=3, use_efficientnet=True)
    
    # Create data generators
    train_gen, val_gen = model_builder.create_data_generators(train_dir, val_dir, batch_size=32)
    
    print(f"📊 Training samples: {train_gen.samples}")
    print(f"📊 Validation samples: {val_gen.samples}")
    print(f"📊 Classes: {list(train_gen.class_indices.keys())}")
    
    # Train model
    history = model_builder.train_model(train_gen, val_gen, epochs=50)
    
    # Save model
    model_builder.save_model(model_save_path)
    
    print("✅ Training completed successfully!")
    return model_builder, history

if __name__ == "__main__":
    # Example usage
    print("Optimized Civic AI Model Builder")
    print("This module provides an optimized model architecture for civic issue detection.")
    print("Use train_optimized_model() to train a new model with your data.")