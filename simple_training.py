#!/usr/bin/env python3
"""
Simplified Model Training Script for Civic Issues Classification
Avoids problematic dependencies while providing effective training
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from pathlib import Path
import json
from sklearn.metrics import classification_report, confusion_matrix

class SimpleCivicIssueClassifier:
    def __init__(self, dataset_dir="dataset", model_dir="models"):
        self.dataset_dir = Path(dataset_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        # Model parameters
        self.img_height = 224
        self.img_width = 224
        self.batch_size = 16  # Reduced for stability
        self.num_classes = 3
        self.class_names = ['garbage', 'others', 'potholes']  # Alphabetical order
        
        # Training parameters
        self.epochs = 30  # Reduced for faster training
        self.learning_rate = 0.001
        
        self.model = None
        self.history = None
        
    def create_data_generators(self):
        """Create data generators with augmentation"""
        print("Creating data generators...")
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # Only rescaling for validation and test
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_generator = train_datagen.flow_from_directory(
            self.dataset_dir / 'train',
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True,
            seed=42
        )
        
        validation_generator = val_test_datagen.flow_from_directory(
            self.dataset_dir / 'validation',
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False,
            seed=42
        )
        
        test_generator = val_test_datagen.flow_from_directory(
            self.dataset_dir / 'test',
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False,
            seed=42
        )
        
        print(f"Training samples: {train_generator.samples}")
        print(f"Validation samples: {validation_generator.samples}")
        print(f"Test samples: {test_generator.samples}")
        print(f"Class indices: {train_generator.class_indices}")
        
        return train_generator, validation_generator, test_generator
    
    def create_simple_cnn_model(self):
        """Create a simple but effective CNN model"""
        print("Creating simple CNN model...")
        
        model = models.Sequential([
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(self.img_height, self.img_width, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Dense layers
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def setup_callbacks(self):
        """Setup training callbacks"""
        callbacks = [
            ModelCheckpoint(
                filepath=str(self.model_dir / 'best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_accuracy',
                patience=8,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=4,
                min_lr=1e-7,
                verbose=1
            )
        ]
        return callbacks
    
    def train_model(self):
        """Train the model"""
        print("Starting model training...")
        
        # Create data generators
        train_gen, val_gen, test_gen = self.create_data_generators()
        
        # Create model
        self.create_simple_cnn_model()
        
        # Setup callbacks
        callbacks = self.setup_callbacks()
        
        # Print model summary
        print("\nModel Architecture:")
        self.model.summary()
        
        # Calculate steps per epoch
        steps_per_epoch = max(1, train_gen.samples // self.batch_size)
        validation_steps = max(1, val_gen.samples // self.batch_size)
        
        print(f"\nTraining for {self.epochs} epochs...")
        print(f"Steps per epoch: {steps_per_epoch}")
        print(f"Validation steps: {validation_steps}")
        
        # Train model
        self.history = self.model.fit(
            train_gen,
            steps_per_epoch=steps_per_epoch,
            epochs=self.epochs,
            validation_data=val_gen,
            validation_steps=validation_steps,
            callbacks=callbacks,
            verbose=1
        )
        
        # Save final model
        final_model_path = self.model_dir / 'final_model.h5'
        self.model.save(str(final_model_path))
        print(f"Final model saved to: {final_model_path}")
        
        return self.history
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        print("\nEvaluating model...")
        
        # Create test generator
        _, _, test_gen = self.create_data_generators()
        
        # Evaluate on test set
        test_steps = max(1, test_gen.samples // self.batch_size)
        test_loss, test_accuracy = self.model.evaluate(test_gen, steps=test_steps, verbose=1)
        
        print(f"\nTest Results:")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Generate predictions for detailed analysis
        test_gen.reset()
        predictions = self.model.predict(test_gen, steps=test_steps, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        
        # Get true classes (limited to predicted samples)
        true_classes = test_gen.classes[:len(predicted_classes)]
        
        # Classification report
        print("\nClassification Report:")
        report = classification_report(true_classes, predicted_classes, target_names=self.class_names)
        print(report)
        
        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        print("\nConfusion Matrix:")
        print("Predicted:")
        print(f"{'':>12} {'garbage':>8} {'others':>8} {'potholes':>8}")
        for i, true_label in enumerate(self.class_names):
            print(f"{true_label:>8}: {cm[i]}")
        
        # Save evaluation results
        results = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_accuracy),
            'confusion_matrix': cm.tolist(),
            'class_names': self.class_names,
            'total_test_samples': len(predicted_classes)
        }
        
        results_file = self.model_dir / 'evaluation_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nEvaluation results saved to: {results_file}")
        return results
    
    def save_training_history(self):
        """Save training history"""
        if self.history is None:
            print("No training history available")
            return
        
        history_file = self.model_dir / 'training_history.json'
        
        # Convert numpy arrays to lists for JSON serialization
        history_dict = {}
        for key, values in self.history.history.items():
            history_dict[key] = [float(v) for v in values]
        
        with open(history_file, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        print(f"Training history saved to: {history_file}")
        
        # Print final training stats
        final_epoch = len(self.history.history['accuracy']) - 1
        print(f"\nFinal Training Stats (Epoch {final_epoch + 1}):")
        print(f"Training Accuracy: {self.history.history['accuracy'][final_epoch]:.4f}")
        print(f"Validation Accuracy: {self.history.history['val_accuracy'][final_epoch]:.4f}")
        print(f"Training Loss: {self.history.history['loss'][final_epoch]:.4f}")
        print(f"Validation Loss: {self.history.history['val_loss'][final_epoch]:.4f}")
    
    def run_complete_training(self):
        """Run complete training pipeline"""
        print("Starting Complete Training Pipeline")
        print("=" * 50)
        
        # Check if dataset exists
        if not self.dataset_dir.exists():
            print(f"Dataset directory not found: {self.dataset_dir}")
            return False
        
        try:
            # Train model
            self.train_model()
            
            # Save training history
            self.save_training_history()
            
            # Evaluate model
            self.evaluate_model()
            
            print("\nTraining pipeline completed successfully!")
            print(f"Models and results saved in: {self.model_dir}")
            return True
            
        except Exception as e:
            print(f"Training failed: {e}")
            import traceback
            traceback.print_exc()
            return False

if __name__ == "__main__":
    # Create trainer
    trainer = SimpleCivicIssueClassifier()
    
    # Run training
    success = trainer.run_complete_training()
    
    if success:
        print("\nModel training completed successfully!")
        print(f"Models saved in: {trainer.model_dir}")
        print("\nYou can now use the trained model in your application!")
    else:
        print("\nModel training failed. Please check the dataset and try again.")