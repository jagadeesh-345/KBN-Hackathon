#!/usr/bin/env python3
"""
Enhanced Model Training Script for Civic Issues Classification
Includes data augmentation, improved architecture, and comprehensive evaluation
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from pathlib import Path
import json
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

class EnhancedCivicIssueClassifier:
    def __init__(self, dataset_dir="dataset", model_dir="models"):
        self.dataset_dir = Path(dataset_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        # Model parameters
        self.img_height = 224
        self.img_width = 224
        self.batch_size = 32
        self.num_classes = 3
        self.class_names = ['garbage', 'potholes', 'others']
        
        # Training parameters
        self.epochs = 50
        self.learning_rate = 0.001
        
        self.model = None
        self.history = None
        
    def create_data_generators(self):
        """Create enhanced data generators with augmentation"""
        print("Creating data generators with augmentation...")
        
        # Enhanced data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2],
            channel_shift_range=0.1,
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
        
        return train_generator, validation_generator, test_generator
    
    def create_enhanced_model(self):
        """Create an enhanced CNN model with transfer learning"""
        print("Creating enhanced model with transfer learning...")
        
        # Use EfficientNetB0 as base model
        base_model = keras.applications.EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(self.img_height, self.img_width, 3)
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Add custom classification head
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model = model
        return model
    
    def create_simple_model(self):
        """Create a simple CNN model for cases where transfer learning fails"""
        print("Creating simple CNN model...")
        
        model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(self.img_height, self.img_width, 3)),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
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
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        return callbacks
    
    def train_model(self, use_transfer_learning=True):
        """Train the model"""
        print("Starting model training...")
        
        # Create data generators
        train_gen, val_gen, test_gen = self.create_data_generators()
        
        # Create model
        try:
            if use_transfer_learning:
                self.create_enhanced_model()
            else:
                self.create_simple_model()
        except Exception as e:
            print(f"Transfer learning failed: {e}")
            print("Falling back to simple model...")
            self.create_simple_model()
        
        # Setup callbacks
        callbacks = self.setup_callbacks()
        
        # Print model summary
        print("\nModel Architecture:")
        self.model.summary()
        
        # Train model
        print(f"\nTraining for {self.epochs} epochs...")
        self.history = self.model.fit(
            train_gen,
            epochs=self.epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        # Save final model
        final_model_path = self.model_dir / 'final_model.h5'
        self.model.save(str(final_model_path))
        print(f"Final model saved to: {final_model_path}")
        
        return self.history
    
    def evaluate_model(self):
        """Comprehensive model evaluation"""
        print("\nEvaluating model...")
        
        # Create test generator
        _, _, test_gen = self.create_data_generators()
        
        # Evaluate on test set
        test_loss, test_accuracy, test_precision, test_recall = self.model.evaluate(test_gen, verbose=1)
        
        print(f"\nTest Results:")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Precision: {test_precision:.4f}")
        print(f"Test Recall: {test_recall:.4f}")
        
        # Generate predictions for detailed analysis
        test_gen.reset()
        predictions = self.model.predict(test_gen, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = test_gen.classes
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(true_classes, predicted_classes, target_names=self.class_names))
        
        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        print("\nConfusion Matrix:")
        print(cm)
        
        # Save evaluation results
        results = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_accuracy),
            'test_precision': float(test_precision),
            'test_recall': float(test_recall),
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(true_classes, predicted_classes, target_names=self.class_names, output_dict=True)
        }
        
        results_file = self.model_dir / 'evaluation_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nEvaluation results saved to: {results_file}")
        return results
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        print("Plotting training history...")
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        
        # Precision
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Training Precision')
            axes[1, 0].plot(self.history.history['val_precision'], label='Validation Precision')
            axes[1, 0].set_title('Model Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
        
        # Recall
        if 'recall' in self.history.history:
            axes[1, 1].plot(self.history.history['recall'], label='Training Recall')
            axes[1, 1].plot(self.history.history['val_recall'], label='Validation Recall')
            axes[1, 1].set_title('Model Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
        
        plt.tight_layout()
        
        # Save plot
        plot_file = self.model_dir / 'training_history.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to: {plot_file}")
        
        plt.show()
    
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
            self.train_model(use_transfer_learning=True)
            
            # Evaluate model
            self.evaluate_model()
            
            # Plot training history
            self.plot_training_history()
            
            print("\nTraining pipeline completed successfully!")
            return True
            
        except Exception as e:
            print(f"Training failed: {e}")
            print("Trying with simple model...")
            
            try:
                # Fallback to simple model
                self.train_model(use_transfer_learning=False)
                self.evaluate_model()
                self.plot_training_history()
                
                print("\nTraining completed with simple model!")
                return True
                
            except Exception as e2:
                print(f"Training failed completely: {e2}")
                return False

if __name__ == "__main__":
    # Create trainer
    trainer = EnhancedCivicIssueClassifier()
    
    # Run training
    success = trainer.run_complete_training()
    
    if success:
        print("\nModel training completed successfully!")
        print(f"Models saved in: {trainer.model_dir}")
    else:
        print("\nModel training failed. Please check the dataset and try again.")