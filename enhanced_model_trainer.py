import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import EfficientNetB0, ResNet50, MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime
import pickle
from pathlib import Path

class EnhancedModelTrainer:
    def __init__(self, dataset_path="dataset_advanced", model_save_path="enhanced_models"):
        self.dataset_path = dataset_path
        self.model_save_path = model_save_path
        self.img_size = (224, 224)
        self.batch_size = 32
        self.num_classes = 3
        self.class_names = ['garbage', 'potholes', 'others']
        
        # Create model save directory
        os.makedirs(model_save_path, exist_ok=True)
        
        # Set random seeds for reproducibility
        tf.random.set_seed(42)
        np.random.seed(42)
        
        print(f"🚀 Enhanced Model Trainer initialized")
        print(f"📂 Dataset path: {dataset_path}")
        print(f"💾 Models will be saved to: {model_save_path}")
    
    def create_advanced_data_generators(self):
        """Create advanced data generators with comprehensive augmentation"""
        print("🔄 Creating advanced data generators...")
        
        # Training data augmentation - more aggressive
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=25,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.15,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=False,
            brightness_range=[0.7, 1.3],
            channel_shift_range=20,
            fill_mode='nearest',
            # Advanced augmentations
            preprocessing_function=self.advanced_preprocessing
        )
        
        # Validation data - minimal augmentation
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=5,
            brightness_range=[0.9, 1.1]
        )
        
        # Test data - no augmentation
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_generator = train_datagen.flow_from_directory(
            os.path.join(self.dataset_path, 'train'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True,
            seed=42
        )
        
        val_generator = val_datagen.flow_from_directory(
            os.path.join(self.dataset_path, 'validation'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False,
            seed=42
        )
        
        test_generator = test_datagen.flow_from_directory(
            os.path.join(self.dataset_path, 'test'),
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False,
            seed=42
        )
        
        print(f"✅ Data generators created:")
        print(f"  📚 Training samples: {train_generator.samples}")
        print(f"  🔍 Validation samples: {val_generator.samples}")
        print(f"  🧪 Test samples: {test_generator.samples}")
        
        return train_generator, val_generator, test_generator
    
    def advanced_preprocessing(self, image):
        """Advanced preprocessing with noise and blur simulation"""
        # Random noise addition
        if np.random.random() > 0.7:
            noise = np.random.normal(0, 0.02, image.shape)
            image = np.clip(image + noise, 0, 1)
        
        # Random blur simulation
        if np.random.random() > 0.8:
            # Convert to uint8 for cv2 operations
            img_uint8 = (image * 255).astype(np.uint8)
            kernel_size = np.random.choice([3, 5])
            img_uint8 = cv2.GaussianBlur(img_uint8, (kernel_size, kernel_size), 0)
            image = img_uint8.astype(np.float32) / 255.0
        
        # Random contrast adjustment
        if np.random.random() > 0.6:
            contrast_factor = np.random.uniform(0.8, 1.2)
            image = np.clip((image - 0.5) * contrast_factor + 0.5, 0, 1)
        
        return image
    
    def create_efficientnet_model(self, fine_tune=True):
        """Create EfficientNet-based model with transfer learning"""
        print("🏗️ Building EfficientNet model...")
        
        # Load pre-trained EfficientNet
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Add custom classification head
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        if fine_tune:
            # Unfreeze top layers for fine-tuning
            base_model.trainable = True
            # Freeze bottom layers
            for layer in base_model.layers[:-20]:
                layer.trainable = False
        
        return model
    
    def create_resnet_model(self, fine_tune=True):
        """Create ResNet-based model with transfer learning"""
        print("🏗️ Building ResNet model...")
        
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        base_model.trainable = False
        
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        if fine_tune:
            base_model.trainable = True
            for layer in base_model.layers[:-30]:
                layer.trainable = False
        
        return model
    
    def create_mobilenet_model(self, fine_tune=True):
        """Create MobileNet-based model for efficiency"""
        print("🏗️ Building MobileNet model...")
        
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        base_model.trainable = False
        
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        if fine_tune:
            base_model.trainable = True
            for layer in base_model.layers[:-20]:
                layer.trainable = False
        
        return model
    
    def create_ensemble_model(self, models_list):
        """Create ensemble model from multiple trained models"""
        print("🤝 Creating ensemble model...")
        
        # Create input layer
        input_layer = layers.Input(shape=(*self.img_size, 3))
        
        # Get predictions from each model
        model_outputs = []
        for i, model in enumerate(models_list):
            # Make models non-trainable for ensemble
            model.trainable = False
            output = model(input_layer)
            model_outputs.append(output)
        
        # Average the predictions
        if len(model_outputs) > 1:
            ensemble_output = layers.Average()(model_outputs)
        else:
            ensemble_output = model_outputs[0]
        
        ensemble_model = models.Model(inputs=input_layer, outputs=ensemble_output)
        
        return ensemble_model
    
    def get_callbacks(self, model_name):
        """Get comprehensive callbacks for training"""
        callbacks_list = [
            # Early stopping
            callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint
            callbacks.ModelCheckpoint(
                filepath=os.path.join(self.model_save_path, f'{model_name}_best.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            
            # Learning rate reduction
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            ),
            
            # CSV logger
            callbacks.CSVLogger(
                os.path.join(self.model_save_path, f'{model_name}_training_log.csv')
            )
        ]
        
        return callbacks_list
    
    def train_model(self, model, model_name, train_gen, val_gen, epochs=100):
        """Train model with advanced techniques"""
        print(f"🎯 Training {model_name} model...")
        
        # Compile with different optimizers for different phases
        # Phase 1: Feature extraction with higher learning rate
        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-3),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        # Get callbacks
        model_callbacks = self.get_callbacks(model_name)
        
        # Train the model
        history = model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=model_callbacks,
            verbose=1
        )
        
        # Phase 2: Fine-tuning with lower learning rate
        if hasattr(model.layers[0], 'trainable'):
            print(f"🔧 Fine-tuning {model_name} with lower learning rate...")
            
            model.compile(
                optimizer=optimizers.Adam(learning_rate=1e-5),
                loss='categorical_crossentropy',
                metrics=['accuracy', 'precision', 'recall']
            )
            
            # Continue training with fine-tuning
            fine_tune_epochs = 20
            history_fine = model.fit(
                train_gen,
                epochs=epochs + fine_tune_epochs,
                initial_epoch=len(history.history['loss']),
                validation_data=val_gen,
                callbacks=model_callbacks,
                verbose=1
            )
            
            # Combine histories
            for key in history.history.keys():
                history.history[key].extend(history_fine.history[key])
        
        # Save final model
        model.save(os.path.join(self.model_save_path, f'{model_name}_final.h5'))
        
        # Save training history
        with open(os.path.join(self.model_save_path, f'{model_name}_history.pkl'), 'wb') as f:
            pickle.dump(history.history, f)
        
        print(f"✅ {model_name} training completed!")
        return model, history
    
    def evaluate_model(self, model, model_name, test_gen):
        """Comprehensive model evaluation"""
        print(f"📊 Evaluating {model_name} model...")
        
        # Get predictions
        test_gen.reset()
        predictions = model.predict(test_gen, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        
        # Get true labels
        true_classes = test_gen.classes
        
        # Calculate metrics
        accuracy = np.mean(predicted_classes == true_classes)
        
        # Classification report
        report = classification_report(
            true_classes, 
            predicted_classes, 
            target_names=self.class_names,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        
        # Save evaluation results
        evaluation_results = {
            'model_name': model_name,
            'accuracy': float(accuracy),
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'evaluation_date': datetime.now().isoformat()
        }
        
        with open(os.path.join(self.model_save_path, f'{model_name}_evaluation.json'), 'w') as f:
            json.dump(evaluation_results, f, indent=2)
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(self.model_save_path, f'{model_name}_confusion_matrix.png'))
        plt.close()
        
        print(f"📈 {model_name} Evaluation Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision (macro): {report['macro avg']['precision']:.4f}")
        print(f"  Recall (macro): {report['macro avg']['recall']:.4f}")
        print(f"  F1-score (macro): {report['macro avg']['f1-score']:.4f}")
        
        return evaluation_results
    
    def train_all_models(self):
        """Train all model architectures and create ensemble"""
        print("🚀 Starting comprehensive model training...")
        
        # Create data generators
        train_gen, val_gen, test_gen = self.create_advanced_data_generators()
        
        # Define models to train
        model_configs = [
            ('EfficientNet', self.create_efficientnet_model),
            ('ResNet', self.create_resnet_model),
            ('MobileNet', self.create_mobilenet_model)
        ]
        
        trained_models = []
        evaluation_results = []
        
        # Train each model
        for model_name, model_creator in model_configs:
            print(f"\n{'='*50}")
            print(f"Training {model_name}")
            print(f"{'='*50}")
            
            # Create and train model
            model = model_creator(fine_tune=True)
            trained_model, history = self.train_model(
                model, model_name, train_gen, val_gen, epochs=80
            )
            
            # Evaluate model
            eval_results = self.evaluate_model(trained_model, model_name, test_gen)
            
            trained_models.append(trained_model)
            evaluation_results.append(eval_results)
        
        # Create ensemble model
        print(f"\n{'='*50}")
        print("Creating Ensemble Model")
        print(f"{'='*50}")
        
        ensemble_model = self.create_ensemble_model(trained_models)
        ensemble_model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Evaluate ensemble
        ensemble_results = self.evaluate_model(ensemble_model, 'Ensemble', test_gen)
        evaluation_results.append(ensemble_results)
        
        # Save ensemble model
        ensemble_model.save(os.path.join(self.model_save_path, 'ensemble_model.h5'))
        
        # Create summary report
        summary = {
            'training_date': datetime.now().isoformat(),
            'dataset_path': self.dataset_path,
            'models_trained': len(model_configs),
            'evaluation_results': evaluation_results
        }
        
        with open(os.path.join(self.model_save_path, 'training_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n🎉 All models trained successfully!")
        print(f"📊 Summary saved to: {os.path.join(self.model_save_path, 'training_summary.json')}")
        
        # Print final comparison
        print(f"\n📈 Model Performance Comparison:")
        for result in evaluation_results:
            print(f"  {result['model_name']}: {result['accuracy']:.4f} accuracy")
        
        return trained_models, ensemble_model, evaluation_results

if __name__ == "__main__":
    # Initialize trainer
    trainer = EnhancedModelTrainer(
        dataset_path="dataset_advanced",
        model_save_path="enhanced_models"
    )
    
    # Train all models
    models, ensemble, results = trainer.train_all_models()
    
    print("\n✅ Enhanced model training completed!")
    print("🎯 Best performing models are ready for deployment.")