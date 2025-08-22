import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import json
from datetime import datetime
from pathlib import Path
import logging

class TraditionalCVFeatureExtractor:
    """Extract traditional computer vision features"""
    
    def __init__(self):
        self.feature_names = []
        self.setup_feature_extractors()
    
    def setup_feature_extractors(self):
        """Setup various feature extractors"""
        # SIFT detector for keypoint features
        self.sift = cv2.SIFT_create(nfeatures=100)
        
        # ORB detector for binary features
        self.orb = cv2.ORB_create(nfeatures=100)
        
        # HOG descriptor for shape features
        self.hog = cv2.HOGDescriptor(
            _winSize=(64, 64),
            _blockSize=(16, 16),
            _blockStride=(8, 8),
            _cellSize=(8, 8),
            _nbins=9
        )
        
        # LBP for texture features
        self.lbp_radius = 3
        self.lbp_n_points = 8 * self.lbp_radius
        
        print("🔧 Traditional CV feature extractors initialized")
    
    def extract_color_features(self, image):
        """Extract color-based features"""
        features = []
        
        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # Color histograms
        for i, color_space in enumerate([image, hsv, lab]):
            for channel in range(3):
                hist = cv2.calcHist([color_space], [channel], None, [32], [0, 256])
                features.extend(hist.flatten())
        
        # Color moments (mean, std, skewness)
        for color_space in [image, hsv, lab]:
            for channel in range(3):
                channel_data = color_space[:, :, channel].flatten()
                features.extend([
                    np.mean(channel_data),
                    np.std(channel_data),
                    self._skewness(channel_data)
                ])
        
        return np.array(features)
    
    def extract_texture_features(self, image):
        """Extract texture-based features"""
        features = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # LBP (Local Binary Pattern)
        lbp = self._local_binary_pattern(gray, self.lbp_n_points, self.lbp_radius)
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=self.lbp_n_points + 2, 
                                   range=(0, self.lbp_n_points + 2))
        features.extend(lbp_hist)
        
        # GLCM (Gray Level Co-occurrence Matrix) features
        glcm_features = self._extract_glcm_features(gray)
        features.extend(glcm_features)
        
        # Gabor filter responses
        gabor_features = self._extract_gabor_features(gray)
        features.extend(gabor_features)
        
        return np.array(features)
    
    def extract_shape_features(self, image):
        """Extract shape-based features"""
        features = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Edge density
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features.append(edge_density)
        
        # Contour features
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Largest contour features
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            # Shape descriptors
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                features.append(circularity)
            else:
                features.append(0)
            
            # Aspect ratio
            x, y, w, h = cv2.boundingRect(largest_contour)
            aspect_ratio = float(w) / h if h > 0 else 0
            features.append(aspect_ratio)
            
            # Solidity
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0
            features.append(solidity)
        else:
            features.extend([0, 0, 0])  # Default values when no contours found
        
        # HOG features
        resized = cv2.resize(gray, (64, 64))
        hog_features = self.hog.compute(resized)
        if hog_features is not None:
            features.extend(hog_features.flatten())
        
        return np.array(features)
    
    def extract_keypoint_features(self, image):
        """Extract keypoint-based features"""
        features = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # SIFT features
        sift_kp, sift_desc = self.sift.detectAndCompute(gray, None)
        if sift_desc is not None:
            # Statistical features from SIFT descriptors
            features.extend([
                len(sift_kp),  # Number of keypoints
                np.mean(sift_desc.flatten()),
                np.std(sift_desc.flatten()),
                np.max(sift_desc.flatten()),
                np.min(sift_desc.flatten())
            ])
            # Bag of visual words (simplified)
            sift_hist, _ = np.histogram(sift_desc.flatten(), bins=50)
            features.extend(sift_hist)
        else:
            features.extend([0] * 55)  # Default values
        
        # ORB features
        orb_kp, orb_desc = self.orb.detectAndCompute(gray, None)
        if orb_desc is not None:
            features.extend([
                len(orb_kp),
                np.mean(orb_desc.flatten()),
                np.std(orb_desc.flatten())
            ])
        else:
            features.extend([0, 0, 0])
        
        return np.array(features)
    
    def extract_all_features(self, image):
        """Extract all traditional CV features"""
        # Resize image to standard size
        image = cv2.resize(image, (224, 224))
        
        # Extract different types of features
        color_features = self.extract_color_features(image)
        texture_features = self.extract_texture_features(image)
        shape_features = self.extract_shape_features(image)
        keypoint_features = self.extract_keypoint_features(image)
        
        # Combine all features
        all_features = np.concatenate([
            color_features,
            texture_features,
            shape_features,
            keypoint_features
        ])
        
        return all_features
    
    def _local_binary_pattern(self, image, n_points, radius):
        """Compute Local Binary Pattern"""
        # Simplified LBP implementation
        rows, cols = image.shape
        lbp = np.zeros((rows, cols), dtype=np.uint8)
        
        for i in range(radius, rows - radius):
            for j in range(radius, cols - radius):
                center = image[i, j]
                binary_string = ''
                
                # Sample points around the center
                for k in range(n_points):
                    angle = 2 * np.pi * k / n_points
                    x = int(i + radius * np.cos(angle))
                    y = int(j + radius * np.sin(angle))
                    
                    if 0 <= x < rows and 0 <= y < cols:
                        binary_string += '1' if image[x, y] >= center else '0'
                    else:
                        binary_string += '0'
                
                lbp[i, j] = int(binary_string, 2)
        
        return lbp
    
    def _extract_glcm_features(self, image):
        """Extract GLCM features (simplified)"""
        # Simplified GLCM implementation
        features = []
        
        # Calculate basic texture measures
        # Contrast
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        contrast = np.var(laplacian)
        features.append(contrast)
        
        # Homogeneity (inverse difference moment)
        sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        homogeneity = 1.0 / (1.0 + np.mean(sobel_x**2 + sobel_y**2))
        features.append(homogeneity)
        
        # Energy (uniformity)
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        hist = hist / np.sum(hist)  # Normalize
        energy = np.sum(hist**2)
        features.append(energy)
        
        return features
    
    def _extract_gabor_features(self, image):
        """Extract Gabor filter features"""
        features = []
        
        # Apply Gabor filters with different orientations
        for theta in [0, 45, 90, 135]:
            kernel = cv2.getGaborKernel((21, 21), 5, np.radians(theta), 2*np.pi/3, 0.5, 0, ktype=cv2.CV_32F)
            filtered = cv2.filter2D(image, cv2.CV_8UC3, kernel)
            features.extend([
                np.mean(filtered),
                np.std(filtered)
            ])
        
        return features
    
    def _skewness(self, data):
        """Calculate skewness of data"""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 3)

class EnsembleModelFramework:
    """Ensemble model combining CNN and traditional CV techniques"""
    
    def __init__(self, models_dir='ensemble_models', num_classes=3):
        self.models_dir = models_dir
        self.num_classes = num_classes
        self.class_names = ['garbage', 'potholes', 'others']
        
        # Initialize components
        self.cnn_models = {}
        self.traditional_models = {}
        self.feature_extractor = TraditionalCVFeatureExtractor()
        self.ensemble_weights = {}
        
        # Create directories
        os.makedirs(models_dir, exist_ok=True)
        
        # Setup logging
        self.setup_logging()
        
        print("🤖 Ensemble Model Framework initialized")
    
    def setup_logging(self):
        """Setup logging for ensemble training"""
        log_file = os.path.join(self.models_dir, 'ensemble_training.log')
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def load_cnn_models(self, cnn_models_dir):
        """Load pre-trained CNN models"""
        self.logger.info(f"Loading CNN models from {cnn_models_dir}")
        
        model_files = {
            'EfficientNet': 'efficientnet_model.h5',
            'ResNet': 'resnet_model.h5',
            'MobileNet': 'mobilenet_model.h5'
        }
        
        for model_name, filename in model_files.items():
            model_path = os.path.join(cnn_models_dir, filename)
            if os.path.exists(model_path):
                try:
                    self.cnn_models[model_name] = keras.models.load_model(model_path)
                    self.logger.info(f"✅ Loaded {model_name} from {model_path}")
                except Exception as e:
                    self.logger.warning(f"⚠️ Failed to load {model_name}: {e}")
            else:
                self.logger.warning(f"⚠️ Model file not found: {model_path}")
        
        self.logger.info(f"Loaded {len(self.cnn_models)} CNN models")
    
    def extract_cnn_features(self, images):
        """Extract features from CNN models"""
        cnn_features = {}
        
        for model_name, model in self.cnn_models.items():
            try:
                # Get features from the layer before the final classification
                feature_extractor = keras.Model(
                    inputs=model.input,
                    outputs=model.layers[-2].output  # Second to last layer
                )
                
                features = feature_extractor.predict(images, verbose=0)
                cnn_features[model_name] = features
                
            except Exception as e:
                self.logger.warning(f"Failed to extract features from {model_name}: {e}")
        
        return cnn_features
    
    def extract_traditional_features(self, images):
        """Extract traditional CV features from images"""
        traditional_features = []
        
        for image in images:
            # Convert from normalized float to uint8
            if image.dtype == np.float32 or image.dtype == np.float64:
                image = (image * 255).astype(np.uint8)
            
            # Extract features
            features = self.feature_extractor.extract_all_features(image)
            traditional_features.append(features)
        
        return np.array(traditional_features)
    
    def train_traditional_models(self, X_traditional, y_train):
        """Train traditional ML models on extracted features"""
        self.logger.info("Training traditional ML models...")
        
        # Define traditional models
        models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'SVM': SVC(
                kernel='rbf',
                probability=True,
                random_state=42
            )
        }
        
        # Train each model
        for model_name, model in models.items():
            try:
                self.logger.info(f"Training {model_name}...")
                model.fit(X_traditional, y_train)
                self.traditional_models[model_name] = model
                
                # Save model
                model_path = os.path.join(self.models_dir, f'{model_name.lower()}_model.pkl')
                joblib.dump(model, model_path)
                
                self.logger.info(f"✅ {model_name} trained and saved")
                
            except Exception as e:
                self.logger.error(f"❌ Failed to train {model_name}: {e}")
    
    def create_meta_learner(self, X_meta, y_train):
        """Create meta-learner for ensemble"""
        self.logger.info("Training meta-learner...")
        
        # Use a Random Forest as meta-learner
        meta_learner = RandomForestClassifier(
            n_estimators=50,
            max_depth=5,
            random_state=42
        )
        
        meta_learner.fit(X_meta, y_train)
        self.meta_learner = meta_learner
        
        # Save meta-learner
        meta_path = os.path.join(self.models_dir, 'meta_learner.pkl')
        joblib.dump(meta_learner, meta_path)
        
        self.logger.info("✅ Meta-learner trained and saved")
    
    def train_ensemble(self, train_data_path, validation_data_path=None):
        """Train the complete ensemble model"""
        self.logger.info("🚀 Starting ensemble training...")
        
        # Load training data
        train_generator = keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255
        ).flow_from_directory(
            train_data_path,
            target_size=(224, 224),
            batch_size=32,
            class_mode='categorical',
            shuffle=False
        )
        
        # Get all training data
        X_train = []
        y_train = []
        
        for i in range(len(train_generator)):
            batch_x, batch_y = train_generator[i]
            X_train.extend(batch_x)
            y_train.extend(batch_y)
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        y_train_labels = np.argmax(y_train, axis=1)
        
        self.logger.info(f"Training data shape: {X_train.shape}")
        
        # Extract CNN features
        cnn_features = self.extract_cnn_features(X_train)
        
        # Extract traditional features
        traditional_features = self.extract_traditional_features(X_train)
        
        # Train traditional models
        self.train_traditional_models(traditional_features, y_train_labels)
        
        # Create meta-features for meta-learner
        meta_features = []
        
        # Add CNN predictions
        for model_name, model in self.cnn_models.items():
            predictions = model.predict(X_train, verbose=0)
            meta_features.append(predictions)
        
        # Add traditional model predictions
        for model_name, model in self.traditional_models.items():
            predictions = model.predict_proba(traditional_features)
            meta_features.append(predictions)
        
        # Combine meta-features
        X_meta = np.concatenate(meta_features, axis=1)
        
        # Train meta-learner
        self.create_meta_learner(X_meta, y_train_labels)
        
        # Calculate ensemble weights based on validation performance
        if validation_data_path:
            self.calculate_ensemble_weights(validation_data_path)
        
        # Save ensemble configuration
        self.save_ensemble_config()
        
        self.logger.info("🎉 Ensemble training completed!")
    
    def calculate_ensemble_weights(self, validation_data_path):
        """Calculate optimal weights for ensemble based on validation performance"""
        self.logger.info("Calculating ensemble weights...")
        
        # Load validation data
        val_generator = keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255
        ).flow_from_directory(
            validation_data_path,
            target_size=(224, 224),
            batch_size=32,
            class_mode='categorical',
            shuffle=False
        )
        
        # Get validation data
        X_val = []
        y_val = []
        
        for i in range(len(val_generator)):
            batch_x, batch_y = val_generator[i]
            X_val.extend(batch_x)
            y_val.extend(batch_y)
        
        X_val = np.array(X_val)
        y_val = np.array(y_val)
        y_val_labels = np.argmax(y_val, axis=1)
        
        # Evaluate each model
        model_scores = {}
        
        # CNN models
        for model_name, model in self.cnn_models.items():
            predictions = model.predict(X_val, verbose=0)
            predicted_labels = np.argmax(predictions, axis=1)
            accuracy = np.mean(predicted_labels == y_val_labels)
            model_scores[f'CNN_{model_name}'] = accuracy
        
        # Traditional models
        traditional_features = self.extract_traditional_features(X_val)
        for model_name, model in self.traditional_models.items():
            predictions = model.predict(traditional_features)
            accuracy = np.mean(predictions == y_val_labels)
            model_scores[f'Traditional_{model_name}'] = accuracy
        
        # Calculate weights (higher accuracy = higher weight)
        total_score = sum(model_scores.values())
        self.ensemble_weights = {k: v/total_score for k, v in model_scores.items()}
        
        self.logger.info(f"Ensemble weights: {self.ensemble_weights}")
    
    def predict_ensemble(self, images):
        """Make predictions using the ensemble"""
        if isinstance(images, str):  # Single image path
            image = cv2.imread(images)
            image = cv2.resize(image, (224, 224))
            images = np.array([image]) / 255.0
        elif len(images.shape) == 3:  # Single image array
            images = np.expand_dims(images, axis=0)
        
        # Get predictions from all models
        all_predictions = []
        
        # CNN predictions
        for model_name, model in self.cnn_models.items():
            predictions = model.predict(images, verbose=0)
            all_predictions.append(predictions)
        
        # Traditional model predictions
        traditional_features = self.extract_traditional_features(images)
        for model_name, model in self.traditional_models.items():
            predictions = model.predict_proba(traditional_features)
            all_predictions.append(predictions)
        
        # Combine predictions for meta-learner
        X_meta = np.concatenate(all_predictions, axis=1)
        
        # Meta-learner prediction
        if hasattr(self, 'meta_learner'):
            final_predictions = self.meta_learner.predict_proba(X_meta)
        else:
            # Simple weighted average if no meta-learner
            weighted_predictions = np.zeros((images.shape[0], self.num_classes))
            
            for i, predictions in enumerate(all_predictions):
                weight = list(self.ensemble_weights.values())[i] if self.ensemble_weights else 1.0
                weighted_predictions += weight * predictions
            
            final_predictions = weighted_predictions / len(all_predictions)
        
        return final_predictions
    
    def save_ensemble_config(self):
        """Save ensemble configuration"""
        config = {
            'creation_date': datetime.now().isoformat(),
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'cnn_models': list(self.cnn_models.keys()),
            'traditional_models': list(self.traditional_models.keys()),
            'ensemble_weights': self.ensemble_weights,
            'has_meta_learner': hasattr(self, 'meta_learner')
        }
        
        config_path = os.path.join(self.models_dir, 'ensemble_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Ensemble configuration saved to {config_path}")
    
    def load_ensemble(self, models_dir=None):
        """Load a pre-trained ensemble"""
        if models_dir:
            self.models_dir = models_dir
        
        # Load configuration
        config_path = os.path.join(self.models_dir, 'ensemble_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            self.ensemble_weights = config.get('ensemble_weights', {})
            self.class_names = config.get('class_names', ['garbage', 'potholes', 'others'])
        
        # Load traditional models
        for model_file in os.listdir(self.models_dir):
            if model_file.endswith('_model.pkl') and 'meta_learner' not in model_file:
                model_name = model_file.replace('_model.pkl', '').title()
                model_path = os.path.join(self.models_dir, model_file)
                self.traditional_models[model_name] = joblib.load(model_path)
        
        # Load meta-learner
        meta_path = os.path.join(self.models_dir, 'meta_learner.pkl')
        if os.path.exists(meta_path):
            self.meta_learner = joblib.load(meta_path)
        
        self.logger.info(f"Ensemble loaded from {self.models_dir}")

def main():
    """Example usage of the ensemble framework"""
    # Initialize ensemble
    ensemble = EnsembleModelFramework()
    
    # Load pre-trained CNN models
    ensemble.load_cnn_models('enhanced_models_v2')
    
    # Train ensemble
    ensemble.train_ensemble(
        train_data_path='dataset_enhanced/train',
        validation_data_path='dataset_enhanced/validation'
    )
    
    print("🎉 Ensemble training completed!")

if __name__ == "__main__":
    main()