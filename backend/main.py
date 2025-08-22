from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import io
import os
from datetime import datetime
from typing import List, Optional
import math
from collections import Counter
# import tensorflow as tf  # Commented out to avoid cv2 dependency issues

# Import PyTorch inference module
try:
    from pytorch_inference import get_classifier, predict_image_pytorch
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch inference module not available")

# Import enhanced preprocessing
try:
    from enhanced_preprocessing import get_enhanced_preprocessor
    ENHANCED_PREPROCESSING = True
    print("✅ Enhanced preprocessing module loaded")
except ImportError:
    ENHANCED_PREPROCESSING = False
    print("⚠️ Enhanced preprocessing module not available, using standard preprocessing")

# Import TensorFlow.js model loader
try:
    from simple_tfjs_loader import predict_with_simple_tfjs, get_model_info
    TFJS_AVAILABLE = True
    print("✅ Simple TensorFlow.js model loader available")
except ImportError:
    TFJS_AVAILABLE = False
    print("⚠️ TensorFlow.js model loader not available")

from database import get_db, init_db
from schemas import ComplaintCreate, ComplaintResponse, ComplaintUpdate, PredictionResponse
from crud import create_complaint, get_complaint, get_complaints, update_complaint_status

app = FastAPI(title="Smart Civic Reporter API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model
model = None
pytorch_model = None
tfjs_model_loader = None
labels = []
USE_PYTORCH = False
USE_TFJS = False

@app.on_event("startup")
async def startup_event():
    """Load AI model and initialize database on startup"""
    global model, pytorch_model, tfjs_model_loader, labels, USE_PYTORCH, USE_TFJS
    
    try:
        # First, try to load TensorFlow.js model (Teachable Machine format)
        if TFJS_AVAILABLE:
            try:
                model_info = get_model_info("model")
                if 'error' not in model_info:
                    USE_TFJS = True
                    labels = model_info['labels']
                    tfjs_model_loader = True  # Simple flag to indicate TFJS is available
                    print(f"✅ TensorFlow.js (Teachable Machine) model loaded successfully")
                    print(f"✅ Using TensorFlow.js model with {len(labels)} classes: {labels}")
                    print(f"✅ Model info: {model_info['model_name']} (v{model_info['version']})")
                else:
                    print(f"❌ Failed to load TensorFlow.js model: {model_info['error']}")
                    tfjs_model_loader = None
                    USE_TFJS = False
            except Exception as tfjs_error:
                print(f"❌ Failed to load TensorFlow.js model: {tfjs_error}")
                tfjs_model_loader = None
                USE_TFJS = False
        
        # If TensorFlow.js model failed, try traditional approaches
        if not USE_TFJS:
            # Load class labels first
            labels_path = os.path.join("model", "labels.txt")
            if os.path.exists(labels_path):
                with open(labels_path, 'r') as f:
                    labels = [line.strip().split(' ', 1)[1] for line in f.readlines()]
            else:
                labels = ["Pot Holes", "Garbage", "Other"]
            
            # Try to load the actual Keras model (if TensorFlow is available)
            model_path = os.path.join("model", "my_model.keras")
            if os.path.exists(model_path):
                try:
                    # Try to import tensorflow only when needed
                    import tensorflow as tf
                    model = tf.keras.models.load_model(model_path)
                    print(f"✅ Keras model loaded successfully from {model_path}")
                except ImportError:
                    print("⚠️ TensorFlow not available, skipping Keras model loading")
                    model = None
                except Exception as model_error:
                    print(f"❌ Failed to load Keras model: {model_error}")
                    model = None
            else:
                print(f"⚠️ Model file not found at {model_path}")
                model = None
            
            # If Keras model failed, try PyTorch model
            if model is None and PYTORCH_AVAILABLE:
                try:
                    pytorch_model = get_classifier()
                    USE_PYTORCH = True
                    print("✅ PyTorch model loaded successfully as fallback")
                except Exception as pytorch_error:
                    print(f"❌ Failed to load PyTorch model: {pytorch_error}")
                    pytorch_model = None
                    USE_PYTORCH = False
            
            if model is not None:
                print(f"✅ Using Keras model with {len(labels)} classes: {labels}")
            elif USE_PYTORCH and pytorch_model is not None:
                print(f"✅ Using PyTorch model with {len(labels)} classes: {labels}")
            else:
                print("⚠️ No AI model available, using advanced algorithmic detection")
        
        # Initialize database
        init_db()
        print("✅ Database initialized successfully")
        
    except Exception as e:
        print(f"❌ Error during startup: {e}")
        # Don't raise the error, continue with algorithmic predictions
        model = None
        pytorch_model = None
        tfjs_model_loader = None
        USE_PYTORCH = False
        USE_TFJS = False
        labels = ["Pot Holes", "Garbage", "Other"]
        print("⚠️ Continuing with algorithmic detection due to startup error")

def detect_potholes_fast(image_array):
    """
    Ultra-strict pothole detection with comprehensive validation
    """
    try:
        # Convert to grayscale for analysis
        gray = np.mean(image_array, axis=2).astype(np.uint8)
        
        # Multi-level validation for pothole detection
        pothole_score = 0
        validation_passed = 0
        total_validations = 6
        
        # 1. Road surface validation - check if image contains road-like surface
        road_surface_score = validate_road_surface(gray)
        if road_surface_score > 60:
            validation_passed += 1
            pothole_score += 15
        
        # 2. Dark depression analysis with strict thresholds
        dark_threshold = 60  # Stricter threshold
        very_dark_pixels = np.sum(gray < dark_threshold)
        dark_ratio = very_dark_pixels / (gray.shape[0] * gray.shape[1])
        
        if 0.05 < dark_ratio < 0.3:  # Reasonable dark region size
            validation_passed += 1
            pothole_score += 20
        
        # 3. Edge pattern analysis for road damage
        edges = apply_edge_detection(gray)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        if 0.03 < edge_density < 0.15:  # Moderate edge density
            validation_passed += 1
            pothole_score += 15
        
        # 4. Shape analysis for pothole-like depressions
        shape_score = analyze_pothole_shapes(gray)
        if shape_score > 40:
            validation_passed += 1
            pothole_score += 20
        
        # 5. Depth gradient analysis
        depth_score = analyze_depth_gradients(gray)
        if depth_score > 30:
            validation_passed += 1
            pothole_score += 15
        
        # 6. Context validation - asphalt/concrete surface
        context_score = validate_road_context(image_array)
        if context_score > 50:
            validation_passed += 1
            pothole_score += 15
        
        # Require at least 4 out of 6 validations to pass
        if validation_passed < 4:
            return 10.0  # Very low confidence if validations fail
        
        # Apply strict confidence scaling
        confidence_multiplier = validation_passed / total_validations
        final_score = pothole_score * confidence_multiplier
        
        return min(final_score, 90.0)  # Cap at 90%
        
    except Exception:
        return 5.0  # Very low default score on error

def detect_garbage_fast(image_array):
    """
    Ultra-strict garbage detection with comprehensive material analysis
    """
    try:
        # Multi-level validation for garbage detection
        garbage_score = 0
        validation_passed = 0
        total_validations = 7
        
        # Convert to HSV for better color analysis
        hsv_image = rgb_to_hsv(image_array)
        gray = np.mean(image_array, axis=2).astype(np.uint8)
        
        # 1. Artificial material detection (plastic, packaging)
        artificial_score = detect_artificial_materials(image_array, hsv_image)
        if artificial_score > 60:
            validation_passed += 1
            garbage_score += 20
        
        # 2. Non-natural color analysis
        unnatural_color_score = analyze_unnatural_colors(hsv_image)
        if unnatural_color_score > 50:
            validation_passed += 1
            garbage_score += 15
        
        # 3. Object scatter pattern (garbage is usually scattered)
        scatter_score = analyze_object_scatter(gray)
        if scatter_score > 40:
            validation_passed += 1
            garbage_score += 15
        
        # 4. Texture irregularity (garbage has mixed textures)
        texture_score = analyze_mixed_textures(gray)
        if texture_score > 45:
            validation_passed += 1
            garbage_score += 15
        
        # 5. Size and shape variety validation
        shape_variety_score = analyze_shape_variety(gray)
        if shape_variety_score > 35:
            validation_passed += 1
            garbage_score += 10
        
        # 6. Reflectance pattern analysis (plastic/metal reflection)
        reflectance_score = analyze_garbage_reflectance(image_array)
        if reflectance_score > 40:
            validation_passed += 1
            garbage_score += 15
        
        # 7. Context validation - not road surface
        non_road_score = validate_non_road_context(image_array)
        if non_road_score > 60:
            validation_passed += 1
            garbage_score += 10
        
        # Require at least 5 out of 7 validations to pass for garbage
        if validation_passed < 5:
            return 8.0  # Very low confidence if validations fail
        
        # Apply strict confidence scaling
        confidence_multiplier = validation_passed / total_validations
        final_score = garbage_score * confidence_multiplier
        
        return min(final_score, 88.0)  # Cap at 88%
        
    except Exception:
        return 5.0  # Very low default score on error

def apply_edge_detection(gray_array):
    """
    Simple edge detection using Sobel operator
    """
    # Simple Sobel kernels
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    
    # Apply convolution
    edges_x = convolve_2d(gray_array, sobel_x)
    edges_y = convolve_2d(gray_array, sobel_y)
    
    # Combine gradients
    edges = np.sqrt(edges_x**2 + edges_y**2)
    
    # Simple thresholding
    threshold = np.mean(edges) + np.std(edges)
    edges = (edges > threshold).astype(np.uint8) * 255
    
    return edges

# New validation functions for ultra-strict detection

def validate_road_surface(gray_array):
    """Validate if image contains road-like surface"""
    try:
        # Check for uniform texture typical of asphalt/concrete
        texture_variance = np.var(gray_array)
        mean_intensity = np.mean(gray_array)
        
        # Road surfaces typically have moderate variance and mid-range intensity
        score = 0
        if 50 < mean_intensity < 150:  # Mid-range gray values
            score += 30
        if 200 < texture_variance < 2000:  # Moderate texture variance
            score += 40
        
        return score
    except:
        return 0

def analyze_pothole_shapes(gray_array):
    """Analyze shapes for pothole-like depressions"""
    try:
        # Look for circular/oval dark regions
        binary = (gray_array < 60).astype(np.uint8)
        
        # Simple connected component analysis
        components = label_connected_components(binary)
        unique_labels = np.unique(components)
        
        shape_score = 0
        for label in unique_labels[1:]:  # Skip background (0)
            component = (components == label)
            area = np.sum(component)
            
            if 50 < area < 5000:  # Reasonable pothole size
                # Check circularity
                circularity = calculate_circularity(component)
                if circularity > 0.3:  # Somewhat circular
                    shape_score += 20
        
        return min(shape_score, 80)
    except:
        return 0

def analyze_depth_gradients(gray_array):
    """Analyze depth gradients for depression detection"""
    try:
        # Calculate gradients to find depression patterns
        grad_x = np.gradient(gray_array.astype(float), axis=1)
        grad_y = np.gradient(gray_array.astype(float), axis=0)
        
        # Look for inward gradients (darker center)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        high_gradient_ratio = np.sum(gradient_magnitude > 10) / gradient_magnitude.size
        
        if 0.1 < high_gradient_ratio < 0.4:
            return 60
        elif 0.05 < high_gradient_ratio < 0.6:
            return 30
        return 10
    except:
        return 0

def validate_road_context(image_array):
    """Validate road context from color patterns"""
    try:
        # Check for typical road colors (gray, dark)
        mean_color = np.mean(image_array, axis=(0, 1))
        
        # Road surfaces are typically grayish
        color_diff = np.max(mean_color) - np.min(mean_color)
        
        score = 0
        if color_diff < 30:  # Low color variation (grayish)
            score += 40
        if 60 < np.mean(mean_color) < 120:  # Mid-range intensity
            score += 30
        
        return score
    except:
        return 0

def detect_artificial_materials(image_array, hsv_image):
    """Detect artificial materials like plastic, packaging"""
    try:
        # Check for high saturation (artificial colors)
        high_sat_ratio = np.sum(hsv_image[:, :, 1] > 100) / hsv_image[:, :, 1].size
        
        # Check for bright, unnatural colors
        bright_ratio = np.sum(hsv_image[:, :, 2] > 180) / hsv_image[:, :, 2].size
        
        score = 0
        if high_sat_ratio > 0.15:  # Significant saturated colors
            score += 40
        if bright_ratio > 0.1:  # Bright artificial materials
            score += 30
        
        return score
    except:
        return 0

def analyze_unnatural_colors(hsv_image):
    """Analyze for unnatural color patterns"""
    try:
        # Check hue distribution for unnatural colors
        hue_values = hsv_image[:, :, 0].flatten()
        
        # Count pixels in unnatural hue ranges
        unnatural_hues = 0
        unnatural_hues += np.sum((hue_values > 300) | (hue_values < 60))  # Reds/magentas
        unnatural_hues += np.sum((hue_values > 180) & (hue_values < 240))  # Blues
        
        unnatural_ratio = unnatural_hues / len(hue_values)
        
        if unnatural_ratio > 0.2:
            return 70
        elif unnatural_ratio > 0.1:
            return 40
        return 10
    except:
        return 0

def analyze_object_scatter(gray_array):
    """Analyze scatter patterns typical of garbage"""
    try:
        # Look for multiple disconnected objects
        binary = (gray_array > 100).astype(np.uint8)  # Bright objects
        components = label_connected_components(binary)
        num_objects = len(np.unique(components)) - 1  # Exclude background
        
        if num_objects > 5:  # Multiple scattered objects
            return 60
        elif num_objects > 2:
            return 30
        return 10
    except:
        return 0

def analyze_mixed_textures(gray_array):
    """Analyze texture mixing typical of garbage"""
    try:
        # Calculate local texture variance
        kernel_size = 5
        texture_variance = np.zeros_like(gray_array, dtype=float)
        
        for i in range(kernel_size//2, gray_array.shape[0] - kernel_size//2):
            for j in range(kernel_size//2, gray_array.shape[1] - kernel_size//2):
                patch = gray_array[i-kernel_size//2:i+kernel_size//2+1, 
                                 j-kernel_size//2:j+kernel_size//2+1]
                texture_variance[i, j] = np.var(patch)
        
        high_variance_ratio = np.sum(texture_variance > 500) / texture_variance.size
        
        if high_variance_ratio > 0.3:
            return 70
        elif high_variance_ratio > 0.15:
            return 40
        return 15
    except:
        return 0

def analyze_shape_variety(gray_array):
    """Analyze shape variety in the image"""
    try:
        # Simple edge complexity analysis
        edges = apply_edge_detection(gray_array)
        edge_density = np.sum(edges > 0) / edges.size
        
        if edge_density > 0.2:  # High edge complexity
            return 50
        elif edge_density > 0.1:
            return 30
        return 10
    except:
        return 0

def analyze_garbage_reflectance(image_array):
    """Analyze reflectance patterns of garbage materials"""
    try:
        # Look for bright spots (plastic/metal reflections)
        brightness = np.max(image_array, axis=2)
        very_bright_ratio = np.sum(brightness > 220) / brightness.size
        
        if very_bright_ratio > 0.05:  # Significant bright reflections
            return 60
        elif very_bright_ratio > 0.02:
            return 30
        return 10
    except:
        return 0

def validate_non_road_context(image_array):
    """Validate that image is NOT a road surface"""
    try:
        # Check for non-road characteristics
        color_variance = np.var(image_array, axis=(0, 1))
        mean_variance = np.mean(color_variance)
        
        # Non-road surfaces typically have higher color variance
        if mean_variance > 1000:  # High color variation
            return 70
        elif mean_variance > 500:
            return 40
        return 20
    except:
        return 0

def analyze_image_advanced(image_data: bytes) -> dict:
    """
    Fast and accurate image analysis for pothole and garbage detection with comprehensive validation
    """
    try:
        # Load and preprocess image
        image = Image.open(io.BytesIO(image_data))
        image = image.convert('RGB')
        image = image.resize((224, 224))
        image_array = np.array(image)
        
        # COMPREHENSIVE IMAGE VALIDATION
        validation_result = validate_image_content(image_array)
        print(f"[DEBUG] Image validation: {validation_result}")
        
        if not validation_result['is_valid']:
            print(f"[INFO] Image rejected: {validation_result['reason']}")
            return {
                'primary_class': 'Other',
                'confidence': 95.0,
                'all_predictions': {'Other': 95, 'Pot Holes': 2.5, 'Garbage': 2.5},
                'validation_reason': validation_result['reason']
            }
        
        # AI MODEL PREDICTION (if available)
        ai_prediction = None
        
        # Try TensorFlow.js model first (highest priority)
        if USE_TFJS and tfjs_model_loader is not None:
            try:
                tfjs_result = predict_with_simple_tfjs(image_data, "model")
                ai_prediction = {
                    "label": tfjs_result['label'],
                    "confidence": tfjs_result['confidence'] * 100,  # Convert to percentage
                    "all_predictions": {k: v * 100 for k, v in tfjs_result['all_predictions'].items()},
                    "method": tfjs_result.get('method', 'simple_tfjs')
                }
                print(f"[DEBUG] TensorFlow.js (Simple) prediction: {ai_prediction}")
            except Exception as e:
                print(f"[WARNING] TensorFlow.js prediction failed: {e}")
                ai_prediction = None
        
        # Fallback to PyTorch model
        elif USE_PYTORCH and pytorch_model is not None:
            try:
                # Convert numpy array back to PIL Image for PyTorch
                pil_image = Image.fromarray(image_array.astype('uint8'))
                ai_prediction = predict_image_pytorch(image=pil_image, threshold=0.6)
                print(f"[DEBUG] PyTorch prediction: {ai_prediction}")
            except Exception as e:
                print(f"[WARNING] PyTorch prediction failed: {e}")
                ai_prediction = None
        
        # Fallback to Keras model
        elif model is not None:
            try:
                # Use Keras model if available
                img_array = np.expand_dims(image_array / 255.0, axis=0)
                predictions_raw = model.predict(img_array, verbose=0)
                predicted_class_idx = np.argmax(predictions_raw[0])
                confidence_score = float(predictions_raw[0][predicted_class_idx]) * 100
                
                # Use original class mapping - the model was trained correctly
                predicted_label = labels[predicted_class_idx] if predicted_class_idx < len(labels) else "Other"
                ai_prediction = {"label": predicted_label, "confidence": confidence_score}
                print(f"[DEBUG] Keras prediction (corrected): {ai_prediction}")
            except Exception as e:
                print(f"[WARNING] Keras prediction failed: {e}")
                ai_prediction = None
        
        # ENSEMBLE VOTING SYSTEM - Multiple detection methods
        print("[DEBUG] Running ensemble detection...")
        ensemble_results = run_ensemble_detection(image_array)
        print(f"[DEBUG] Ensemble results: {ensemble_results}")
        
        # COMBINE AI AND ENSEMBLE PREDICTIONS
        if ai_prediction and ai_prediction['confidence'] > 70:
            # High confidence AI prediction takes priority
            primary_class = ai_prediction['label']
            confidence = ai_prediction['confidence']
            # Create probability distribution based on AI prediction
            predictions = {'Other': 10, 'Pot Holes': 10, 'Garbage': 10}
            predictions[primary_class] = confidence
            # Normalize remaining probability
            remaining = 100 - confidence
            for key in predictions:
                if key != primary_class:
                    predictions[key] = remaining / 2
            print(f"[INFO] Using AI prediction: {primary_class} with {confidence:.1f}% confidence")
        else:
            # Use ensemble results
            primary_class = ensemble_results['final_prediction']
            confidence = ensemble_results['confidence']
            predictions = ensemble_results['class_probabilities']
            
            # If AI prediction exists but low confidence, blend with ensemble
            if ai_prediction and ai_prediction['confidence'] > 50:
                ai_class = ai_prediction['label']
                ai_conf = ai_prediction['confidence']
                # Boost ensemble confidence if AI agrees
                if ai_class == primary_class:
                    confidence = min(95, confidence + (ai_conf * 0.2))
                    print(f"[INFO] AI and ensemble agree, boosted confidence to {confidence:.1f}%")
                else:
                    print(f"[INFO] AI disagrees ({ai_class}), using ensemble result")
            
            print(f"[INFO] Final prediction: {primary_class} with {confidence:.1f}% confidence")
        
        return {
            'primary_class': primary_class,
            'confidence': confidence,
            'all_predictions': predictions,
            'ai_prediction': ai_prediction
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error analyzing image: {str(e)}")

def enhance_image_quality(image: Image.Image) -> Image.Image:
    """
    Enhance image quality for better feature detection
    """
    # Enhance contrast
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1.2)
    
    # Enhance sharpness
    enhancer = ImageEnhance.Sharpness(image)
    image = enhancer.enhance(1.1)
    
    # Apply slight noise reduction
    image = image.filter(ImageFilter.MedianFilter(size=3))
    
    return image

def detect_potholes_advanced(image: Image.Image, image_array: np.ndarray) -> dict:
    """
    Advanced pothole detection with multiple validation layers
    """
    gray_image = image.convert('L')
    gray_array = np.array(gray_image)
    
    # Multi-scale edge detection
    edges_fine = apply_advanced_edge_detection(gray_array, scale='fine')
    edges_coarse = apply_advanced_edge_detection(gray_array, scale='coarse')
    
    # Geometric shape analysis for circular/oval depressions
    shape_score = analyze_pothole_geometry(gray_array)
    
    # Depth analysis using shadow patterns
    depth_score = analyze_depth_patterns(gray_array)
    
    # Surface discontinuity detection
    discontinuity_score = detect_surface_discontinuities(gray_array)
    
    # Road surface context analysis
    context_score = analyze_road_context(image_array)
    
    # Combine all features with weighted importance
    feature_scores = {
        'geometry': shape_score,
        'depth': depth_score,
        'discontinuity': discontinuity_score,
        'context': context_score,
        'edges': (np.sum(edges_fine) + np.sum(edges_coarse)) / (2 * 224 * 224) * 100
    }
    
    # Strict validation - all features must contribute
    if all(score > 20 for score in feature_scores.values()):
        confidence = min(sum(feature_scores.values()) / 5, 95.0)
    else:
        confidence = max(feature_scores.values()) * 0.6  # Penalize if not all features present
    
    return {
        'confidence': confidence,
        'features': feature_scores,
        'validation': 'strict_multi_feature'
    }

def detect_garbage_advanced(image: Image.Image, image_array: np.ndarray) -> dict:
    """
    Advanced garbage detection with material and object analysis
    """
    hsv_array = rgb_to_hsv(image_array)
    
    # Advanced material detection
    plastic_score = detect_plastic_materials(hsv_array, image_array)
    metal_score = detect_metallic_objects(hsv_array, image_array)
    organic_score = detect_organic_waste(hsv_array, image_array)
    
    # Object distribution analysis
    scatter_score = analyze_object_scatter_patterns(image_array)
    
    # Texture analysis for garbage materials
    texture_score = analyze_garbage_textures(image_array)
    
    # Environmental context (non-natural objects in natural settings)
    context_score = analyze_environmental_context(image_array)
    
    # Combine material detection scores
    material_scores = {
        'plastic': plastic_score,
        'metal': metal_score,
        'organic': organic_score,
        'scatter': scatter_score,
        'texture': texture_score,
        'context': context_score
    }
    
    # Require multiple material indicators for high confidence
    significant_materials = sum(1 for score in material_scores.values() if score > 30)
    
    if significant_materials >= 3:
        confidence = min(sum(material_scores.values()) / 6, 95.0)
    elif significant_materials >= 2:
        confidence = sum(material_scores.values()) / 6 * 0.8
    else:
        confidence = max(material_scores.values()) * 0.5
    
    return {
        'confidence': confidence,
        'materials': material_scores,
        'validation': 'multi_material_detection'
    }

def analyze_surface_quality(image: Image.Image, image_array: np.ndarray) -> float:
    """
    Analyze general surface quality and defects
    """
    gray_array = np.array(image.convert('L'))
    
    # Analyze surface uniformity
    uniformity_score = analyze_surface_uniformity(gray_array)
    
    # Detect cracks and linear defects
    crack_score = detect_linear_defects(gray_array)
    
    # Analyze overall surface condition
    condition_score = (uniformity_score + crack_score) / 2
    
    # Higher score means more defects (worse surface)
    return min(condition_score, 100.0)

# Helper functions for computer vision algorithms

def apply_advanced_edge_detection(gray_array: np.ndarray, scale: str = 'fine') -> np.ndarray:
    """Apply multi-scale edge detection with enhanced kernels"""
    if scale == 'fine':
        # Fine-scale Sobel kernels
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    else:
        # Coarse-scale kernels for larger features
        sobel_x = np.array([[-1, -1, 0, 1, 1], [-2, -2, 0, 2, 2], [-3, -3, 0, 3, 3], [-2, -2, 0, 2, 2], [-1, -1, 0, 1, 1]])
        sobel_y = np.array([[-1, -2, -3, -2, -1], [-1, -2, -3, -2, -1], [0, 0, 0, 0, 0], [1, 2, 3, 2, 1], [1, 2, 3, 2, 1]])
    
    # Apply convolution
    edges_x = convolve_2d(gray_array, sobel_x)
    edges_y = convolve_2d(gray_array, sobel_y)
    
    # Combine gradients with enhanced magnitude calculation
    edges = np.sqrt(edges_x**2 + edges_y**2)
    
    # Adaptive thresholding
    threshold = np.mean(edges) + 1.5 * np.std(edges)
    edges = (edges > threshold).astype(np.uint8)
    
    return edges

def analyze_pothole_geometry(gray_array: np.ndarray) -> float:
    """Analyze geometric patterns typical of potholes"""
    # Detect circular/elliptical dark regions
    binary = gray_array < (np.mean(gray_array) - 0.5 * np.std(gray_array))
    
    # Find connected components
    labeled = label_connected_components(binary.astype(np.uint8))
    
    geometry_score = 0
    for label_id in range(1, np.max(labeled) + 1):
        component = (labeled == label_id)
        if np.sum(component) > 100:  # Minimum size threshold
            # Analyze shape properties
            circularity = calculate_circularity(component)
            aspect_ratio = calculate_aspect_ratio(component)
            
            # Potholes are roughly circular with moderate aspect ratio
            if circularity > 0.6 and 0.5 < aspect_ratio < 2.0:
                geometry_score += circularity * 30
    
    return min(geometry_score, 100.0)

def analyze_depth_patterns(gray_array: np.ndarray) -> float:
    """Analyze shadow and lighting patterns indicating depth"""
    # Calculate local brightness gradients
    grad_x = np.gradient(gray_array, axis=1)
    grad_y = np.gradient(gray_array, axis=0)
    
    # Look for consistent shadow patterns (darker center, lighter edges)
    depth_indicators = 0
    
    # Analyze in overlapping windows
    for i in range(0, 224-32, 16):
        for j in range(0, 224-32, 16):
            window = gray_array[i:i+32, j:j+32]
            center_brightness = np.mean(window[8:24, 8:24])
            edge_brightness = np.mean(np.concatenate([
                window[0:8, :].flatten(),
                window[24:32, :].flatten(),
                window[:, 0:8].flatten(),
                window[:, 24:32].flatten()
            ]))
            
            # Depth pattern: center darker than edges
            if edge_brightness - center_brightness > 15:
                depth_indicators += 1
    
    return min(depth_indicators * 5, 100.0)

def detect_surface_discontinuities(gray_array: np.ndarray) -> float:
    """Detect surface discontinuities typical of road damage"""
    # Apply Laplacian filter to detect discontinuities
    laplacian_kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
    discontinuities = np.abs(convolve_2d(gray_array, laplacian_kernel))
    
    # Threshold for significant discontinuities
    threshold = np.mean(discontinuities) + 2 * np.std(discontinuities)
    strong_discontinuities = discontinuities > threshold
    
    # Calculate percentage of discontinuous areas
    discontinuity_percentage = np.sum(strong_discontinuities) / (224 * 224) * 100
    
    return min(discontinuity_percentage * 3, 100.0)

def analyze_road_context(image_array: np.ndarray) -> float:
    """Analyze if the image context suggests a road surface"""
    # Convert to grayscale
    gray = np.mean(image_array, axis=2)
    
    # Road surfaces typically have:
    # 1. Relatively uniform base color (asphalt/concrete)
    # 2. Linear features (lane markings, cracks)
    # 3. Specific color ranges
    
    # Check for road-like colors (dark gray to black for asphalt)
    road_color_mask = (gray > 30) & (gray < 120)
    road_color_percentage = np.sum(road_color_mask) / (224 * 224)
    
    # Check for linear features
    linear_score = detect_linear_features(gray)
    
    # Combine context indicators
    context_score = (road_color_percentage * 50 + linear_score * 0.5)
    
    return min(context_score, 100.0)

def detect_linear_features(gray_array: np.ndarray) -> float:
    """Detect linear features like lane markings or cracks"""
    # Horizontal line detection
    h_kernel = np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]])
    # Vertical line detection
    v_kernel = np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]])
    
    h_lines = np.abs(convolve_2d(gray_array, h_kernel))
    v_lines = np.abs(convolve_2d(gray_array, v_kernel))
    
    # Combine line responses
    lines = h_lines + v_lines
    
    # Count significant linear features
    threshold = np.mean(lines) + 2 * np.std(lines)
    linear_pixels = np.sum(lines > threshold)
    
    return (linear_pixels / (224 * 224)) * 100

def calculate_circularity(binary_component: np.ndarray) -> float:
    """Calculate circularity of a binary component"""
    # Find contour points
    contour_points = find_contour_points(binary_component)
    if len(contour_points) < 10:
        return 0.0
    
    # Calculate area and perimeter
    area = np.sum(binary_component)
    perimeter = len(contour_points)
    
    if perimeter == 0:
        return 0.0
    
    # Circularity = 4π * area / perimeter²
    circularity = (4 * np.pi * area) / (perimeter * perimeter)
    return min(circularity, 1.0)

def calculate_aspect_ratio(binary_component: np.ndarray) -> float:
    """Calculate aspect ratio of a binary component"""
    # Find bounding box
    rows, cols = np.where(binary_component)
    if len(rows) == 0:
        return 1.0
    
    min_row, max_row = np.min(rows), np.max(rows)
    min_col, max_col = np.min(cols), np.max(cols)
    
    height = max_row - min_row + 1
    width = max_col - min_col + 1
    
    if height == 0:
        return float('inf')
    
    return width / height

def find_contour_points(binary_component: np.ndarray) -> list:
    """Find contour points of a binary component"""
    contour_points = []
    h, w = binary_component.shape
    
    for i in range(1, h-1):
        for j in range(1, w-1):
            if binary_component[i, j] == 1:
                # Check if it's a boundary point
                neighbors = [
                    binary_component[i-1, j], binary_component[i+1, j],
                    binary_component[i, j-1], binary_component[i, j+1]
                ]
                if 0 in neighbors:
                    contour_points.append((i, j))
    
    return contour_points

def convolve_2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Simple 2D convolution"""
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    
    # Pad image
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    result = np.zeros_like(image, dtype=np.float32)
    
    for i in range(h):
        for j in range(w):
            result[i, j] = np.sum(padded[i:i+kh, j:j+kw] * kernel)
    
    return result

def detect_dark_regions(gray_array: np.ndarray) -> float:
    """Detect dark circular regions typical of potholes"""
    # Find dark pixels (below mean - std)
    threshold = np.mean(gray_array) - np.std(gray_array)
    dark_mask = gray_array < threshold
    
    # Calculate percentage of dark pixels
    dark_percentage = np.sum(dark_mask) / (224 * 224)
    
    return dark_percentage

def analyze_texture_roughness(gray_array: np.ndarray) -> float:
    """Analyze texture roughness using local variance"""
    # Calculate local variance in 8x8 blocks
    roughness_scores = []
    
    for i in range(0, 224-8, 8):
        for j in range(0, 224-8, 8):
            block = gray_array[i:i+8, j:j+8]
            variance = np.var(block)
            roughness_scores.append(variance)
    
    # High variance indicates rough texture
    return np.mean(roughness_scores) / 255.0 * 100

def rgb_to_hsv(rgb_array: np.ndarray) -> np.ndarray:
    """Convert RGB to HSV color space with proper error handling"""
    rgb_normalized = rgb_array / 255.0
    r, g, b = rgb_normalized[:,:,0], rgb_normalized[:,:,1], rgb_normalized[:,:,2]
    
    max_val = np.maximum(np.maximum(r, g), b)
    min_val = np.minimum(np.minimum(r, g), b)
    diff = max_val - min_val
    
    # Value
    v = max_val
    
    # Saturation - handle division by zero
    s = np.where(max_val > 1e-10, diff / max_val, 0)
    
    # Hue - handle division by zero
    h = np.zeros_like(max_val)
    mask = diff > 1e-10  # Only process where diff is not zero
    
    # Safe division with mask
    r_mask = mask & (max_val == r)
    g_mask = mask & (max_val == g)
    b_mask = mask & (max_val == b)
    
    if np.any(r_mask):
        h[r_mask] = (60 * ((g[r_mask] - b[r_mask]) / diff[r_mask]) % 360)
    if np.any(g_mask):
        h[g_mask] = (60 * ((b[g_mask] - r[g_mask]) / diff[g_mask]) + 120)
    if np.any(b_mask):
        h[b_mask] = (60 * ((r[b_mask] - g[b_mask]) / diff[b_mask]) + 240)
    
    # Ensure hue is in [0, 360) range
    h = h % 360
    
    return np.stack([h, s, v], axis=2)

def detect_plastic_materials(hsv_array: np.ndarray, rgb_array: np.ndarray) -> float:
    """Detect plastic materials with advanced color and reflection analysis"""
    h, s, v = hsv_array[:,:,0], hsv_array[:,:,1], hsv_array[:,:,2]
    
    plastic_indicators = 0
    
    # Plastic bags (white/translucent)
    plastic_bag_mask = (s < 0.2) & (v > 0.8)
    plastic_indicators += np.sum(plastic_bag_mask) / (224 * 224) * 40
    
    # Colored plastic (bottles, containers)
    colored_plastic_mask = (s > 0.7) & (v > 0.5) & (
        ((h > 200) & (h < 260)) |  # Blue plastics
        ((h > 100) & (h < 140)) |  # Green plastics
        ((h > 0) & (h < 30))       # Red plastics
    )
    plastic_indicators += np.sum(colored_plastic_mask) / (224 * 224) * 35
    
    # Reflection analysis for plastic surfaces
    reflection_score = analyze_plastic_reflections(rgb_array)
    plastic_indicators += reflection_score * 0.25
    
    return min(plastic_indicators, 100.0)

def detect_metallic_objects(hsv_array: np.ndarray, rgb_array: np.ndarray) -> float:
    """Detect metallic objects like cans and containers"""
    h, s, v = hsv_array[:,:,0], hsv_array[:,:,1], hsv_array[:,:,2]
    
    metallic_score = 0
    
    # Aluminum cans (low saturation, medium-high value)
    aluminum_mask = (s < 0.15) & (v > 0.4) & (v < 0.85)
    metallic_score += np.sum(aluminum_mask) / (224 * 224) * 30
    
    # Metallic reflections and highlights
    reflection_score = analyze_metallic_reflections(rgb_array)
    metallic_score += reflection_score * 0.4
    
    # Edge characteristics of metallic objects
    edge_score = analyze_metallic_edges(rgb_array)
    metallic_score += edge_score * 0.3
    
    return min(metallic_score, 100.0)

def detect_organic_waste(hsv_array: np.ndarray, rgb_array: np.ndarray) -> float:
    """Detect organic waste materials"""
    h, s, v = hsv_array[:,:,0], hsv_array[:,:,1], hsv_array[:,:,2]
    
    organic_score = 0
    
    # Brown/decomposing organic matter
    brown_mask = (h > 15) & (h < 45) & (s > 0.3) & (v < 0.7)
    organic_score += np.sum(brown_mask) / (224 * 224) * 25
    
    # Green organic waste
    green_mask = (h > 80) & (h < 120) & (s > 0.4)
    organic_score += np.sum(green_mask) / (224 * 224) * 20
    
    # Texture analysis for organic materials
    texture_score = analyze_organic_texture(rgb_array)
    organic_score += texture_score * 0.3
    
    return min(organic_score, 100.0)

def analyze_object_scatter_patterns(image_array: np.ndarray) -> float:
    """Analyze scatter patterns typical of garbage accumulation"""
    gray = np.mean(image_array, axis=2)
    
    # Create binary image using adaptive thresholding
    threshold = np.mean(gray)
    binary = (gray > threshold).astype(np.uint8)
    
    # Find connected components
    labeled = label_connected_components(binary)
    num_objects = np.max(labeled)
    
    if num_objects < 5:
        return 0.0
    
    # Analyze object distribution
    object_sizes = []
    for label_id in range(1, num_objects + 1):
        size = np.sum(labeled == label_id)
        if size > 20:  # Filter noise
            object_sizes.append(size)
    
    if len(object_sizes) < 3:
        return 0.0
    
    # Garbage typically has varied object sizes
    size_variance = np.var(object_sizes) / np.mean(object_sizes) if np.mean(object_sizes) > 0 else 0
    
    # More objects with high size variance indicates scattered garbage
    scatter_score = min(len(object_sizes) * 5 + size_variance * 10, 100.0)
    
    return scatter_score

def analyze_garbage_textures(image_array: np.ndarray) -> float:
    """Analyze textures typical of garbage materials"""
    gray = np.mean(image_array, axis=2)
    
    # Calculate local texture features
    texture_score = 0
    
    # High frequency texture (crumpled materials)
    high_freq = analyze_high_frequency_texture(gray)
    texture_score += high_freq * 0.4
    
    # Irregular texture patterns
    irregularity = analyze_texture_irregularity(gray)
    texture_score += irregularity * 0.6
    
    return min(texture_score, 100.0)

def analyze_environmental_context(image_array: np.ndarray) -> float:
    """Analyze environmental context for garbage detection"""
    # Look for unnatural objects in natural settings
    # This is a simplified version - in practice would use more sophisticated analysis
    
    # Analyze color distribution
    color_variance = np.var(image_array, axis=(0,1))
    avg_color_variance = np.mean(color_variance)
    
    # High color variance often indicates mixed materials (garbage)
    context_score = min(avg_color_variance / 10, 100.0)
    
    return context_score

def analyze_plastic_reflections(rgb_array: np.ndarray) -> float:
    """Analyze reflection patterns typical of plastic materials"""
    # Convert to grayscale for reflection analysis
    gray = np.mean(rgb_array, axis=2)
    
    # Find bright spots (reflections)
    bright_threshold = np.mean(gray) + 2 * np.std(gray)
    bright_spots = gray > bright_threshold
    
    # Plastic reflections are typically small and scattered
    reflection_percentage = np.sum(bright_spots) / (224 * 224)
    
    return min(reflection_percentage * 200, 100.0)

def analyze_metallic_reflections(rgb_array: np.ndarray) -> float:
    """Analyze metallic reflection patterns"""
    gray = np.mean(rgb_array, axis=2)
    
    # Metallic surfaces have characteristic highlight patterns
    highlight_threshold = np.mean(gray) + 1.5 * np.std(gray)
    highlights = gray > highlight_threshold
    
    # Analyze highlight distribution
    highlight_percentage = np.sum(highlights) / (224 * 224)
    
    return min(highlight_percentage * 150, 100.0)

def analyze_metallic_edges(rgb_array: np.ndarray) -> float:
    """Analyze edge characteristics of metallic objects"""
    gray = np.mean(rgb_array, axis=2)
    
    # Apply edge detection
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    
    edges_x = convolve_2d(gray, sobel_x)
    edges_y = convolve_2d(gray, sobel_y)
    edges = np.sqrt(edges_x**2 + edges_y**2)
    
    # Metallic objects often have sharp, well-defined edges
    sharp_edges = edges > (np.mean(edges) + 2 * np.std(edges))
    edge_percentage = np.sum(sharp_edges) / (224 * 224)
    
    return min(edge_percentage * 100, 100.0)

def analyze_organic_texture(rgb_array: np.ndarray) -> float:
    """Analyze texture patterns of organic materials"""
    gray = np.mean(rgb_array, axis=2)
    
    # Organic materials often have irregular, non-uniform textures
    texture_variance = 0
    
    # Analyze texture in small blocks
    for i in range(0, 224-16, 16):
        for j in range(0, 224-16, 16):
            block = gray[i:i+16, j:j+16]
            block_variance = np.var(block)
            texture_variance += block_variance
    
    avg_texture_variance = texture_variance / ((224//16) * (224//16))
    
    return min(avg_texture_variance / 100, 100.0)

def analyze_high_frequency_texture(gray_array: np.ndarray) -> float:
    """Analyze high frequency texture components"""
    # Apply high-pass filter
    high_pass_kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
    high_freq = np.abs(convolve_2d(gray_array, high_pass_kernel))
    
    # Calculate energy in high frequency components
    high_freq_energy = np.sum(high_freq**2) / (224 * 224)
    
    return min(high_freq_energy / 1000, 100.0)

def analyze_texture_irregularity(gray_array: np.ndarray) -> float:
    """Analyze irregularity in texture patterns"""
    # Calculate local standard deviation
    irregularity_scores = []
    
    for i in range(0, 224-8, 8):
        for j in range(0, 224-8, 8):
            block = gray_array[i:i+8, j:j+8]
            std_dev = np.std(block)
            irregularity_scores.append(std_dev)
    
    # High variance in local standard deviations indicates irregularity
    irregularity = np.var(irregularity_scores)
    
    return min(irregularity / 10, 100.0)

def detect_irregular_shapes(image_array: np.ndarray) -> float:
    """Detect irregular shapes typical of scattered garbage"""
    gray = np.mean(image_array, axis=2)
    
    # Apply threshold to create binary image
    threshold = np.mean(gray)
    binary = (gray > threshold).astype(np.uint8)
    
    # Count connected components (objects)
    labeled = label_connected_components(binary)
    num_objects = np.max(labeled)
    
    # More scattered objects suggest garbage
    if num_objects > 10:
        return min(num_objects * 5, 100.0)
    
    return num_objects * 10

def label_connected_components(binary_image: np.ndarray) -> np.ndarray:
    """Simple connected component labeling"""
    labeled = np.zeros_like(binary_image, dtype=np.int32)
    label = 1
    
    for i in range(1, binary_image.shape[0]-1):
        for j in range(1, binary_image.shape[1]-1):
            if binary_image[i, j] == 1 and labeled[i, j] == 0:
                flood_fill(binary_image, labeled, i, j, label)
                label += 1
    
    return labeled

def flood_fill(binary_image: np.ndarray, labeled: np.ndarray, x: int, y: int, label: int):
    """Iterative flood fill algorithm for connected components to avoid stack overflow"""
    stack = [(x, y)]
    h, w = binary_image.shape
    
    while stack:
        cx, cy = stack.pop()
        
        if (cx < 0 or cx >= h or cy < 0 or cy >= w or
            binary_image[cx, cy] == 0 or labeled[cx, cy] != 0):
            continue
        
        labeled[cx, cy] = label
        
        # Add 4-connected neighbors to stack
        stack.extend([(cx+1, cy), (cx-1, cy), (cx, cy+1), (cx, cy-1)])

def run_ensemble_detection(image_array: np.ndarray) -> dict:
    """
    Ensemble voting system combining multiple detection methods
    """
    try:
        # Method 1: Fast detection algorithms
        pothole_score_1 = detect_potholes_fast(image_array)
        garbage_score_1 = detect_garbage_fast(image_array)
        print(f"[DEBUG] Fast detection - Pothole: {pothole_score_1:.1f}, Garbage: {garbage_score_1:.1f}")
        
        # Method 2: Ultra-strict detection algorithms
        pothole_score_2 = detect_potholes_ultra_strict(image_array)
        garbage_score_2 = detect_garbage_ultra_strict(image_array)
        print(f"[DEBUG] Ultra-strict detection - Pothole: {pothole_score_2:.1f}, Garbage: {garbage_score_2:.1f}")
        
        # Method 3: Color-based detection
        pothole_score_3 = detect_potholes_color_based(image_array)
        garbage_score_3 = detect_garbage_color_based(image_array)
        print(f"[DEBUG] Color-based detection - Pothole: {pothole_score_3:.1f}, Garbage: {garbage_score_3:.1f}")
        
        # Collect all votes
        pothole_votes = [pothole_score_1, pothole_score_2, pothole_score_3]
        garbage_votes = [garbage_score_1, garbage_score_2, garbage_score_3]
        print(f"[DEBUG] All pothole votes: {pothole_votes}")
        print(f"[DEBUG] All garbage votes: {garbage_votes}")
        
        # Ensemble voting with weighted average
        weights = [0.4, 0.4, 0.2]  # Give more weight to strict algorithms
        
        final_pothole_score = sum(score * weight for score, weight in zip(pothole_votes, weights))
        final_garbage_score = sum(score * weight for score, weight in zip(garbage_votes, weights))
        print(f"[DEBUG] Weighted scores - Pothole: {final_pothole_score:.1f}, Garbage: {final_garbage_score:.1f}")
        
        # Consensus requirement - at least 2 methods must agree
        pothole_consensus = sum(1 for score in pothole_votes if score > 60)
        garbage_consensus = sum(1 for score in garbage_votes if score > 60)
        print(f"[DEBUG] Consensus votes - Pothole: {pothole_consensus}/3, Garbage: {garbage_consensus}/3")
        
        # High confidence threshold
        min_confidence = 70.0
        
        # Final decision with consensus validation
        if (final_pothole_score >= min_confidence and 
            final_pothole_score > final_garbage_score and 
            pothole_consensus >= 2):
            
            return {
                'final_prediction': 'Pot Holes',
                'confidence': min(final_pothole_score, 95.0),
                'class_probabilities': {
                    'Pot Holes': final_pothole_score,
                    'Garbage': 100 - final_pothole_score,
                    'Other': 0
                },
                'consensus_votes': {'pothole': pothole_consensus, 'garbage': garbage_consensus}
            }
            
        elif (final_garbage_score >= min_confidence and 
              final_garbage_score > final_pothole_score and 
              garbage_consensus >= 2):
            
            return {
                'final_prediction': 'Garbage',
                'confidence': min(final_garbage_score, 95.0),
                'class_probabilities': {
                    'Garbage': final_garbage_score,
                    'Pot Holes': 100 - final_garbage_score,
                    'Other': 0
                },
                'consensus_votes': {'pothole': pothole_consensus, 'garbage': garbage_consensus}
            }
        else:
            # No consensus or low confidence - classify as Other
            return {
                'final_prediction': 'Other',
                'confidence': 80.0,
                'class_probabilities': {
                    'Other': 70,
                    'Pot Holes': 15,
                    'Garbage': 15
                },
                'consensus_votes': {'pothole': pothole_consensus, 'garbage': garbage_consensus}
            }
            
    except Exception as e:
        print(f"[ERROR] Ensemble detection failed: {str(e)}")
        print("[INFO] Activating fallback classification system...")
        
        # FALLBACK CLASSIFICATION SYSTEM
        return run_fallback_classification(image_array)

def run_fallback_classification(image_array: np.ndarray) -> dict:
    """
    Fallback classification system for edge cases and error recovery
    """
    try:
        print("[DEBUG] Running fallback classification...")
        
        # Basic image statistics
        mean_brightness = np.mean(image_array)
        color_variance = np.var(image_array)
        
        print(f"[DEBUG] Image stats - Brightness: {mean_brightness:.1f}, Variance: {color_variance:.1f}")
        
        # Simple heuristic-based classification
        if mean_brightness < 50 and color_variance > 200:
            # Dark with high variance - likely pothole
            print("[DEBUG] Fallback: Dark + high variance -> Pothole")
            return {
                'final_prediction': 'Pot Holes',
                'confidence': 65.0,
                'class_probabilities': {'Pot Holes': 65, 'Garbage': 20, 'Other': 15},
                'fallback_reason': 'Dark image with high variance'
            }
        elif mean_brightness > 120 and color_variance > 500:
            # Bright with very high variance - likely garbage
            print("[DEBUG] Fallback: Bright + very high variance -> Garbage")
            return {
                'final_prediction': 'Garbage',
                'confidence': 65.0,
                'class_probabilities': {'Garbage': 65, 'Pot Holes': 20, 'Other': 15},
                'fallback_reason': 'Bright image with very high variance'
            }
        elif color_variance < 100:
            # Low variance - likely uniform surface (Other)
            print("[DEBUG] Fallback: Low variance -> Other")
            return {
                'final_prediction': 'Other',
                'confidence': 75.0,
                'class_probabilities': {'Other': 75, 'Pot Holes': 12.5, 'Garbage': 12.5},
                'fallback_reason': 'Uniform surface with low variance'
            }
        else:
            # Uncertain case - try basic color analysis
            hsv = rgb_to_hsv(image_array)
            avg_saturation = np.mean(hsv[:,:,1])
            
            if avg_saturation > 0.3:
                print("[DEBUG] Fallback: High saturation -> Garbage")
                return {
                    'final_prediction': 'Garbage',
                    'confidence': 60.0,
                    'class_probabilities': {'Garbage': 60, 'Other': 25, 'Pot Holes': 15},
                    'fallback_reason': 'High color saturation'
                }
            else:
                print("[DEBUG] Fallback: Low saturation -> Pothole")
                return {
                    'final_prediction': 'Pot Holes',
                    'confidence': 60.0,
                    'class_probabilities': {'Pot Holes': 60, 'Other': 25, 'Garbage': 15},
                    'fallback_reason': 'Low color saturation (road-like)'
                }
                
    except Exception as e:
        print(f"[ERROR] Fallback classification failed: {str(e)}")
        # Ultimate fallback - conservative classification
        return {
            'final_prediction': 'Other',
            'confidence': 50.0,
            'class_probabilities': {'Other': 50, 'Pot Holes': 25, 'Garbage': 25},
            'fallback_reason': 'Ultimate fallback due to system error'
        }

def detect_potholes_color_based(image_array: np.ndarray) -> float:
    """
    Color-based pothole detection method
    """
    try:
        # Convert to different color spaces
        gray = np.mean(image_array, axis=2)
        hsv = rgb_to_hsv(image_array)
        
        # Look for dark, low-saturation areas (typical of asphalt potholes)
        dark_mask = gray < 80
        low_sat_mask = hsv[:,:,1] < 0.3
        pothole_candidates = dark_mask & low_sat_mask
        
        candidate_ratio = np.sum(pothole_candidates) / (224 * 224)
        
        if candidate_ratio > 0.1:
            return min(candidate_ratio * 400, 90)
        return candidate_ratio * 200
        
    except:
        return 0

def detect_garbage_color_based(image_array: np.ndarray) -> float:
    """
    Color-based garbage detection method
    """
    try:
        hsv = rgb_to_hsv(image_array)
        
        # Look for bright, saturated colors (typical of garbage/litter)
        bright_mask = np.mean(image_array, axis=2) > 120
        saturated_mask = hsv[:,:,1] > 0.4
        garbage_candidates = bright_mask & saturated_mask
        
        candidate_ratio = np.sum(garbage_candidates) / (224 * 224)
        
        if candidate_ratio > 0.05:
            return min(candidate_ratio * 600, 90)
        return candidate_ratio * 300
        
    except:
        return 0

def detect_potholes_ultra_strict(image_array: np.ndarray) -> float:
    """
    Ultra-strict pothole detection with very high confidence requirements
    """
    try:
        gray = np.mean(image_array, axis=2).astype(np.uint8)
        
        # Ultra-strict validation requirements
        validation_score = 0
        required_validations = 0
        
        # 1. Road surface validation (must pass)
        road_score = validate_road_surface(gray)
        if road_score > 70:  # Very strict threshold
            validation_score += 25
            required_validations += 1
        
        # 2. Dark depression analysis (must pass)
        dark_threshold = 50  # Very strict dark threshold
        dark_pixels = np.sum(gray < dark_threshold)
        dark_ratio = dark_pixels / (gray.shape[0] * gray.shape[1])
        
        if 0.08 < dark_ratio < 0.25:  # Strict size requirements
            validation_score += 25
            required_validations += 1
        
        # 3. Shape analysis (must pass)
        shape_score = analyze_pothole_shapes(gray)
        if shape_score > 60:  # Very strict shape requirements
            validation_score += 25
            required_validations += 1
        
        # 4. Context validation (must pass)
        context_score = validate_road_context(image_array)
        if context_score > 70:  # Very strict context requirements
            validation_score += 25
            required_validations += 1
        
        # Ultra-strict requirement: ALL validations must pass
        if required_validations < 4:
            return 5.0  # Very low confidence if any validation fails
        
        # Additional strict checks
        edge_score = analyze_depth_gradients(gray)
        if edge_score < 40:
            return 10.0  # Insufficient edge features
        
        # Final ultra-strict score
        final_score = min(validation_score + edge_score * 0.5, 95.0)
        return final_score if final_score > 80 else 15.0  # High threshold or very low
        
    except Exception:
        return 5.0

def detect_garbage_ultra_strict(image_array: np.ndarray) -> float:
    """
    Ultra-strict garbage detection with very high confidence requirements
    """
    try:
        # Multi-layer ultra-strict validation
        validation_score = 0
        required_validations = 0
        
        # 1. Color variety analysis (must pass)
        color_variance = analyze_color_variety(image_array)
        if color_variance > 60:  # Very strict color variety requirement
            validation_score += 25
            required_validations += 1
        
        # 2. Texture complexity (must pass)
        gray = np.mean(image_array, axis=2)
        texture_score = analyze_texture_complexity(gray)
        if texture_score > 50:  # Very strict texture requirement
            validation_score += 25
            required_validations += 1
        
        # 3. Shape irregularity (must pass)
        shape_score = detect_irregular_shapes(image_array)
        if shape_score > 40:  # Very strict irregularity requirement
            validation_score += 25
            required_validations += 1
        
        # 4. Reflectance patterns (must pass)
        reflectance_score = analyze_garbage_reflectance(image_array)
        if reflectance_score > 40:  # Very strict reflectance requirement
            validation_score += 25
            required_validations += 1
        
        # Ultra-strict requirement: ALL validations must pass
        if required_validations < 4:
            return 5.0  # Very low confidence if any validation fails
        
        # Additional strict checks
        brightness_variance = np.var(np.mean(image_array, axis=2))
        if brightness_variance < 300:
            return 10.0  # Insufficient brightness variation
        
        # Final ultra-strict score
        final_score = min(validation_score + brightness_variance * 0.1, 95.0)
        return final_score if final_score > 80 else 15.0  # High threshold or very low
        
    except Exception:
        return 5.0

def validate_image_content(image_array: np.ndarray) -> dict:
    """
    Comprehensive image validation to reject non-road/non-garbage images
    """
    try:
        # Check for completely black or white images
        mean_brightness = np.mean(image_array)
        if mean_brightness < 10 or mean_brightness > 245:
            return {'is_valid': False, 'reason': 'Image too dark or too bright'}
        
        # Check for single color images
        color_variance = np.var(image_array)
        if color_variance < 50:
            return {'is_valid': False, 'reason': 'Image lacks sufficient detail'}
        
        # Check for obvious non-road/non-garbage content
        # Sky detection (large blue areas)
        hsv_array = rgb_to_hsv(image_array)
        blue_sky_mask = (hsv_array[:,:,0] > 200) & (hsv_array[:,:,0] < 250) & (hsv_array[:,:,1] > 0.3)
        sky_ratio = np.sum(blue_sky_mask) / (224 * 224)
        
        if sky_ratio > 0.4:
            return {'is_valid': False, 'reason': 'Image appears to be sky/landscape'}
        
        # Check for indoor/building content (high vertical lines)
        gray = np.mean(image_array, axis=2)
        vertical_lines = detect_vertical_structures(gray)
        if vertical_lines > 60:
            return {'is_valid': False, 'reason': 'Image appears to be indoor/building'}
        
        # Check for human faces/people (simplified skin tone detection)
        skin_ratio = detect_skin_tones(image_array)
        if skin_ratio > 0.15:
            return {'is_valid': False, 'reason': 'Image contains people/faces'}
        
        # Check for text/documents (high contrast patterns)
        text_score = detect_text_patterns(gray)
        if text_score > 70:
            return {'is_valid': False, 'reason': 'Image appears to be text/document'}
        
        return {'is_valid': True, 'reason': 'Valid image for analysis'}
        
    except Exception:
        return {'is_valid': True, 'reason': 'Validation error, proceeding with analysis'}

def detect_vertical_structures(gray_array: np.ndarray) -> float:
    """Detect vertical structures typical of buildings/indoor scenes"""
    v_kernel = np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1], [-1, 2, -1], [-1, 2, -1]])
    v_lines = np.abs(convolve_2d(gray_array, v_kernel))
    threshold = np.mean(v_lines) + 2 * np.std(v_lines)
    vertical_pixels = np.sum(v_lines > threshold)
    return (vertical_pixels / (224 * 224)) * 100

def detect_skin_tones(image_array: np.ndarray) -> float:
    """Simple skin tone detection"""
    r, g, b = image_array[:,:,0], image_array[:,:,1], image_array[:,:,2]
    # Simple skin tone heuristic
    skin_mask = (r > 95) & (g > 40) & (b > 20) & (r > g) & (r > b) & (r - g > 15)
    return np.sum(skin_mask) / (224 * 224)

def detect_text_patterns(gray_array: np.ndarray) -> float:
    """Detect text-like patterns"""
    # High contrast edges typical of text
    edges = apply_edge_detection(gray_array)
    edge_density = np.sum(edges > 0) / (224 * 224)
    
    # Text has very high edge density
    if edge_density > 0.3:
        return 100
    elif edge_density > 0.2:
        return 70
    return edge_density * 200

def analyze_color_variance(image_array: np.ndarray) -> float:
    """Analyze color variance in the image"""
    # Calculate variance for each color channel
    r_var = np.var(image_array[:,:,0])
    g_var = np.var(image_array[:,:,1])
    b_var = np.var(image_array[:,:,2])
    
    # Average variance
    avg_variance = (r_var + g_var + b_var) / 3
    
    # Normalize to 0-100 scale
    return min(avg_variance / 255.0 * 100, 100.0)

def analyze_surface_uniformity(gray_array: np.ndarray) -> float:
    """Analyze surface uniformity"""
    # Calculate local standard deviation
    uniformity_scores = []
    
    for i in range(0, 224-16, 16):
        for j in range(0, 224-16, 16):
            block = gray_array[i:i+16, j:j+16]
            std_dev = np.std(block)
            uniformity_scores.append(std_dev)
    
    # High standard deviation indicates non-uniform surface
    return np.mean(uniformity_scores) / 255.0 * 100

def detect_linear_defects(gray_array: np.ndarray) -> float:
    """Detect linear defects like cracks"""
    # Apply horizontal and vertical line detection kernels
    h_kernel = np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]])
    v_kernel = np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]])
    
    h_lines = np.abs(convolve_2d(gray_array, h_kernel))
    v_lines = np.abs(convolve_2d(gray_array, v_kernel))
    
    # Combine line responses
    lines = h_lines + v_lines
    
    # Threshold and count line pixels
    threshold = np.mean(lines) + 2 * np.std(lines)
    line_pixels = np.sum(lines > threshold)
    
    return (line_pixels / (224 * 224)) * 100

def preprocess_image(image_data):
    """Preprocess image for Keras model prediction with enhanced pipeline"""
    try:
        if ENHANCED_PREPROCESSING:
            # Use enhanced preprocessing pipeline
            preprocessor = get_enhanced_preprocessor()
            return preprocessor.preprocess_for_keras(image_data)
        else:
            # Fallback to standard preprocessing
            # Open image using PIL
            image = Image.open(io.BytesIO(image_data))
            
            # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize to 224x224 pixels (Teachable Machine standard)
            image = image.resize((224, 224), Image.Resampling.LANCZOS)
            
            # Convert PIL image to numpy array
            image_array = np.array(image)
            
            # Normalize pixel values to range [0,1]
            image_array = image_array.astype(np.float32) / 255.0
            
            # Expand dimensions to create batch dimension (1, 224, 224, 3)
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

@app.post("/predict", response_model=PredictionResponse)
async def predict_image(file: UploadFile = File(...)):
    """Predict civic issues from uploaded image using advanced computer vision"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image data
        image_data = await file.read()
        
        # Use advanced computer vision analysis
        analysis_result = analyze_image_advanced(image_data)
        
        return PredictionResponse(
            label=analysis_result['primary_class'],
            confidence=analysis_result['confidence'] / 100,  # Convert to decimal for response schema
            all_predictions={k: v/100 for k, v in analysis_result['all_predictions'].items()}  # Convert to decimal
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.post("/predict-enhanced")
async def predict_image_enhanced(file: UploadFile = File(...)):
    """Enhanced prediction with image quality validation and improved preprocessing"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image data
        image_data = await file.read()
        
        # Enhanced prediction with quality validation
        if ENHANCED_PREPROCESSING:
            preprocessor = get_enhanced_preprocessor()
            
            # Validate image quality
            quality_report = preprocessor.validate_image_quality(image_data)
            
            # Use advanced computer vision analysis
            analysis_result = analyze_image_advanced(image_data)
            
            # Adjust confidence based on image quality
            quality_factor = max(0.3, quality_report["quality_score"] / 100.0)  # Minimum 30% quality factor
            adjusted_confidence = (analysis_result['confidence'] / 100) * quality_factor
            
            return {
                "label": analysis_result['primary_class'],
                "confidence": adjusted_confidence,
                "all_predictions": {k: (v/100) * quality_factor for k, v in analysis_result['all_predictions'].items()},
                "image_quality": quality_report,
                "enhanced_processing": True,
                "quality_adjusted": True
            }
        else:
            # Fallback to standard prediction
            analysis_result = analyze_image_advanced(image_data)
            return {
                "label": analysis_result['primary_class'],
                "confidence": analysis_result['confidence'] / 100,
                "all_predictions": {k: v/100 for k, v in analysis_result['all_predictions'].items()},
                "enhanced_processing": False,
                "quality_adjusted": False
            }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enhanced prediction failed: {str(e)}")

@app.post("/complaint", response_model=ComplaintResponse)
async def create_new_complaint(complaint: ComplaintCreate, db=Depends(get_db)):
    """Create a new complaint"""
    try:
        db_complaint = create_complaint(db, complaint)
        return ComplaintResponse.from_orm(db_complaint)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating complaint: {str(e)}")

@app.get("/complaint/{complaint_id}", response_model=ComplaintResponse)
async def get_complaint_by_id(complaint_id: int, db=Depends(get_db)):
    """Get complaint by ID"""
    complaint = get_complaint(db, complaint_id)
    if not complaint:
        raise HTTPException(status_code=404, detail="Complaint not found")
    return ComplaintResponse.from_orm(complaint)

@app.get("/complaints", response_model=List[ComplaintResponse])
async def get_all_complaints(
    type: Optional[str] = None,
    status: Optional[str] = None,
    district: Optional[str] = None,
    db=Depends(get_db)
):
    """Get all complaints with optional filters"""
    complaints = get_complaints(db, type=type, status=status, district=district)
    return [ComplaintResponse.from_orm(complaint) for complaint in complaints]

@app.put("/complaint/{complaint_id}/status", response_model=ComplaintResponse)
async def update_complaint_status_endpoint(
    complaint_id: int,
    status_update: ComplaintUpdate,
    db=Depends(get_db)
):
    """Update complaint status"""
    complaint = update_complaint_status(db, complaint_id, status_update.status)
    if not complaint:
        raise HTTPException(status_code=404, detail="Complaint not found")
    return ComplaintResponse.from_orm(complaint)

@app.get("/")
async def root():
    return {"message": "Smart Civic Reporter API", "version": "1.0.0"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)