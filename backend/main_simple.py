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

# Global variables for labels - matching our dataset
labels = ["garbage", "potholes", "others"]

@app.on_event("startup")
async def startup_event():
    """Initialize database on startup"""
    try:
        # Load class labels from our dataset structure
        labels_path = os.path.join("model", "labels.txt")
        if os.path.exists(labels_path):
            with open(labels_path, 'r') as f:
                global labels
                labels = [line.strip().split(' ', 1)[1] for line in f.readlines()]
                print(f"✅ Labels loaded: {labels}")
        else:
            print(f"⚠️ Using default labels: {labels}")
        
        # Initialize database
        init_db()
        print("✅ Database initialized successfully")
        print("✅ Using algorithmic detection with corrected label mapping")
        
    except Exception as e:
        print(f"❌ Error during startup: {e}")
        print("⚠️ Continuing with default configuration")

def analyze_image_simple(image_data: bytes) -> dict:
    """
    Simplified image analysis focusing on pothole and garbage detection
    """
    try:
        # Load and preprocess image
        image = Image.open(io.BytesIO(image_data))
        image = image.convert('RGB')
        image = image.resize((224, 224))
        image_array = np.array(image)
        
        # Basic validation
        mean_brightness = np.mean(image_array)
        color_variance = np.var(image_array)
        
        if mean_brightness < 10 or mean_brightness > 245:
            return {
                'primary_class': 'others',
                'confidence': 85.0,
                'all_predictions': {'others': 85, 'potholes': 7.5, 'garbage': 7.5}
            }
        
        if color_variance < 50:
            return {
                'primary_class': 'others',
                'confidence': 80.0,
                'all_predictions': {'others': 80, 'potholes': 10, 'garbage': 10}
            }
        
        # Enhanced detection algorithms
        pothole_score = detect_potholes_enhanced(image_array)
        garbage_score = detect_garbage_enhanced(image_array)
        
        print(f"[DEBUG] Pothole score: {pothole_score:.1f}, Garbage score: {garbage_score:.1f}")
        
        # Decision logic with corrected mapping
        if pothole_score > garbage_score and pothole_score > 60:
            primary_class = 'potholes'  # Index 1 in our dataset
            confidence = min(pothole_score, 95.0)
            predictions = {
                'potholes': confidence,
                'garbage': max(5, 100 - confidence - 10),
                'others': max(5, 100 - confidence - max(5, 100 - confidence - 10))
            }
        elif garbage_score > 60:
            primary_class = 'garbage'  # Index 0 in our dataset
            confidence = min(garbage_score, 95.0)
            predictions = {
                'garbage': confidence,
                'potholes': max(5, 100 - confidence - 10),
                'others': max(5, 100 - confidence - max(5, 100 - confidence - 10))
            }
        else:
            primary_class = 'others'  # Index 2 in our dataset
            confidence = 75.0
            predictions = {
                'others': confidence,
                'potholes': 12.5,
                'garbage': 12.5
            }
        
        print(f"[INFO] Final prediction: {primary_class} with {confidence:.1f}% confidence")
        
        return {
            'primary_class': primary_class,
            'confidence': confidence,
            'all_predictions': predictions
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error analyzing image: {str(e)}")

def detect_potholes_enhanced(image_array: np.ndarray) -> float:
    """
    Enhanced pothole detection algorithm
    """
    try:
        gray = np.mean(image_array, axis=2).astype(np.uint8)
        
        # Dark region analysis
        dark_threshold = np.mean(gray) - np.std(gray)
        dark_pixels = np.sum(gray < dark_threshold)
        dark_ratio = dark_pixels / (224 * 224)
        
        # Edge detection for road damage patterns
        edges = detect_edges_simple(gray)
        edge_density = np.sum(edges > 0) / (224 * 224)
        
        # Shape analysis for circular/oval depressions
        shape_score = analyze_depression_shapes(gray)
        
        # Road surface context
        road_context = analyze_road_surface(gray)
        
        # Combine scores
        pothole_score = 0
        
        if 0.05 < dark_ratio < 0.3:  # Reasonable dark region
            pothole_score += 25
        
        if 0.02 < edge_density < 0.12:  # Moderate edge density
            pothole_score += 20
        
        if shape_score > 30:  # Depression-like shapes
            pothole_score += 25
        
        if road_context > 40:  # Road-like surface
            pothole_score += 20
        
        # Bonus for multiple indicators
        indicators = sum([
            0.05 < dark_ratio < 0.3,
            0.02 < edge_density < 0.12,
            shape_score > 30,
            road_context > 40
        ])
        
        if indicators >= 3:
            pothole_score += 10
        
        return min(pothole_score, 95.0)
        
    except Exception:
        return 20.0

def detect_garbage_enhanced(image_array: np.ndarray) -> float:
    """
    Enhanced garbage detection algorithm
    """
    try:
        # Color analysis for common garbage materials
        plastic_score = detect_plastic_simple(image_array)
        metal_score = detect_metal_simple(image_array)
        organic_score = detect_organic_simple(image_array)
        
        # Texture analysis
        texture_score = analyze_garbage_texture(image_array)
        
        # Object scatter patterns
        scatter_score = analyze_object_scatter(image_array)
        
        # Combine material scores
        garbage_score = 0
        
        if plastic_score > 30:
            garbage_score += 25
        
        if metal_score > 25:
            garbage_score += 20
        
        if organic_score > 25:
            garbage_score += 20
        
        if texture_score > 35:
            garbage_score += 15
        
        if scatter_score > 30:
            garbage_score += 15
        
        # Bonus for multiple material types
        materials = sum([
            plastic_score > 30,
            metal_score > 25,
            organic_score > 25
        ])
        
        if materials >= 2:
            garbage_score += 10
        
        return min(garbage_score, 95.0)
        
    except Exception:
        return 20.0

def detect_edges_simple(gray_array: np.ndarray) -> np.ndarray:
    """Simple edge detection"""
    # Sobel kernels
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    
    # Simple convolution
    edges_x = convolve_simple(gray_array, sobel_x)
    edges_y = convolve_simple(gray_array, sobel_y)
    
    edges = np.sqrt(edges_x**2 + edges_y**2)
    threshold = np.mean(edges) + np.std(edges)
    
    return (edges > threshold).astype(np.uint8)

def convolve_simple(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Simple 2D convolution"""
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    
    result = np.zeros_like(image, dtype=np.float32)
    
    for i in range(pad_h, h - pad_h):
        for j in range(pad_w, w - pad_w):
            result[i, j] = np.sum(image[i-pad_h:i+pad_h+1, j-pad_w:j+pad_w+1] * kernel)
    
    return result

def analyze_depression_shapes(gray_array: np.ndarray) -> float:
    """Analyze shapes that look like depressions"""
    # Find dark regions
    threshold = np.mean(gray_array) - 0.5 * np.std(gray_array)
    dark_mask = gray_array < threshold
    
    # Simple shape analysis
    dark_regions = np.sum(dark_mask)
    if dark_regions == 0:
        return 0.0
    
    # Check for roughly circular patterns
    center_y, center_x = 112, 112  # Image center
    distances = []
    
    for i in range(224):
        for j in range(224):
            if dark_mask[i, j]:
                dist = np.sqrt((i - center_y)**2 + (j - center_x)**2)
                distances.append(dist)
    
    if len(distances) < 10:
        return 0.0
    
    # Check if distances are relatively consistent (circular pattern)
    std_dist = np.std(distances)
    mean_dist = np.mean(distances)
    
    if mean_dist > 0:
        consistency = 1.0 - (std_dist / mean_dist)
        return max(0, consistency * 100)
    
    return 0.0

def analyze_road_surface(gray_array: np.ndarray) -> float:
    """Analyze if image contains road-like surface"""
    # Road surfaces typically have moderate gray values
    road_mask = (gray_array > 40) & (gray_array < 140)
    road_percentage = np.sum(road_mask) / (224 * 224)
    
    # Check for horizontal patterns (road markings)
    horizontal_variance = np.var(gray_array, axis=1)
    horizontal_consistency = 1.0 - (np.std(horizontal_variance) / (np.mean(horizontal_variance) + 1e-6))
    
    return (road_percentage * 60 + horizontal_consistency * 40)

def detect_plastic_simple(image_array: np.ndarray) -> float:
    """Simple plastic detection based on color and brightness"""
    # Plastic often has high saturation or very low saturation (white/clear)
    hsv = rgb_to_hsv_simple(image_array)
    
    # High saturation colored plastics
    high_sat_mask = hsv[:,:,1] > 0.7
    high_sat_ratio = np.sum(high_sat_mask) / (224 * 224)
    
    # Low saturation white/clear plastics
    low_sat_mask = (hsv[:,:,1] < 0.2) & (hsv[:,:,2] > 0.8)
    low_sat_ratio = np.sum(low_sat_mask) / (224 * 224)
    
    return (high_sat_ratio * 60 + low_sat_ratio * 40) * 100

def detect_metal_simple(image_array: np.ndarray) -> float:
    """Simple metal detection based on reflectivity patterns"""
    gray = np.mean(image_array, axis=2)
    
    # Metals often have high local variance (reflections)
    local_variance = []
    for i in range(0, 224-8, 8):
        for j in range(0, 224-8, 8):
            block = gray[i:i+8, j:j+8]
            local_variance.append(np.var(block))
    
    high_variance_blocks = sum(1 for v in local_variance if v > np.mean(local_variance) + np.std(local_variance))
    variance_ratio = high_variance_blocks / len(local_variance)
    
    return variance_ratio * 100

def detect_organic_simple(image_array: np.ndarray) -> float:
    """Simple organic waste detection"""
    # Organic waste often has brown/green colors
    hsv = rgb_to_hsv_simple(image_array)
    
    # Brown colors (hue around 30-60)
    brown_mask = (hsv[:,:,0] > 20) & (hsv[:,:,0] < 60) & (hsv[:,:,1] > 0.3)
    brown_ratio = np.sum(brown_mask) / (224 * 224)
    
    # Green colors (hue around 120)
    green_mask = (hsv[:,:,0] > 90) & (hsv[:,:,0] < 150) & (hsv[:,:,1] > 0.3)
    green_ratio = np.sum(green_mask) / (224 * 224)
    
    return (brown_ratio + green_ratio) * 100

def analyze_garbage_texture(image_array: np.ndarray) -> float:
    """Analyze texture patterns typical of garbage"""
    gray = np.mean(image_array, axis=2)
    
    # Calculate texture using local standard deviation
    texture_scores = []
    for i in range(0, 224-16, 16):
        for j in range(0, 224-16, 16):
            block = gray[i:i+16, j:j+16]
            texture_scores.append(np.std(block))
    
    # High texture variation indicates complex surfaces (garbage)
    mean_texture = np.mean(texture_scores)
    return min(mean_texture * 2, 100)

def analyze_object_scatter(image_array: np.ndarray) -> float:
    """Analyze scattered object patterns"""
    # Simple edge density as proxy for scattered objects
    gray = np.mean(image_array, axis=2)
    edges = detect_edges_simple(gray)
    
    # Count edge clusters
    edge_density = np.sum(edges) / (224 * 224)
    
    # Scattered objects have moderate edge density
    if 0.05 < edge_density < 0.2:
        return 70.0
    elif 0.02 < edge_density < 0.3:
        return 50.0
    else:
        return 20.0

def rgb_to_hsv_simple(rgb_array: np.ndarray) -> np.ndarray:
    """Simple RGB to HSV conversion"""
    rgb_normalized = rgb_array / 255.0
    r, g, b = rgb_normalized[:,:,0], rgb_normalized[:,:,1], rgb_normalized[:,:,2]
    
    max_val = np.maximum(np.maximum(r, g), b)
    min_val = np.minimum(np.minimum(r, g), b)
    diff = max_val - min_val
    
    # Value
    v = max_val
    
    # Saturation
    s = np.where(max_val > 0, diff / max_val, 0)
    
    # Hue (simplified)
    h = np.zeros_like(max_val)
    
    # Red is max
    mask = (max_val == r) & (diff > 0)
    h[mask] = 60 * ((g[mask] - b[mask]) / diff[mask])
    
    # Green is max
    mask = (max_val == g) & (diff > 0)
    h[mask] = 60 * (2 + (b[mask] - r[mask]) / diff[mask])
    
    # Blue is max
    mask = (max_val == b) & (diff > 0)
    h[mask] = 60 * (4 + (r[mask] - g[mask]) / diff[mask])
    
    h = h % 360
    
    return np.stack([h, s, v], axis=2)

@app.post("/predict", response_model=PredictionResponse)
async def predict_image(file: UploadFile = File(...)):
    """Predict civic issues from uploaded image using algorithmic detection"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image data
        image_data = await file.read()
        
        # Use simplified analysis
        analysis_result = analyze_image_simple(image_data)
        
        return PredictionResponse(
            label=analysis_result['primary_class'],
            confidence=analysis_result['confidence'] / 100,
            all_predictions={k: v/100 for k, v in analysis_result['all_predictions'].items()}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model": "algorithmic_detection", "labels": labels}

# Complaint management endpoints
@app.post("/complaint", response_model=ComplaintResponse)
async def create_new_complaint(complaint: ComplaintCreate, db = Depends(get_db)):
    """Create a new complaint"""
    return create_complaint(db=db, complaint=complaint)

@app.post("/complaints/", response_model=ComplaintResponse)
async def create_new_complaint_alt(complaint: ComplaintCreate, db = Depends(get_db)):
    """Create a new complaint (alternative endpoint)"""
    return create_complaint(db=db, complaint=complaint)

@app.get("/complaint/{complaint_id}", response_model=ComplaintResponse)
async def read_complaint(complaint_id: int, db = Depends(get_db)):
    """Get a specific complaint by ID"""
    db_complaint = get_complaint(db, complaint_id=complaint_id)
    if db_complaint is None:
        raise HTTPException(status_code=404, detail="Complaint not found")
    return db_complaint

@app.get("/complaints/{complaint_id}", response_model=ComplaintResponse)
async def read_complaint_alt(complaint_id: int, db = Depends(get_db)):
    """Get a specific complaint by ID (alternative endpoint)"""
    db_complaint = get_complaint(db, complaint_id=complaint_id)
    if db_complaint is None:
        raise HTTPException(status_code=404, detail="Complaint not found")
    return db_complaint

@app.get("/complaints/", response_model=List[ComplaintResponse])
async def read_complaints(skip: int = 0, limit: int = 100, db = Depends(get_db)):
    """Get all complaints with pagination"""
    complaints = get_complaints(db, skip=skip, limit=limit)
    return complaints

@app.put("/complaint/{complaint_id}/status", response_model=ComplaintResponse)
async def update_complaint_status_endpoint(complaint_id: int, complaint_update: ComplaintUpdate, db = Depends(get_db)):
    """Update complaint status"""
    db_complaint = update_complaint_status(db, complaint_id=complaint_id, status=complaint_update.status)
    if db_complaint is None:
        raise HTTPException(status_code=404, detail="Complaint not found")
    return db_complaint

@app.put("/complaints/{complaint_id}", response_model=ComplaintResponse)
async def update_complaint_status_endpoint_alt(complaint_id: int, complaint_update: ComplaintUpdate, db = Depends(get_db)):
    """Update complaint status (alternative endpoint)"""
    db_complaint = update_complaint_status(db, complaint_id=complaint_id, status=complaint_update.status)
    if db_complaint is None:
        raise HTTPException(status_code=404, detail="Complaint not found")
    return db_complaint

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)