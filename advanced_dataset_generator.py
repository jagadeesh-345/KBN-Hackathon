import os
import requests
import time
import random
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import json
from datetime import datetime
import hashlib
from urllib.parse import urlparse
import cv2

class AdvancedDatasetGenerator:
    def __init__(self, base_dir="dataset_advanced"):
        self.base_dir = base_dir
        self.categories = {
            'potholes': {
                'keywords': [
                    'road pothole damage asphalt',
                    'street hole pavement crack',
                    'highway pothole repair',
                    'road surface damage urban',
                    'asphalt crack pothole street',
                    'pavement deterioration hole',
                    'road maintenance pothole',
                    'street infrastructure damage',
                    'urban road pothole problem',
                    'highway pavement crack'
                ],
                'challenging_keywords': [
                    'wet pothole rain reflection',
                    'night pothole street light',
                    'snow covered pothole winter',
                    'small pothole crack beginning',
                    'multiple potholes road damage',
                    'pothole shadow difficult angle',
                    'pothole water puddle reflection',
                    'pothole repair construction'
                ]
            },
            'garbage': {
                'keywords': [
                    'street litter trash waste',
                    'plastic bottles garbage urban',
                    'food waste street litter',
                    'paper trash public space',
                    'cigarette butts street waste',
                    'plastic bags litter pollution',
                    'urban waste management problem',
                    'street cleaning garbage collection',
                    'public space litter problem',
                    'waste disposal street trash'
                ],
                'challenging_keywords': [
                    'mixed garbage different materials',
                    'garbage wet rain street',
                    'small litter cigarette butts',
                    'garbage shadow difficult lighting',
                    'organic waste decomposing street',
                    'garbage pile mixed materials',
                    'litter camouflaged environment',
                    'garbage night street lighting'
                ]
            },
            'others': {
                'keywords': [
                    'clean street urban environment',
                    'normal pavement sidewalk',
                    'healthy road surface',
                    'well maintained street',
                    'clean public space',
                    'normal urban infrastructure',
                    'good road condition',
                    'clean sidewalk pedestrian',
                    'maintained street surface',
                    'normal city street view'
                ],
                'challenging_keywords': [
                    'street construction work progress',
                    'road marking paint lines',
                    'street furniture bench sign',
                    'parked cars street normal',
                    'pedestrian crossing street',
                    'street vegetation trees plants',
                    'normal street different weather',
                    'urban architecture street view'
                ]
            }
        }
        
        self.quality_thresholds = {
            'min_resolution': (200, 200),
            'max_resolution': (2000, 2000),
            'min_file_size': 10000,  # 10KB
            'max_file_size': 5000000,  # 5MB
            'min_brightness': 20,
            'max_brightness': 235,
            'min_contrast': 30,
            'blur_threshold': 100
        }
        
        self.setup_directories()
    
    def setup_directories(self):
        """Create directory structure for advanced dataset"""
        splits = ['train', 'validation', 'test']
        for split in splits:
            for category in self.categories.keys():
                dir_path = os.path.join(self.base_dir, split, category)
                os.makedirs(dir_path, exist_ok=True)
        
        # Create metadata directory
        os.makedirs(os.path.join(self.base_dir, 'metadata'), exist_ok=True)
        print(f"✅ Advanced dataset directories created in {self.base_dir}")
    
    def download_image(self, url, timeout=10):
        """Download image with error handling"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=timeout, stream=True)
            response.raise_for_status()
            
            if 'image' not in response.headers.get('content-type', '').lower():
                return None
            
            return response.content
        except Exception as e:
            print(f"❌ Error downloading {url}: {e}")
            return None
    
    def assess_image_quality(self, image_array):
        """Advanced image quality assessment"""
        try:
            h, w = image_array.shape[:2]
            
            # Resolution check
            if h < self.quality_thresholds['min_resolution'][0] or w < self.quality_thresholds['min_resolution'][1]:
                return False, "Resolution too low"
            
            if h > self.quality_thresholds['max_resolution'][0] or w > self.quality_thresholds['max_resolution'][1]:
                return False, "Resolution too high"
            
            # Convert to grayscale for analysis
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array
            
            # Brightness check
            brightness = np.mean(gray)
            if brightness < self.quality_thresholds['min_brightness'] or brightness > self.quality_thresholds['max_brightness']:
                return False, f"Poor brightness: {brightness:.1f}"
            
            # Contrast check
            contrast = np.std(gray)
            if contrast < self.quality_thresholds['min_contrast']:
                return False, f"Low contrast: {contrast:.1f}"
            
            # Blur detection using Laplacian variance
            blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
            if blur_score < self.quality_thresholds['blur_threshold']:
                return False, f"Image too blurry: {blur_score:.1f}"
            
            # Check for uniform/empty images
            unique_values = len(np.unique(gray))
            if unique_values < 10:
                return False, "Image too uniform"
            
            return True, "Quality OK"
            
        except Exception as e:
            return False, f"Quality assessment error: {e}"
    
    def detect_image_content(self, image_array, category):
        """Content-based filtering for better dataset quality"""
        try:
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array
            
            # Edge detection for structural analysis
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (gray.shape[0] * gray.shape[1])
            
            # Color analysis
            if len(image_array.shape) == 3:
                # Convert to HSV for better color analysis
                hsv = cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)
                
                # Analyze color distribution
                color_variance = np.var(image_array, axis=(0, 1))
                saturation_mean = np.mean(hsv[:, :, 1])
            else:
                color_variance = np.array([0, 0, 0])
                saturation_mean = 0
            
            # Category-specific content validation
            if category == 'potholes':
                # Potholes should have moderate edge density and dark regions
                dark_ratio = np.sum(gray < np.mean(gray) - np.std(gray)) / gray.size
                if edge_density < 0.01 or edge_density > 0.3:
                    return False, f"Edge density not suitable for potholes: {edge_density:.3f}"
                if dark_ratio < 0.05:
                    return False, f"Insufficient dark regions for potholes: {dark_ratio:.3f}"
            
            elif category == 'garbage':
                # Garbage should have varied colors and textures
                if np.mean(color_variance) < 100:
                    return False, f"Insufficient color variation for garbage: {np.mean(color_variance):.1f}"
                if edge_density < 0.02:
                    return False, f"Insufficient texture for garbage: {edge_density:.3f}"
            
            elif category == 'others':
                # Others should be relatively clean and uniform
                if edge_density > 0.25:
                    return False, f"Too much texture for 'others' category: {edge_density:.3f}"
            
            return True, "Content validation passed"
            
        except Exception as e:
            return False, f"Content detection error: {e}"
    
    def generate_synthetic_variations(self, image, category, num_variations=3):
        """Generate synthetic variations of high-quality images"""
        variations = []
        
        try:
            # Convert PIL to numpy if needed
            if isinstance(image, Image.Image):
                img_array = np.array(image)
            else:
                img_array = image
            
            for i in range(num_variations):
                variation = img_array.copy()
                
                # Random transformations
                if random.random() > 0.5:
                    # Brightness adjustment
                    brightness_factor = random.uniform(0.8, 1.2)
                    variation = np.clip(variation * brightness_factor, 0, 255).astype(np.uint8)
                
                if random.random() > 0.5:
                    # Contrast adjustment
                    contrast_factor = random.uniform(0.8, 1.2)
                    variation = np.clip((variation - 128) * contrast_factor + 128, 0, 255).astype(np.uint8)
                
                if random.random() > 0.5:
                    # Add slight noise
                    noise = np.random.normal(0, 5, variation.shape)
                    variation = np.clip(variation + noise, 0, 255).astype(np.uint8)
                
                if random.random() > 0.5:
                    # Slight rotation (±5 degrees)
                    angle = random.uniform(-5, 5)
                    h, w = variation.shape[:2]
                    center = (w // 2, h // 2)
                    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                    variation = cv2.warpAffine(variation, matrix, (w, h))
                
                variations.append(variation)
            
            return variations
            
        except Exception as e:
            print(f"❌ Error generating variations: {e}")
            return []
    
    def save_image_with_metadata(self, image_data, category, split, filename, metadata):
        """Save image with comprehensive metadata"""
        try:
            # Save image
            image_path = os.path.join(self.base_dir, split, category, filename)
            
            if isinstance(image_data, np.ndarray):
                image = Image.fromarray(image_data)
            else:
                image = Image.open(io.BytesIO(image_data))
            
            # Resize if too large
            if image.size[0] > 800 or image.size[1] > 800:
                image.thumbnail((800, 800), Image.Resampling.LANCZOS)
            
            image.save(image_path, 'JPEG', quality=90)
            
            # Save metadata
            metadata_path = os.path.join(self.base_dir, 'metadata', f"{filename.split('.')[0]}.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            return True
            
        except Exception as e:
            print(f"❌ Error saving image {filename}: {e}")
            return False
    
    def generate_advanced_dataset(self, images_per_category=200, challenging_ratio=0.3):
        """Generate advanced dataset with challenging examples"""
        print("🚀 Starting advanced dataset generation...")
        
        dataset_stats = {
            'total_downloaded': 0,
            'total_saved': 0,
            'quality_rejected': 0,
            'content_rejected': 0,
            'categories': {}
        }
        
        for category, config in self.categories.items():
            print(f"\n📂 Processing category: {category}")
            
            category_stats = {
                'downloaded': 0,
                'saved': 0,
                'quality_rejected': 0,
                'content_rejected': 0
            }
            
            # Calculate split sizes
            train_size = int(images_per_category * 0.7)
            val_size = int(images_per_category * 0.2)
            test_size = images_per_category - train_size - val_size
            
            splits = {
                'train': train_size,
                'validation': val_size,
                'test': test_size
            }
            
            # Combine regular and challenging keywords
            all_keywords = config['keywords'] + config['challenging_keywords']
            challenging_count = int(images_per_category * challenging_ratio)
            
            for split, target_count in splits.items():
                saved_count = 0
                attempt_count = 0
                max_attempts = target_count * 5  # Limit attempts
                
                while saved_count < target_count and attempt_count < max_attempts:
                    attempt_count += 1
                    
                    # Choose keyword (prioritize challenging ones)
                    if saved_count < challenging_count and config['challenging_keywords']:
                        keyword = random.choice(config['challenging_keywords'])
                    else:
                        keyword = random.choice(all_keywords)
                    
                    # Simulate image download (replace with actual API calls)
                    print(f"  🔍 Searching: {keyword} ({split}: {saved_count}/{target_count})")
                    
                    # Generate synthetic image for demonstration
                    synthetic_image = self.create_synthetic_image(category, keyword)
                    
                    if synthetic_image is not None:
                        category_stats['downloaded'] += 1
                        dataset_stats['total_downloaded'] += 1
                        
                        # Quality assessment
                        quality_ok, quality_msg = self.assess_image_quality(synthetic_image)
                        if not quality_ok:
                            category_stats['quality_rejected'] += 1
                            dataset_stats['quality_rejected'] += 1
                            continue
                        
                        # Content validation
                        content_ok, content_msg = self.detect_image_content(synthetic_image, category)
                        if not content_ok:
                            category_stats['content_rejected'] += 1
                            dataset_stats['content_rejected'] += 1
                            continue
                        
                        # Generate filename
                        timestamp = int(time.time() * 1000)
                        filename = f"{category}_{split}_{saved_count:04d}_{timestamp}.jpg"
                        
                        # Create metadata
                        metadata = {
                            'category': category,
                            'split': split,
                            'keyword': keyword,
                            'timestamp': datetime.now().isoformat(),
                            'quality_score': {
                                'brightness': float(np.mean(synthetic_image)),
                                'contrast': float(np.std(synthetic_image)),
                                'resolution': synthetic_image.shape[:2]
                            },
                            'is_challenging': keyword in config['challenging_keywords']
                        }
                        
                        # Save image
                        if self.save_image_with_metadata(synthetic_image, category, split, filename, metadata):
                            saved_count += 1
                            category_stats['saved'] += 1
                            dataset_stats['total_saved'] += 1
                            
                            # Generate variations for high-quality images
                            if random.random() > 0.7:  # 30% chance
                                variations = self.generate_synthetic_variations(synthetic_image, category, 2)
                                for j, variation in enumerate(variations):
                                    if saved_count < target_count:
                                        var_filename = f"{category}_{split}_{saved_count:04d}_{timestamp}_var{j}.jpg"
                                        var_metadata = metadata.copy()
                                        var_metadata['is_variation'] = True
                                        var_metadata['original_image'] = filename
                                        
                                        if self.save_image_with_metadata(variation, category, split, var_filename, var_metadata):
                                            saved_count += 1
                                            category_stats['saved'] += 1
                                            dataset_stats['total_saved'] += 1
                    
                    # Add delay to avoid overwhelming servers
                    time.sleep(random.uniform(0.1, 0.3))
            
            dataset_stats['categories'][category] = category_stats
            print(f"  ✅ {category}: {category_stats['saved']} images saved")
        
        # Save dataset statistics
        stats_path = os.path.join(self.base_dir, 'advanced_dataset_stats.json')
        with open(stats_path, 'w') as f:
            json.dump(dataset_stats, f, indent=2)
        
        print(f"\n🎉 Advanced dataset generation complete!")
        print(f"📊 Total images saved: {dataset_stats['total_saved']}")
        print(f"📈 Quality rejection rate: {dataset_stats['quality_rejected']}/{dataset_stats['total_downloaded']}")
        print(f"📋 Dataset statistics saved to: {stats_path}")
        
        return dataset_stats
    
    def create_synthetic_image(self, category, keyword):
        """Create synthetic images for demonstration (replace with real image download)"""
        try:
            # Create base synthetic image
            width, height = random.randint(300, 600), random.randint(300, 600)
            
            if category == 'potholes':
                # Create pothole-like image
                image = np.random.randint(80, 120, (height, width, 3), dtype=np.uint8)
                # Add dark circular regions
                center_x, center_y = width // 2, height // 2
                radius = random.randint(30, 80)
                y, x = np.ogrid[:height, :width]
                mask = (x - center_x) ** 2 + (y - center_y) ** 2 <= radius ** 2
                image[mask] = image[mask] * 0.3  # Darken the pothole area
                
            elif category == 'garbage':
                # Create garbage-like image with varied colors
                image = np.random.randint(50, 200, (height, width, 3), dtype=np.uint8)
                # Add colorful patches
                for _ in range(random.randint(3, 8)):
                    x1, y1 = random.randint(0, width-50), random.randint(0, height-50)
                    x2, y2 = x1 + random.randint(20, 50), y1 + random.randint(20, 50)
                    color = [random.randint(0, 255) for _ in range(3)]
                    image[y1:y2, x1:x2] = color
                    
            else:  # others
                # Create clean, uniform image
                base_color = random.randint(100, 180)
                image = np.full((height, width, 3), base_color, dtype=np.uint8)
                # Add slight texture
                noise = np.random.normal(0, 10, (height, width, 3))
                image = np.clip(image + noise, 0, 255).astype(np.uint8)
            
            return image
            
        except Exception as e:
            print(f"❌ Error creating synthetic image: {e}")
            return None

if __name__ == "__main__":
    generator = AdvancedDatasetGenerator()
    
    # Generate advanced dataset
    stats = generator.generate_advanced_dataset(
        images_per_category=150,  # Reduced for demo
        challenging_ratio=0.4     # 40% challenging examples
    )
    
    print("\n📈 Advanced Dataset Generation Summary:")
    for category, stats_cat in stats['categories'].items():
        print(f"  {category}: {stats_cat['saved']} images")
        print(f"    Quality rejection rate: {stats_cat['quality_rejected']}/{stats_cat['downloaded']}")
        print(f"    Content rejection rate: {stats_cat['content_rejected']}/{stats_cat['downloaded']}")