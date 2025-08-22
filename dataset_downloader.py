#!/usr/bin/env python3
"""
Automated Dataset Downloader for Civic Issues Classification
Downloads images for garbage, potholes, and other civic issues from various sources
"""

import os
import requests
import time
import random
from urllib.parse import urlparse
from pathlib import Path
import json
from PIL import Image
import hashlib

class DatasetDownloader:
    def __init__(self, base_dir="dataset"):
        self.base_dir = Path(base_dir)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
        # Search terms for each category
        self.search_terms = {
            'garbage': [
                'street garbage pile', 'trash on road', 'litter street', 'garbage dump street',
                'waste pile urban', 'street trash heap', 'roadside garbage', 'urban litter problem'
            ],
            'potholes': [
                'road pothole damage', 'street pothole repair', 'asphalt pothole', 'road crack pothole',
                'pavement pothole', 'highway pothole', 'street damage pothole', 'road surface pothole'
            ],
            'others': [
                'broken streetlight', 'damaged sidewalk', 'graffiti wall', 'broken traffic sign',
                'damaged road barrier', 'broken bench park', 'damaged public property', 'street maintenance needed'
            ]
        }
        
    def download_image(self, url, filepath):
        """Download a single image from URL"""
        try:
            response = self.session.get(url, timeout=10, stream=True)
            response.raise_for_status()
            
            # Check if it's actually an image
            content_type = response.headers.get('content-type', '')
            if not content_type.startswith('image/'):
                return False
                
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    
            # Validate image
            try:
                with Image.open(filepath) as img:
                    # Check minimum size
                    if img.width < 100 or img.height < 100:
                        os.remove(filepath)
                        return False
                    # Convert to RGB if needed
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                        img.save(filepath, 'JPEG', quality=85)
                        
            except Exception:
                if os.path.exists(filepath):
                    os.remove(filepath)
                return False
                
            return True
            
        except Exception as e:
            print(f"Error downloading {url}: {e}")
            if os.path.exists(filepath):
                os.remove(filepath)
            return False
    
    def get_unsplash_images(self, query, count=50):
        """Get images from Unsplash API (requires API key)"""
        # Note: This would require an Unsplash API key
        # For demo purposes, we'll use a placeholder
        print(f"Unsplash API integration for '{query}' - would download {count} images")
        return []
    
    def get_pixabay_images(self, query, count=50):
        """Get images from Pixabay API (requires API key)"""
        # Note: This would require a Pixabay API key
        # For demo purposes, we'll use a placeholder
        print(f"Pixabay API integration for '{query}' - would download {count} images")
        return []
    
    def create_synthetic_dataset(self):
        """Create a synthetic dataset with sample images for demonstration"""
        print("Creating synthetic dataset for demonstration...")
        
        # Create sample images for each category
        categories = ['garbage', 'potholes', 'others']
        splits = ['train', 'validation', 'test']
        
        for category in categories:
            for split in splits:
                split_dir = self.base_dir / split / category
                split_dir.mkdir(parents=True, exist_ok=True)
                
                # Create different number of samples for each split
                if split == 'train':
                    num_samples = 100
                elif split == 'validation':
                    num_samples = 20
                else:  # test
                    num_samples = 20
                
                for i in range(num_samples):
                    # Create a simple colored image as placeholder
                    img = Image.new('RGB', (224, 224), color=self.get_category_color(category))
                    
                    # Add some noise/pattern to make it more realistic
                    import numpy as np
                    arr = np.array(img)
                    noise = np.random.randint(0, 50, arr.shape, dtype=np.uint8)
                    arr = np.clip(arr.astype(np.int16) + noise - 25, 0, 255).astype(np.uint8)
                    img = Image.fromarray(arr)
                    
                    filename = f"{category}_{split}_{i:04d}.jpg"
                    filepath = split_dir / filename
                    img.save(filepath, 'JPEG', quality=85)
                    
                print(f"Created {num_samples} synthetic images for {category}/{split}")
    
    def get_category_color(self, category):
        """Get a representative color for each category"""
        colors = {
            'garbage': (139, 69, 19),    # Brown
            'potholes': (105, 105, 105), # Gray
            'others': (70, 130, 180)     # Steel Blue
        }
        return colors.get(category, (128, 128, 128))
    
    def download_real_images(self, category, max_images=100):
        """Download real images for a category (placeholder for actual implementation)"""
        print(f"\nDownloading real images for category: {category}")
        
        # This is where you would implement actual image downloading
        # from various sources like:
        # - Google Images API
        # - Unsplash API
        # - Pixabay API
        # - Flickr API
        # - Custom web scraping
        
        # For now, we'll create the synthetic dataset
        print("Note: Real image downloading requires API keys and proper implementation.")
        print("Creating synthetic dataset instead...")
        
    def validate_dataset(self):
        """Validate the downloaded dataset"""
        print("\nValidating dataset...")
        
        stats = {}
        total_images = 0
        
        for split in ['train', 'validation', 'test']:
            stats[split] = {}
            split_total = 0
            
            for category in ['garbage', 'potholes', 'others']:
                category_dir = self.base_dir / split / category
                if category_dir.exists():
                    image_files = list(category_dir.glob('*.jpg')) + list(category_dir.glob('*.png'))
                    count = len(image_files)
                    stats[split][category] = count
                    split_total += count
                    
                    # Validate a few random images
                    sample_size = min(5, count)
                    if sample_size > 0:
                        sample_files = random.sample(image_files, sample_size)
                        for img_file in sample_files:
                            try:
                                with Image.open(img_file) as img:
                                    if img.width < 50 or img.height < 50:
                                        print(f"Warning: Small image {img_file}")
                            except Exception as e:
                                print(f"Error validating {img_file}: {e}")
                else:
                    stats[split][category] = 0
            
            stats[split]['total'] = split_total
            total_images += split_total
        
        # Print statistics
        print("\nDataset Statistics:")
        print("-" * 50)
        for split in ['train', 'validation', 'test']:
            print(f"{split.upper()}:")
            for category in ['garbage', 'potholes', 'others']:
                print(f"  {category}: {stats[split][category]} images")
            print(f"  Total: {stats[split]['total']} images")
            print()
        
        print(f"TOTAL DATASET: {total_images} images")
        
        # Save statistics
        stats_file = self.base_dir / 'dataset_stats.json'
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        return stats
    
    def run(self):
        """Main execution method"""
        print("Starting Dataset Download Process...")
        print("=" * 50)
        
        # Create base directory
        self.base_dir.mkdir(exist_ok=True)
        
        # For demonstration, create synthetic dataset
        self.create_synthetic_dataset()
        
        # Validate the dataset
        stats = self.validate_dataset()
        
        print("\nDataset creation completed!")
        print(f"Dataset saved to: {self.base_dir.absolute()}")
        
        return stats

if __name__ == "__main__":
    downloader = DatasetDownloader()
    downloader.run()