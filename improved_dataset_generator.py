#!/usr/bin/env python3
"""
Improved Dataset Generator for Civic Issues Classification
Creates more realistic synthetic images with varied patterns and textures
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from pathlib import Path
import random
import json

class ImprovedDatasetGenerator:
    def __init__(self, dataset_dir="dataset"):
        self.dataset_dir = Path(dataset_dir)
        self.img_size = (224, 224)
        
    def add_noise(self, image, noise_level=0.1):
        """Add random noise to image"""
        arr = np.array(image)
        noise = np.random.normal(0, noise_level * 255, arr.shape)
        noisy_arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_arr)
    
    def add_texture(self, image, texture_strength=0.3):
        """Add texture pattern to image"""
        draw = ImageDraw.Draw(image)
        width, height = image.size
        
        # Add random lines and shapes for texture
        for _ in range(random.randint(10, 30)):
            x1, y1 = random.randint(0, width), random.randint(0, height)
            x2, y2 = random.randint(0, width), random.randint(0, height)
            color = tuple(random.randint(0, 255) for _ in range(3))
            draw.line([(x1, y1), (x2, y2)], fill=color, width=random.randint(1, 3))
        
        # Add random circles/ellipses
        for _ in range(random.randint(5, 15)):
            x1, y1 = random.randint(0, width-20), random.randint(0, height-20)
            x2, y2 = x1 + random.randint(5, 20), y1 + random.randint(5, 20)
            color = tuple(random.randint(0, 255) for _ in range(3))
            draw.ellipse([(x1, y1), (x2, y2)], fill=color)
        
        return image
    
    def create_garbage_image(self):
        """Create a synthetic garbage image"""
        # Base colors for garbage (browns, grays, mixed colors)
        base_colors = [
            (139, 69, 19),   # Brown
            (160, 82, 45),   # Saddle brown
            (105, 105, 105), # Dim gray
            (128, 128, 0),   # Olive
            (85, 107, 47),   # Dark olive green
        ]
        
        # Create base image with gradient
        image = Image.new('RGB', self.img_size)
        draw = ImageDraw.Draw(image)
        
        # Create background gradient
        base_color = random.choice(base_colors)
        for y in range(self.img_size[1]):
            # Create gradient effect
            factor = y / self.img_size[1]
            color = tuple(int(c * (0.7 + 0.6 * factor)) for c in base_color)
            draw.line([(0, y), (self.img_size[0], y)], fill=color)
        
        # Add garbage-like shapes and objects
        for _ in range(random.randint(15, 30)):
            # Random shapes representing garbage pieces
            shape_type = random.choice(['rectangle', 'ellipse', 'polygon'])
            
            if shape_type == 'rectangle':
                x1, y1 = random.randint(0, self.img_size[0]-30), random.randint(0, self.img_size[1]-30)
                x2, y2 = x1 + random.randint(10, 40), y1 + random.randint(10, 40)
                color = tuple(random.randint(50, 200) for _ in range(3))
                draw.rectangle([(x1, y1), (x2, y2)], fill=color)
            
            elif shape_type == 'ellipse':
                x1, y1 = random.randint(0, self.img_size[0]-30), random.randint(0, self.img_size[1]-30)
                x2, y2 = x1 + random.randint(15, 35), y1 + random.randint(15, 35)
                color = tuple(random.randint(30, 180) for _ in range(3))
                draw.ellipse([(x1, y1), (x2, y2)], fill=color)
        
        # Add texture and noise
        image = self.add_texture(image, 0.4)
        image = self.add_noise(image, 0.15)
        
        # Apply some blur for realism
        if random.random() < 0.3:
            image = image.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        return image
    
    def create_pothole_image(self):
        """Create a synthetic pothole image"""
        # Base colors for asphalt/road (dark grays, blacks)
        base_colors = [
            (64, 64, 64),    # Dark gray
            (105, 105, 105), # Dim gray
            (47, 79, 79),    # Dark slate gray
            (25, 25, 25),    # Very dark gray
        ]
        
        # Create base road surface
        image = Image.new('RGB', self.img_size)
        draw = ImageDraw.Draw(image)
        
        # Create asphalt-like background
        base_color = random.choice(base_colors)
        for y in range(self.img_size[1]):
            for x in range(self.img_size[0]):
                # Add some variation to simulate asphalt texture
                variation = random.randint(-20, 20)
                color = tuple(max(0, min(255, c + variation)) for c in base_color)
                draw.point((x, y), fill=color)
        
        # Create pothole (darker irregular shape)
        center_x, center_y = self.img_size[0] // 2, self.img_size[1] // 2
        pothole_size = random.randint(40, 80)
        
        # Create irregular pothole shape
        points = []
        for angle in range(0, 360, 30):
            radius = pothole_size + random.randint(-15, 15)
            x = center_x + radius * np.cos(np.radians(angle))
            y = center_y + radius * np.sin(np.radians(angle))
            points.append((int(x), int(y)))
        
        # Draw pothole
        pothole_color = tuple(max(0, c - 40) for c in base_color)
        draw.polygon(points, fill=pothole_color)
        
        # Add cracks around pothole
        for _ in range(random.randint(5, 12)):
            start_x = center_x + random.randint(-pothole_size, pothole_size)
            start_y = center_y + random.randint(-pothole_size, pothole_size)
            
            # Create crack line
            for i in range(random.randint(20, 50)):
                x = start_x + i * random.randint(-2, 2)
                y = start_y + i * random.randint(-2, 2)
                if 0 <= x < self.img_size[0] and 0 <= y < self.img_size[1]:
                    crack_color = tuple(max(0, c - 20) for c in base_color)
                    draw.point((x, y), fill=crack_color)
        
        # Add road texture
        image = self.add_noise(image, 0.1)
        
        return image
    
    def create_other_image(self):
        """Create a synthetic 'other' civic issue image"""
        # Various colors for different civic issues
        base_colors = [
            (70, 130, 180),  # Steel blue (broken signs)
            (188, 143, 143), # Rosy brown (damaged walls)
            (154, 205, 50),  # Yellow green (overgrown areas)
            (210, 180, 140), # Tan (damaged sidewalks)
            (176, 196, 222), # Light steel blue (infrastructure)
        ]
        
        # Create base image
        image = Image.new('RGB', self.img_size)
        draw = ImageDraw.Draw(image)
        
        # Create background
        base_color = random.choice(base_colors)
        
        # Create varied background pattern
        issue_type = random.choice(['broken_sign', 'damaged_wall', 'overgrown', 'damaged_sidewalk'])
        
        if issue_type == 'broken_sign':
            # Create sign-like rectangular shape with damage
            sign_color = (70, 130, 180)
            draw.rectangle([(50, 50), (174, 174)], fill=sign_color)
            
            # Add damage (cracks, missing pieces)
            for _ in range(random.randint(3, 8)):
                x1, y1 = random.randint(50, 150), random.randint(50, 150)
                x2, y2 = x1 + random.randint(10, 30), y1 + random.randint(10, 30)
                draw.rectangle([(x1, y1), (x2, y2)], fill=(30, 30, 30))
        
        elif issue_type == 'damaged_wall':
            # Create wall-like surface with cracks
            wall_color = (188, 143, 143)
            for y in range(self.img_size[1]):
                color_variation = random.randint(-10, 10)
                color = tuple(max(0, min(255, c + color_variation)) for c in wall_color)
                draw.line([(0, y), (self.img_size[0], y)], fill=color)
            
            # Add cracks
            for _ in range(random.randint(5, 10)):
                x1, y1 = random.randint(0, self.img_size[0]), random.randint(0, self.img_size[1])
                x2, y2 = x1 + random.randint(-50, 50), y1 + random.randint(20, 100)
                draw.line([(x1, y1), (x2, y2)], fill=(100, 100, 100), width=random.randint(2, 4))
        
        elif issue_type == 'overgrown':
            # Create overgrown vegetation pattern
            bg_color = (154, 205, 50)
            draw.rectangle([(0, 0), self.img_size], fill=bg_color)
            
            # Add vegetation-like patterns
            for _ in range(random.randint(20, 40)):
                x, y = random.randint(0, self.img_size[0]), random.randint(0, self.img_size[1])
                size = random.randint(5, 15)
                green_shade = random.randint(100, 200)
                color = (random.randint(50, 100), green_shade, random.randint(30, 80))
                draw.ellipse([(x-size, y-size), (x+size, y+size)], fill=color)
        
        else:  # damaged_sidewalk
            # Create sidewalk-like surface
            sidewalk_color = (210, 180, 140)
            for y in range(self.img_size[1]):
                for x in range(0, self.img_size[0], 20):
                    # Create concrete block pattern
                    color_var = random.randint(-15, 15)
                    color = tuple(max(0, min(255, c + color_var)) for c in sidewalk_color)
                    draw.rectangle([(x, y), (x+18, y+18)], fill=color, outline=(150, 150, 150))
        
        # Add general texture and noise
        image = self.add_texture(image, 0.2)
        image = self.add_noise(image, 0.1)
        
        return image
    
    def generate_improved_dataset(self):
        """Generate improved synthetic dataset"""
        print("Generating improved synthetic dataset...")
        
        categories = {
            'garbage': self.create_garbage_image,
            'potholes': self.create_pothole_image,
            'others': self.create_other_image
        }
        
        splits = {
            'train': 100,
            'validation': 20,
            'test': 20
        }
        
        total_generated = 0
        
        for category, generator_func in categories.items():
            print(f"\nGenerating {category} images...")
            
            for split, count in splits.items():
                split_dir = self.dataset_dir / split / category
                split_dir.mkdir(parents=True, exist_ok=True)
                
                # Remove existing synthetic images
                for existing_file in split_dir.glob('*.jpg'):
                    existing_file.unlink()
                
                # Generate new images
                for i in range(count):
                    image = generator_func()
                    
                    # Apply random enhancements
                    if random.random() < 0.3:
                        enhancer = ImageEnhance.Brightness(image)
                        image = enhancer.enhance(random.uniform(0.8, 1.2))
                    
                    if random.random() < 0.3:
                        enhancer = ImageEnhance.Contrast(image)
                        image = enhancer.enhance(random.uniform(0.8, 1.2))
                    
                    if random.random() < 0.2:
                        enhancer = ImageEnhance.Color(image)
                        image = enhancer.enhance(random.uniform(0.8, 1.2))
                    
                    # Save image
                    filename = f"{category}_{split}_{i:04d}.jpg"
                    filepath = split_dir / filename
                    image.save(filepath, 'JPEG', quality=85)
                    total_generated += 1
                
                print(f"  Generated {count} images for {split}")
        
        print(f"\nTotal images generated: {total_generated}")
        
        # Create dataset info
        dataset_info = {
            'total_images': total_generated,
            'categories': list(categories.keys()),
            'splits': splits,
            'image_size': self.img_size,
            'generation_method': 'improved_synthetic'
        }
        
        info_file = self.dataset_dir / 'dataset_info.json'
        with open(info_file, 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        print(f"Dataset info saved to: {info_file}")
        return total_generated

if __name__ == "__main__":
    generator = ImprovedDatasetGenerator()
    generator.generate_improved_dataset()
    print("\nImproved dataset generation completed!")