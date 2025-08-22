#!/usr/bin/env python3
"""
Data Validation and Quality Control for Civic Issues Dataset
Validates image quality, format consistency, and dataset balance
"""

import os
import json
import numpy as np
from PIL import Image, ImageStat
from pathlib import Path
import hashlib
from collections import defaultdict

class DatasetValidator:
    def __init__(self, dataset_dir="dataset"):
        self.dataset_dir = Path(dataset_dir)
        self.validation_results = {
            'total_images': 0,
            'valid_images': 0,
            'invalid_images': 0,
            'duplicates': 0,
            'issues': [],
            'statistics': {},
            'recommendations': []
        }
        
        # Quality thresholds
        self.min_width = 100
        self.min_height = 100
        self.max_width = 4000
        self.max_height = 4000
        self.min_file_size = 1024  # 1KB
        self.max_file_size = 10 * 1024 * 1024  # 10MB
        
    def calculate_image_hash(self, image_path):
        """Calculate perceptual hash for duplicate detection"""
        try:
            with Image.open(image_path) as img:
                # Resize to 8x8 and convert to grayscale
                img = img.resize((8, 8), Image.Resampling.LANCZOS).convert('L')
                # Calculate average pixel value
                avg = np.mean(np.array(img))
                # Create hash based on pixel values relative to average
                hash_bits = []
                for pixel in np.array(img).flatten():
                    hash_bits.append('1' if pixel > avg else '0')
                return ''.join(hash_bits)
        except Exception:
            return None
    
    def validate_image_quality(self, image_path):
        """Validate individual image quality"""
        issues = []
        
        try:
            # Check file size
            file_size = os.path.getsize(image_path)
            if file_size < self.min_file_size:
                issues.append(f"File too small: {file_size} bytes")
            elif file_size > self.max_file_size:
                issues.append(f"File too large: {file_size} bytes")
            
            # Open and validate image
            with Image.open(image_path) as img:
                # Check dimensions
                width, height = img.size
                if width < self.min_width or height < self.min_height:
                    issues.append(f"Image too small: {width}x{height}")
                elif width > self.max_width or height > self.max_height:
                    issues.append(f"Image too large: {width}x{height}")
                
                # Check aspect ratio
                aspect_ratio = width / height
                if aspect_ratio > 5 or aspect_ratio < 0.2:
                    issues.append(f"Unusual aspect ratio: {aspect_ratio:.2f}")
                
                # Check color mode
                if img.mode not in ['RGB', 'RGBA', 'L']:
                    issues.append(f"Unsupported color mode: {img.mode}")
                
                # Check if image is corrupted or blank
                try:
                    img.verify()
                except Exception as e:
                    issues.append(f"Image verification failed: {e}")
                    return issues
                
                # Reopen for statistical analysis (verify() closes the image)
                with Image.open(image_path) as img2:
                    # Check if image is mostly blank/uniform
                    if img2.mode == 'RGB':
                        stat = ImageStat.Stat(img2)
                        # Check variance in each channel
                        variances = [np.var(channel) for channel in stat.var]
                        if all(var < 100 for var in variances):  # Very low variance
                            issues.append("Image appears to be mostly uniform/blank")
                    
                    # Check for very dark or very bright images
                    if img2.mode in ['RGB', 'L']:
                        stat = ImageStat.Stat(img2)
                        mean_brightness = np.mean(stat.mean)
                        if mean_brightness < 20:
                            issues.append("Image is very dark")
                        elif mean_brightness > 235:
                            issues.append("Image is very bright")
        
        except Exception as e:
            issues.append(f"Failed to process image: {e}")
        
        return issues
    
    def detect_duplicates(self, image_paths):
        """Detect duplicate images using perceptual hashing"""
        print("Detecting duplicate images...")
        
        hash_to_paths = defaultdict(list)
        duplicates = []
        
        for image_path in image_paths:
            image_hash = self.calculate_image_hash(image_path)
            if image_hash:
                hash_to_paths[image_hash].append(image_path)
        
        # Find duplicates
        for image_hash, paths in hash_to_paths.items():
            if len(paths) > 1:
                duplicates.extend(paths[1:])  # Keep first, mark others as duplicates
                self.validation_results['issues'].append({
                    'type': 'duplicate',
                    'message': f"Duplicate images found: {[str(p) for p in paths]}"
                })
        
        return duplicates
    
    def analyze_dataset_balance(self):
        """Analyze dataset balance across categories and splits"""
        print("Analyzing dataset balance...")
        
        balance_stats = {
            'train': {},
            'validation': {},
            'test': {}
        }
        
        categories = ['garbage', 'potholes', 'others']
        
        for split in balance_stats.keys():
            for category in categories:
                category_dir = self.dataset_dir / split / category
                if category_dir.exists():
                    image_files = list(category_dir.glob('*.jpg')) + list(category_dir.glob('*.png'))
                    balance_stats[split][category] = len(image_files)
                else:
                    balance_stats[split][category] = 0
        
        # Check balance within each split
        for split, counts in balance_stats.items():
            values = list(counts.values())
            if values:
                min_count = min(values)
                max_count = max(values)
                if min_count > 0:
                    imbalance_ratio = max_count / min_count
                    if imbalance_ratio > 2.0:
                        self.validation_results['recommendations'].append(
                            f"{split} split is imbalanced (ratio: {imbalance_ratio:.2f}). "
                            f"Consider balancing categories: {counts}"
                        )
        
        self.validation_results['statistics']['balance'] = balance_stats
        return balance_stats
    
    def validate_dataset_structure(self):
        """Validate dataset directory structure"""
        print("Validating dataset structure...")
        
        required_dirs = [
            'train/garbage', 'train/potholes', 'train/others',
            'validation/garbage', 'validation/potholes', 'validation/others',
            'test/garbage', 'test/potholes', 'test/others'
        ]
        
        missing_dirs = []
        for dir_path in required_dirs:
            full_path = self.dataset_dir / dir_path
            if not full_path.exists():
                missing_dirs.append(dir_path)
        
        if missing_dirs:
            self.validation_results['issues'].append({
                'type': 'structure',
                'message': f"Missing directories: {missing_dirs}"
            })
        
        return len(missing_dirs) == 0
    
    def generate_quality_report(self):
        """Generate comprehensive quality report"""
        print("\nGenerating Quality Report...")
        print("=" * 50)
        
        # Overall statistics
        total = self.validation_results['total_images']
        valid = self.validation_results['valid_images']
        invalid = self.validation_results['invalid_images']
        duplicates = self.validation_results['duplicates']
        
        print(f"Total Images: {total}")
        print(f"Valid Images: {valid} ({valid/total*100:.1f}%)" if total > 0 else "Valid Images: 0")
        print(f"Invalid Images: {invalid} ({invalid/total*100:.1f}%)" if total > 0 else "Invalid Images: 0")
        print(f"Duplicate Images: {duplicates}")
        
        # Dataset balance
        if 'balance' in self.validation_results['statistics']:
            print("\nDataset Balance:")
            balance = self.validation_results['statistics']['balance']
            for split, counts in balance.items():
                print(f"  {split.upper()}: {counts}")
        
        # Issues
        if self.validation_results['issues']:
            print("\nIssues Found:")
            for i, issue in enumerate(self.validation_results['issues'][:10], 1):
                print(f"  {i}. [{issue['type'].upper()}] {issue['message']}")
            
            if len(self.validation_results['issues']) > 10:
                print(f"  ... and {len(self.validation_results['issues']) - 10} more issues")
        
        # Recommendations
        if self.validation_results['recommendations']:
            print("\nRecommendations:")
            for i, rec in enumerate(self.validation_results['recommendations'], 1):
                print(f"  {i}. {rec}")
        
        # Save detailed report
        report_file = self.dataset_dir / 'validation_report.json'
        with open(report_file, 'w') as f:
            json.dump(self.validation_results, f, indent=2, default=str)
        
        print(f"\nDetailed report saved to: {report_file}")
    
    def run_validation(self):
        """Run complete dataset validation"""
        print("Starting Dataset Validation...")
        print("=" * 50)
        
        # Validate structure
        structure_valid = self.validate_dataset_structure()
        if not structure_valid:
            print("Dataset structure validation failed!")
            return False
        
        # Collect all image files
        all_images = []
        for split in ['train', 'validation', 'test']:
            for category in ['garbage', 'potholes', 'others']:
                category_dir = self.dataset_dir / split / category
                if category_dir.exists():
                    images = list(category_dir.glob('*.jpg')) + list(category_dir.glob('*.png'))
                    all_images.extend(images)
        
        self.validation_results['total_images'] = len(all_images)
        
        # Validate each image
        print(f"Validating {len(all_images)} images...")
        valid_count = 0
        invalid_count = 0
        
        for i, image_path in enumerate(all_images):
            if i % 50 == 0:
                print(f"Progress: {i}/{len(all_images)} images processed")
            
            issues = self.validate_image_quality(image_path)
            if issues:
                invalid_count += 1
                self.validation_results['issues'].append({
                    'type': 'quality',
                    'file': str(image_path),
                    'message': f"Quality issues: {', '.join(issues)}"
                })
            else:
                valid_count += 1
        
        self.validation_results['valid_images'] = valid_count
        self.validation_results['invalid_images'] = invalid_count
        
        # Detect duplicates
        duplicates = self.detect_duplicates(all_images)
        self.validation_results['duplicates'] = len(duplicates)
        
        # Analyze balance
        self.analyze_dataset_balance()
        
        # Generate recommendations
        if self.validation_results['invalid_images'] > 0:
            self.validation_results['recommendations'].append(
                f"Remove or fix {self.validation_results['invalid_images']} invalid images"
            )
        
        if self.validation_results['duplicates'] > 0:
            self.validation_results['recommendations'].append(
                f"Remove {self.validation_results['duplicates']} duplicate images"
            )
        
        # Generate report
        self.generate_quality_report()
        
        print("\nDataset validation completed!")
        return True

if __name__ == "__main__":
    validator = DatasetValidator()
    validator.run_validation()