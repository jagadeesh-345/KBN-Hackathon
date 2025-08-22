import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import io
from typing import Tuple, Optional
import torch
from torchvision import transforms

class EnhancedImagePreprocessor:
    """Enhanced image preprocessing for better model accuracy"""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size
        
        # Define advanced preprocessing transforms
        self.preprocessing_transforms = transforms.Compose([
            transforms.Resize(target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Test-time augmentation transforms
        self.tta_transforms = [
            transforms.Compose([
                transforms.Resize(target_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize(target_size),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize(target_size),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        ]
    
    def enhance_image_quality(self, image: Image.Image) -> Image.Image:
        """Apply advanced image quality enhancement techniques"""
        try:
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Apply noise reduction
            image_array = np.array(image)
            denoised = cv2.bilateralFilter(image_array, 9, 75, 75)
            image = Image.fromarray(denoised)
            
            # Enhance contrast adaptively
            image = self._adaptive_contrast_enhancement(image)
            
            # Enhance sharpness
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.2)
            
            # Apply unsharp mask for better edge definition
            image = image.filter(ImageFilter.UnsharpMask(radius=1, percent=150, threshold=3))
            
            # Color balance adjustment
            image = self._auto_color_balance(image)
            
            return image
            
        except Exception as e:
            print(f"Warning: Image enhancement failed: {e}")
            return image
    
    def _adaptive_contrast_enhancement(self, image: Image.Image) -> Image.Image:
        """Apply adaptive contrast enhancement based on image statistics"""
        try:
            # Convert to numpy for analysis
            img_array = np.array(image)
            
            # Calculate image statistics
            mean_brightness = np.mean(img_array)
            std_brightness = np.std(img_array)
            
            # Determine enhancement factor based on image characteristics
            if mean_brightness < 80:  # Dark image
                contrast_factor = 1.4
                brightness_factor = 1.2
            elif mean_brightness > 180:  # Bright image
                contrast_factor = 1.1
                brightness_factor = 0.9
            else:  # Normal image
                contrast_factor = 1.2
                brightness_factor = 1.0
            
            # Apply adaptive enhancement
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(contrast_factor)
            
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(brightness_factor)
            
            return image
            
        except Exception:
            return image
    
    def _auto_color_balance(self, image: Image.Image) -> Image.Image:
        """Apply automatic color balance correction"""
        try:
            # Convert to numpy array
            img_array = np.array(image)
            
            # Apply simple white balance
            result = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            avg_a = np.average(result[:, :, 1])
            avg_b = np.average(result[:, :, 2])
            result[:, :, 1] = result[:, :, 1] - ((avg_a - 128) * (result[:, :, 0] / 255.0) * 1.1)
            result[:, :, 2] = result[:, :, 2] - ((avg_b - 128) * (result[:, :, 0] / 255.0) * 1.1)
            result = cv2.cvtColor(result, cv2.COLOR_LAB2RGB)
            
            return Image.fromarray(result.astype(np.uint8))
            
        except Exception:
            return image
    
    def preprocess_for_keras(self, image_data: bytes) -> np.ndarray:
        """Enhanced preprocessing for Keras model"""
        try:
            # Load image
            image = Image.open(io.BytesIO(image_data))
            
            # Apply quality enhancement
            image = self.enhance_image_quality(image)
            
            # Resize with high-quality resampling
            image = image.resize(self.target_size, Image.Resampling.LANCZOS)
            
            # Convert to numpy array
            image_array = np.array(image)
            
            # Normalize pixel values
            image_array = image_array.astype(np.float32) / 255.0
            
            # Add batch dimension
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
            
        except Exception as e:
            raise ValueError(f"Error preprocessing image for Keras: {str(e)}")
    
    def preprocess_for_pytorch(self, image_data: bytes) -> torch.Tensor:
        """Enhanced preprocessing for PyTorch model"""
        try:
            # Load image
            image = Image.open(io.BytesIO(image_data))
            
            # Apply quality enhancement
            image = self.enhance_image_quality(image)
            
            # Apply preprocessing transforms
            tensor = self.preprocessing_transforms(image)
            
            # Add batch dimension
            tensor = tensor.unsqueeze(0)
            
            return tensor
            
        except Exception as e:
            raise ValueError(f"Error preprocessing image for PyTorch: {str(e)}")
    
    def preprocess_with_tta(self, image_data: bytes) -> list:
        """Preprocess image with test-time augmentation for ensemble prediction"""
        try:
            # Load image
            image = Image.open(io.BytesIO(image_data))
            
            # Apply quality enhancement
            image = self.enhance_image_quality(image)
            
            # Apply multiple TTA transforms
            tta_tensors = []
            for transform in self.tta_transforms:
                tensor = transform(image)
                tta_tensors.append(tensor.unsqueeze(0))
            
            return tta_tensors
            
        except Exception as e:
            raise ValueError(f"Error preprocessing image with TTA: {str(e)}")
    
    def validate_image_quality(self, image_data: bytes) -> dict:
        """Validate image quality and provide recommendations"""
        try:
            image = Image.open(io.BytesIO(image_data))
            image_array = np.array(image)
            
            # Check image dimensions
            height, width = image_array.shape[:2]
            min_size = min(height, width)
            
            # Check brightness
            brightness = np.mean(image_array)
            
            # Check contrast
            contrast = np.std(image_array)
            
            # Check blur (using Laplacian variance)
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY) if len(image_array.shape) == 3 else image_array
            blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Quality assessment
            quality_issues = []
            quality_score = 100
            
            if min_size < 224:
                quality_issues.append("Image resolution too low")
                quality_score -= 20
            
            if brightness < 50:
                quality_issues.append("Image too dark")
                quality_score -= 15
            elif brightness > 200:
                quality_issues.append("Image too bright")
                quality_score -= 10
            
            if contrast < 30:
                quality_issues.append("Low contrast")
                quality_score -= 15
            
            if blur_score < 100:
                quality_issues.append("Image appears blurry")
                quality_score -= 20
            
            return {
                'quality_score': max(quality_score, 0),
                'issues': quality_issues,
                'recommendations': self._get_quality_recommendations(quality_issues),
                'metrics': {
                    'brightness': brightness,
                    'contrast': contrast,
                    'blur_score': blur_score,
                    'resolution': f"{width}x{height}"
                }
            }
            
        except Exception as e:
            return {
                'quality_score': 0,
                'issues': [f"Error analyzing image: {str(e)}"],
                'recommendations': ['Please upload a valid image file'],
                'metrics': {}
            }
    
    def _get_quality_recommendations(self, issues: list) -> list:
        """Get recommendations based on quality issues"""
        recommendations = []
        
        if "Image resolution too low" in issues:
            recommendations.append("Use a higher resolution camera or move closer to the subject")
        
        if "Image too dark" in issues:
            recommendations.append("Take photo in better lighting conditions or use flash")
        
        if "Image too bright" in issues:
            recommendations.append("Avoid direct sunlight or use camera exposure compensation")
        
        if "Low contrast" in issues:
            recommendations.append("Ensure good lighting and avoid foggy/hazy conditions")
        
        if "Image appears blurry" in issues:
            recommendations.append("Hold camera steady and ensure proper focus")
        
        if not recommendations:
            recommendations.append("Image quality is good for analysis")
        
        return recommendations

# Global preprocessor instance
enhanced_preprocessor = EnhancedImagePreprocessor()

def get_enhanced_preprocessor() -> EnhancedImagePreprocessor:
    """Get the global enhanced preprocessor instance"""
    return enhanced_preprocessor