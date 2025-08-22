import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import albumentations as A
import random
import math
from scipy import ndimage
import skimage
from skimage import exposure, filters, morphology
import warnings
warnings.filterwarnings('ignore')

class AdvancedDataAugmentation:
    def __init__(self, img_size=(224, 224)):
        self.img_size = img_size
        self.setup_augmentation_pipelines()
        
        print("🎨 Advanced Data Augmentation initialized")
        print(f"📐 Target image size: {img_size}")
    
    def setup_augmentation_pipelines(self):
        """Setup different augmentation pipelines for various scenarios"""
        
        # Light augmentation for validation
        self.light_augmentation = A.Compose([
            A.Rotate(limit=10, p=0.5),
            A.HorizontalFlip(p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            A.GaussNoise(var_limit=(5, 15), p=0.2),
        ])
        
        # Medium augmentation for training
        self.medium_augmentation = A.Compose([
            A.Rotate(limit=20, p=0.7),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.5),
            A.GaussNoise(var_limit=(10, 30), p=0.4),
            A.GaussianBlur(blur_limit=(1, 3), p=0.3),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        ])
        
        # Heavy augmentation for challenging examples
        self.heavy_augmentation = A.Compose([
            A.Rotate(limit=30, p=0.8),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.6),
            A.GaussNoise(var_limit=(15, 50), p=0.5),
            A.GaussianBlur(blur_limit=(1, 5), p=0.4),
            A.MotionBlur(blur_limit=5, p=0.3),
            A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.15, rotate_limit=25, p=0.6),
            A.ElasticTransform(alpha=50, sigma=5, p=0.3),
            A.GridDistortion(distort_limit=0.1, p=0.3),
            A.OpticalDistortion(distort_limit=0.1, shift_limit=0.1, p=0.3),
            A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), num_shadows_lower=1, num_shadows_upper=3, p=0.3),
            A.RandomRain(slant_lower=-10, slant_upper=10, drop_length=10, drop_width=1, p=0.2),
            A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=0.2),
        ])
        
        # Extreme augmentation for hard negative mining
        self.extreme_augmentation = A.Compose([
            A.Rotate(limit=45, p=0.9),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.4),
            A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.8),
            A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=40, val_shift_limit=30, p=0.7),
            A.GaussNoise(var_limit=(20, 80), p=0.6),
            A.GaussianBlur(blur_limit=(1, 7), p=0.5),
            A.MotionBlur(blur_limit=7, p=0.4),
            A.ShiftScaleRotate(shift_limit=0.2, scale_limit=0.2, rotate_limit=35, p=0.7),
            A.ElasticTransform(alpha=100, sigma=10, p=0.4),
            A.GridDistortion(distort_limit=0.2, p=0.4),
            A.OpticalDistortion(distort_limit=0.2, shift_limit=0.2, p=0.4),
            A.Cutout(num_holes=3, max_h_size=32, max_w_size=32, p=0.3),
            A.CoarseDropout(max_holes=5, max_height=32, max_width=32, p=0.3),
            A.RandomShadow(shadow_roi=(0, 0.3, 1, 1), num_shadows_lower=1, num_shadows_upper=5, p=0.4),
            A.RandomRain(slant_lower=-15, slant_upper=15, drop_length=15, drop_width=2, p=0.3),
            A.RandomFog(fog_coef_lower=0.2, fog_coef_upper=0.5, p=0.3),
            A.RandomSnow(snow_point_lower=0.1, snow_point_upper=0.3, brightness_coeff=2.5, p=0.2),
        ])
    
    def apply_custom_augmentations(self, image, augmentation_level='medium'):
        """Apply custom augmentations based on level"""
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Ensure image is in correct format
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # Select augmentation pipeline
        if augmentation_level == 'light':
            augmented = self.light_augmentation(image=image)
        elif augmentation_level == 'medium':
            augmented = self.medium_augmentation(image=image)
        elif augmentation_level == 'heavy':
            augmented = self.heavy_augmentation(image=image)
        elif augmentation_level == 'extreme':
            augmented = self.extreme_augmentation(image=image)
        else:
            return image
        
        return augmented['image']
    
    def apply_geometric_augmentations(self, image):
        """Apply advanced geometric transformations"""
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        augmented_images = []
        
        # 1. Perspective transformation
        if random.random() > 0.7:
            h, w = image.shape[:2]
            # Define source points (corners of the image)
            src_points = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            # Define destination points with slight perspective distortion
            offset = min(w, h) * 0.1
            dst_points = np.float32([
                [random.uniform(0, offset), random.uniform(0, offset)],
                [w - random.uniform(0, offset), random.uniform(0, offset)],
                [w - random.uniform(0, offset), h - random.uniform(0, offset)],
                [random.uniform(0, offset), h - random.uniform(0, offset)]
            ])
            
            matrix = cv2.getPerspectiveTransform(src_points, dst_points)
            perspective_img = cv2.warpPerspective(image, matrix, (w, h))
            augmented_images.append(perspective_img)
        
        # 2. Barrel/Pincushion distortion
        if random.random() > 0.8:
            distorted_img = self.apply_barrel_distortion(image, random.uniform(-0.3, 0.3))
            augmented_images.append(distorted_img)
        
        # 3. Shear transformation
        if random.random() > 0.7:
            shear_factor = random.uniform(-0.2, 0.2)
            sheared_img = self.apply_shear_transform(image, shear_factor)
            augmented_images.append(sheared_img)
        
        # 4. Non-linear deformation
        if random.random() > 0.8:
            deformed_img = self.apply_elastic_deformation(image)
            augmented_images.append(deformed_img)
        
        return augmented_images if augmented_images else [image]
    
    def apply_barrel_distortion(self, image, strength):
        """Apply barrel or pincushion distortion"""
        h, w = image.shape[:2]
        
        # Create coordinate matrices
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        
        # Normalize coordinates to [-1, 1]
        x_norm = (x - w/2) / (w/2)
        y_norm = (y - h/2) / (h/2)
        
        # Calculate radius from center
        r = np.sqrt(x_norm**2 + y_norm**2)
        
        # Apply distortion
        r_distorted = r * (1 + strength * r**2)
        
        # Convert back to image coordinates
        x_distorted = x_norm * r_distorted / (r + 1e-8) * (w/2) + w/2
        y_distorted = y_norm * r_distorted / (r + 1e-8) * (h/2) + h/2
        
        # Remap the image
        distorted = cv2.remap(image, x_distorted.astype(np.float32), 
                             y_distorted.astype(np.float32), cv2.INTER_LINEAR)
        
        return distorted
    
    def apply_shear_transform(self, image, shear_factor):
        """Apply shear transformation"""
        h, w = image.shape[:2]
        
        # Create shear matrix
        shear_matrix = np.array([
            [1, shear_factor, 0],
            [0, 1, 0]
        ], dtype=np.float32)
        
        # Apply transformation
        sheared = cv2.warpAffine(image, shear_matrix, (w, h))
        return sheared
    
    def apply_elastic_deformation(self, image, alpha=50, sigma=5):
        """Apply elastic deformation"""
        h, w = image.shape[:2]
        
        # Generate random displacement fields
        dx = np.random.uniform(-1, 1, (h, w)) * alpha
        dy = np.random.uniform(-1, 1, (h, w)) * alpha
        
        # Smooth the displacement fields
        dx = ndimage.gaussian_filter(dx, sigma)
        dy = ndimage.gaussian_filter(dy, sigma)
        
        # Create coordinate grids
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        
        # Apply displacement
        x_displaced = (x + dx).astype(np.float32)
        y_displaced = (y + dy).astype(np.float32)
        
        # Remap the image
        deformed = cv2.remap(image, x_displaced, y_displaced, cv2.INTER_LINEAR)
        return deformed
    
    def apply_color_augmentations(self, image):
        """Apply advanced color augmentations"""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        augmented_images = []
        
        # 1. Color temperature adjustment
        if random.random() > 0.6:
            temp_adjusted = self.adjust_color_temperature(image, random.uniform(0.7, 1.3))
            augmented_images.append(np.array(temp_adjusted))
        
        # 2. Gamma correction
        if random.random() > 0.6:
            gamma_corrected = self.apply_gamma_correction(image, random.uniform(0.5, 2.0))
            augmented_images.append(np.array(gamma_corrected))
        
        # 3. Histogram equalization
        if random.random() > 0.7:
            hist_eq = self.apply_histogram_equalization(image)
            augmented_images.append(np.array(hist_eq))
        
        # 4. Color space transformations
        if random.random() > 0.8:
            color_transformed = self.apply_color_space_transform(image)
            augmented_images.append(np.array(color_transformed))
        
        # 5. Selective color adjustment
        if random.random() > 0.7:
            selective_color = self.apply_selective_color_adjustment(image)
            augmented_images.append(np.array(selective_color))
        
        return augmented_images if augmented_images else [np.array(image)]
    
    def adjust_color_temperature(self, image, factor):
        """Adjust color temperature"""
        # Convert to numpy array
        img_array = np.array(image).astype(np.float32)
        
        # Adjust blue and red channels
        if factor > 1:  # Warmer (more red)
            img_array[:, :, 0] *= factor  # Red
            img_array[:, :, 2] /= factor  # Blue
        else:  # Cooler (more blue)
            img_array[:, :, 0] *= factor  # Red
            img_array[:, :, 2] /= factor  # Blue
        
        # Clip values
        img_array = np.clip(img_array, 0, 255)
        
        return Image.fromarray(img_array.astype(np.uint8))
    
    def apply_gamma_correction(self, image, gamma):
        """Apply gamma correction"""
        img_array = np.array(image).astype(np.float32) / 255.0
        corrected = np.power(img_array, gamma)
        corrected = (corrected * 255).astype(np.uint8)
        return Image.fromarray(corrected)
    
    def apply_histogram_equalization(self, image):
        """Apply adaptive histogram equalization"""
        img_array = np.array(image)
        
        # Convert to LAB color space
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        return Image.fromarray(enhanced)
    
    def apply_color_space_transform(self, image):
        """Apply color space transformations"""
        img_array = np.array(image)
        
        # Randomly choose a color space transformation
        transforms = ['hsv', 'lab', 'yuv']
        transform = random.choice(transforms)
        
        if transform == 'hsv':
            # Convert to HSV and modify
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 1] *= random.uniform(0.7, 1.3)  # Saturation
            hsv[:, :, 2] *= random.uniform(0.8, 1.2)  # Value
            hsv = np.clip(hsv, 0, 255)
            transformed = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        
        elif transform == 'lab':
            # Convert to LAB and modify
            lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB).astype(np.float32)
            lab[:, :, 1] += random.uniform(-10, 10)  # A channel
            lab[:, :, 2] += random.uniform(-10, 10)  # B channel
            lab = np.clip(lab, 0, 255)
            transformed = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
        
        else:  # yuv
            # Convert to YUV and modify
            yuv = cv2.cvtColor(img_array, cv2.COLOR_RGB2YUV).astype(np.float32)
            yuv[:, :, 1] *= random.uniform(0.8, 1.2)  # U channel
            yuv[:, :, 2] *= random.uniform(0.8, 1.2)  # V channel
            yuv = np.clip(yuv, 0, 255)
            transformed = cv2.cvtColor(yuv.astype(np.uint8), cv2.COLOR_YUV2RGB)
        
        return Image.fromarray(transformed)
    
    def apply_selective_color_adjustment(self, image):
        """Apply selective color adjustments"""
        img_array = np.array(image).astype(np.float32)
        
        # Create color masks for different color ranges
        hsv = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2HSV)
        
        # Adjust specific color ranges
        color_ranges = {
            'red': ([0, 50, 50], [10, 255, 255]),
            'green': ([40, 50, 50], [80, 255, 255]),
            'blue': ([100, 50, 50], [130, 255, 255])
        }
        
        for color, (lower, upper) in color_ranges.items():
            if random.random() > 0.7:
                mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
                adjustment = random.uniform(0.8, 1.2)
                img_array[mask > 0] *= adjustment
        
        img_array = np.clip(img_array, 0, 255)
        return Image.fromarray(img_array.astype(np.uint8))
    
    def apply_noise_augmentations(self, image):
        """Apply various types of noise"""
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        augmented_images = []
        
        # 1. Gaussian noise
        if random.random() > 0.6:
            gaussian_noise = self.add_gaussian_noise(image, random.uniform(5, 25))
            augmented_images.append(gaussian_noise)
        
        # 2. Salt and pepper noise
        if random.random() > 0.8:
            sp_noise = self.add_salt_pepper_noise(image, random.uniform(0.01, 0.05))
            augmented_images.append(sp_noise)
        
        # 3. Poisson noise
        if random.random() > 0.8:
            poisson_noise = self.add_poisson_noise(image)
            augmented_images.append(poisson_noise)
        
        # 4. Speckle noise
        if random.random() > 0.8:
            speckle_noise = self.add_speckle_noise(image, random.uniform(0.1, 0.3))
            augmented_images.append(speckle_noise)
        
        return augmented_images if augmented_images else [image]
    
    def add_gaussian_noise(self, image, std):
        """Add Gaussian noise"""
        noise = np.random.normal(0, std, image.shape)
        noisy_image = image.astype(np.float32) + noise
        return np.clip(noisy_image, 0, 255).astype(np.uint8)
    
    def add_salt_pepper_noise(self, image, noise_ratio):
        """Add salt and pepper noise"""
        noisy_image = image.copy()
        
        # Salt noise
        salt_mask = np.random.random(image.shape[:2]) < noise_ratio / 2
        noisy_image[salt_mask] = 255
        
        # Pepper noise
        pepper_mask = np.random.random(image.shape[:2]) < noise_ratio / 2
        noisy_image[pepper_mask] = 0
        
        return noisy_image
    
    def add_poisson_noise(self, image):
        """Add Poisson noise"""
        # Normalize image to [0, 1]
        normalized = image.astype(np.float32) / 255.0
        
        # Add Poisson noise
        noisy = np.random.poisson(normalized * 255) / 255.0
        
        # Convert back to [0, 255]
        return (np.clip(noisy, 0, 1) * 255).astype(np.uint8)
    
    def add_speckle_noise(self, image, intensity):
        """Add speckle noise"""
        noise = np.random.randn(*image.shape) * intensity
        noisy_image = image.astype(np.float32) * (1 + noise)
        return np.clip(noisy_image, 0, 255).astype(np.uint8)
    
    def create_keras_generator(self, directory, batch_size=32, augmentation_level='medium'):
        """Create Keras data generator with custom augmentations"""
        
        def custom_preprocessing(image):
            """Custom preprocessing function for Keras generator"""
            # Apply augmentations based on level
            augmented = self.apply_custom_augmentations(image, augmentation_level)
            
            # Additional custom augmentations
            if random.random() > 0.7:
                # Apply geometric augmentations
                geo_augmented = self.apply_geometric_augmentations(augmented)
                if geo_augmented:
                    augmented = random.choice(geo_augmented)
            
            if random.random() > 0.8:
                # Apply color augmentations
                color_augmented = self.apply_color_augmentations(augmented)
                if color_augmented:
                    augmented = random.choice(color_augmented)
            
            if random.random() > 0.8:
                # Apply noise augmentations
                noise_augmented = self.apply_noise_augmentations(augmented)
                if noise_augmented:
                    augmented = random.choice(noise_augmented)
            
            # Ensure output is in correct format
            if isinstance(augmented, Image.Image):
                augmented = np.array(augmented)
            
            # Normalize to [0, 1]
            return augmented.astype(np.float32) / 255.0
        
        # Create base generator
        datagen = ImageDataGenerator(
            preprocessing_function=custom_preprocessing,
            rescale=None  # We handle rescaling in preprocessing
        )
        
        # Create generator
        generator = datagen.flow_from_directory(
            directory,
            target_size=self.img_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=True
        )
        
        return generator
    
    def augment_dataset_batch(self, images, labels, num_augmentations=5, augmentation_level='medium'):
        """Augment a batch of images"""
        augmented_images = []
        augmented_labels = []
        
        for i, (image, label) in enumerate(zip(images, labels)):
            # Add original image
            augmented_images.append(image)
            augmented_labels.append(label)
            
            # Generate augmentations
            for _ in range(num_augmentations):
                # Apply different types of augmentations
                aug_image = image.copy()
                
                # Primary augmentation
                aug_image = self.apply_custom_augmentations(aug_image, augmentation_level)
                
                # Additional augmentations with probability
                if random.random() > 0.5:
                    geo_augs = self.apply_geometric_augmentations(aug_image)
                    if geo_augs:
                        aug_image = random.choice(geo_augs)
                
                if random.random() > 0.6:
                    color_augs = self.apply_color_augmentations(aug_image)
                    if color_augs:
                        aug_image = random.choice(color_augs)
                
                if random.random() > 0.7:
                    noise_augs = self.apply_noise_augmentations(aug_image)
                    if noise_augs:
                        aug_image = random.choice(noise_augs)
                
                augmented_images.append(aug_image)
                augmented_labels.append(label)
        
        return np.array(augmented_images), np.array(augmented_labels)

if __name__ == "__main__":
    # Example usage
    augmenter = AdvancedDataAugmentation()
    
    print("🎨 Advanced Data Augmentation module ready!")
    print("📋 Available augmentation levels: light, medium, heavy, extreme")
    print("🔧 Features: Geometric transforms, Color adjustments, Noise injection, Weather effects")
    
    # Test with a sample image (if available)
    try:
        # This would work if you have a test image
        test_image_path = "test_image.jpg"
        if os.path.exists(test_image_path):
            test_image = cv2.imread(test_image_path)
            test_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB)
            
            # Apply different augmentation levels
            for level in ['light', 'medium', 'heavy', 'extreme']:
                augmented = augmenter.apply_custom_augmentations(test_image, level)
                print(f"✅ {level.title()} augmentation applied successfully")
    except Exception as e:
        print(f"ℹ️ Test image not available: {e}")
    
    print("\n🚀 Ready to enhance your model training with advanced augmentations!")