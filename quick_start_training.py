#!/usr/bin/env python3
"""
Quick Start Training Script
This script provides easy-to-use functions to start model training with different configurations.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from comprehensive_training_pipeline import ComprehensiveTrainingPipeline

def quick_train_basic():
    """Quick training with basic configuration - good for testing"""
    print("🚀 Starting BASIC training configuration...")
    print("📊 This will train with minimal resources for quick testing")
    
    config = {
        'dataset': {
            'base_dir': 'dataset_basic',
            'images_per_category': 100,  # Small dataset for quick testing
            'challenging_ratio': 0.3,
            'train_split': 0.7,
            'val_split': 0.2,
            'test_split': 0.1
        },
        'augmentation': {
            'train_level': 'medium',
            'val_level': 'light',
            'augmentations_per_image': 2
        },
        'training': {
            'models_to_train': ['MobileNet'],  # Only one fast model
            'epochs': 20,  # Quick training
            'batch_size': 16,
            'learning_rate': 1e-3,
            'fine_tune_epochs': 10,
            'fine_tune_lr': 1e-5
        },
        'evaluation': {
            'create_ensemble': False,  # Skip ensemble for speed
            'detailed_analysis': True,
            'generate_visualizations': True
        },
        'output': {
            'models_dir': 'models_basic',
            'logs_dir': 'logs_basic',
            'results_dir': 'results_basic'
        }
    }
    
    pipeline = ComprehensiveTrainingPipeline(config)
    return pipeline.run_complete_pipeline()

def quick_train_production():
    """Production-ready training with comprehensive configuration"""
    print("🏭 Starting PRODUCTION training configuration...")
    print("📊 This will train multiple models with extensive augmentation")
    
    config = {
        'dataset': {
            'base_dir': 'dataset_production',
            'images_per_category': 800,  # Large dataset
            'challenging_ratio': 0.6,   # More challenging examples
            'train_split': 0.7,
            'val_split': 0.2,
            'test_split': 0.1
        },
        'augmentation': {
            'train_level': 'extreme',    # Maximum augmentation
            'val_level': 'medium',
            'augmentations_per_image': 5
        },
        'training': {
            'models_to_train': ['EfficientNet', 'ResNet', 'MobileNet'],
            'epochs': 200,               # Extensive training
            'batch_size': 32,
            'learning_rate': 1e-3,
            'fine_tune_epochs': 80,
            'fine_tune_lr': 1e-5
        },
        'evaluation': {
            'create_ensemble': True,     # Create ensemble model
            'detailed_analysis': True,
            'generate_visualizations': True
        },
        'output': {
            'models_dir': 'models_production',
            'logs_dir': 'logs_production',
            'results_dir': 'results_production'
        }
    }
    
    pipeline = ComprehensiveTrainingPipeline(config)
    return pipeline.run_complete_pipeline()

def quick_train_balanced():
    """Balanced training configuration - good compromise between speed and quality"""
    print("⚖️ Starting BALANCED training configuration...")
    print("📊 This provides a good balance between training time and model quality")
    
    config = {
        'dataset': {
            'base_dir': 'dataset_balanced',
            'images_per_category': 400,
            'challenging_ratio': 0.4,
            'train_split': 0.7,
            'val_split': 0.2,
            'test_split': 0.1
        },
        'augmentation': {
            'train_level': 'heavy',
            'val_level': 'light',
            'augmentations_per_image': 3
        },
        'training': {
            'models_to_train': ['EfficientNet', 'MobileNet'],  # Two complementary models
            'epochs': 100,
            'batch_size': 32,
            'learning_rate': 1e-3,
            'fine_tune_epochs': 30,
            'fine_tune_lr': 1e-5
        },
        'evaluation': {
            'create_ensemble': True,
            'detailed_analysis': True,
            'generate_visualizations': True
        },
        'output': {
            'models_dir': 'models_balanced',
            'logs_dir': 'logs_balanced',
            'results_dir': 'results_balanced'
        }
    }
    
    pipeline = ComprehensiveTrainingPipeline(config)
    return pipeline.run_complete_pipeline()

def quick_train_custom(config_file):
    """Train with custom configuration file"""
    print(f"🔧 Starting CUSTOM training with config: {config_file}")
    
    if not os.path.exists(config_file):
        print(f"❌ Configuration file not found: {config_file}")
        return False
    
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        pipeline = ComprehensiveTrainingPipeline(config)
        return pipeline.run_complete_pipeline()
        
    except Exception as e:
        print(f"❌ Error loading configuration: {e}")
        return False

def show_training_options():
    """Display available training options"""
    print("\n🎯 Available Training Configurations:")
    print("\n1. BASIC (--basic)")
    print("   - 100 images per category")
    print("   - 1 model (MobileNet)")
    print("   - 20 epochs")
    print("   - ⏱️ Time: ~30 minutes")
    print("   - 💾 Storage: ~500MB")
    print("   - 🎯 Use case: Quick testing and prototyping")
    
    print("\n2. BALANCED (--balanced)")
    print("   - 400 images per category")
    print("   - 2 models (EfficientNet + MobileNet)")
    print("   - 100 epochs")
    print("   - ⏱️ Time: ~3-4 hours")
    print("   - 💾 Storage: ~2GB")
    print("   - 🎯 Use case: Good balance of quality and speed")
    
    print("\n3. PRODUCTION (--production)")
    print("   - 800 images per category")
    print("   - 3 models (EfficientNet + ResNet + MobileNet)")
    print("   - 200 epochs")
    print("   - ⏱️ Time: ~8-12 hours")
    print("   - 💾 Storage: ~5GB")
    print("   - 🎯 Use case: Maximum accuracy for deployment")
    
    print("\n4. CUSTOM (--config path/to/config.json)")
    print("   - User-defined configuration")
    print("   - Full control over all parameters")
    print("   - 🎯 Use case: Specific requirements")
    
    print("\n💡 Recommendations:")
    print("   - Start with BASIC to test your setup")
    print("   - Use BALANCED for most applications")
    print("   - Use PRODUCTION for final deployment models")
    print("   - Use CUSTOM for specific research needs")

def estimate_resources(config_type):
    """Estimate resource requirements for different configurations"""
    estimates = {
        'basic': {
            'time': '30-45 minutes',
            'storage': '500MB - 1GB',
            'ram': '4GB minimum',
            'gpu': 'Optional (CPU training possible)'
        },
        'balanced': {
            'time': '3-4 hours',
            'storage': '2-3GB',
            'ram': '8GB minimum',
            'gpu': 'Recommended (4GB VRAM)'
        },
        'production': {
            'time': '8-12 hours',
            'storage': '5-8GB',
            'ram': '16GB minimum',
            'gpu': 'Required (8GB+ VRAM)'
        }
    }
    
    if config_type in estimates:
        est = estimates[config_type]
        print(f"\n📊 Resource Estimates for {config_type.upper()} configuration:")
        print(f"   ⏱️ Training Time: {est['time']}")
        print(f"   💾 Storage Space: {est['storage']}")
        print(f"   🧠 RAM Required: {est['ram']}")
        print(f"   🎮 GPU: {est['gpu']}")

def main():
    parser = argparse.ArgumentParser(
        description='Quick Start Training Script for Enhanced Model Training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python quick_start_training.py --basic          # Quick test training
  python quick_start_training.py --balanced       # Balanced training
  python quick_start_training.py --production     # Full production training
  python quick_start_training.py --config custom.json  # Custom configuration
  python quick_start_training.py --help-configs   # Show configuration details
        """
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--basic', action='store_true', help='Run basic training (fast, minimal resources)')
    group.add_argument('--balanced', action='store_true', help='Run balanced training (good quality/speed trade-off)')
    group.add_argument('--production', action='store_true', help='Run production training (maximum quality)')
    group.add_argument('--config', type=str, help='Path to custom configuration file')
    group.add_argument('--help-configs', action='store_true', help='Show detailed configuration information')
    
    parser.add_argument('--estimate', action='store_true', help='Show resource estimates')
    
    args = parser.parse_args()
    
    if args.help_configs:
        show_training_options()
        return
    
    # Show resource estimates if requested
    if args.estimate:
        if args.basic:
            estimate_resources('basic')
        elif args.balanced:
            estimate_resources('balanced')
        elif args.production:
            estimate_resources('production')
        return
    
    # Run training based on selected configuration
    success = False
    
    try:
        if args.basic:
            if args.estimate:
                estimate_resources('basic')
            success = quick_train_basic()
            
        elif args.balanced:
            if args.estimate:
                estimate_resources('balanced')
            success = quick_train_balanced()
            
        elif args.production:
            if args.estimate:
                estimate_resources('production')
            success = quick_train_production()
            
        elif args.config:
            success = quick_train_custom(args.config)
        
        if success:
            print("\n🎉 Training completed successfully!")
            print("\n📋 Next steps:")
            print("   1. Check the results directory for evaluation reports")
            print("   2. Review the training logs for detailed metrics")
            print("   3. Test the trained models with new images")
            print("   4. Deploy the best performing model")
        else:
            print("\n❌ Training failed. Check the logs for details.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()