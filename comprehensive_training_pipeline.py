import os
import sys
import numpy as np
import tensorflow as tf
from datetime import datetime
import json
import argparse
import logging
from pathlib import Path

# Import our custom modules
from advanced_dataset_generator import AdvancedDatasetGenerator
from enhanced_model_trainer import EnhancedModelTrainer
from advanced_data_augmentation import AdvancedDataAugmentation
from model_evaluation_framework import ModelEvaluationFramework

class ComprehensiveTrainingPipeline:
    def __init__(self, config=None):
        self.config = config or self.get_default_config()
        self.setup_logging()
        self.setup_directories()
        
        print("🚀 Comprehensive Training Pipeline initialized")
        print(f"📊 Configuration: {json.dumps(self.config, indent=2)}")
    
    def get_default_config(self):
        """Get default configuration for the training pipeline"""
        return {
            'dataset': {
                'base_dir': 'dataset_enhanced',
                'images_per_category': 300,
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
                'models_to_train': ['EfficientNet', 'ResNet', 'MobileNet'],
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
                'models_dir': 'enhanced_models_v2',
                'logs_dir': 'training_logs',
                'results_dir': 'training_results'
            }
        }
    
    def setup_logging(self):
        """Setup comprehensive logging"""
        log_dir = self.config['output']['logs_dir']
        os.makedirs(log_dir, exist_ok=True)
        
        # Create log filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'training_pipeline_{timestamp}.log')
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("🔧 Logging system initialized")
    
    def setup_directories(self):
        """Setup all required directories"""
        directories = [
            self.config['dataset']['base_dir'],
            self.config['output']['models_dir'],
            self.config['output']['logs_dir'],
            self.config['output']['results_dir']
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            self.logger.info(f"📁 Directory created/verified: {directory}")
    
    def step1_generate_dataset(self):
        """Step 1: Generate enhanced dataset"""
        self.logger.info("🎯 Step 1: Generating enhanced dataset...")
        
        try:
            # Initialize dataset generator
            generator = AdvancedDatasetGenerator(
                base_dir=self.config['dataset']['base_dir']
            )
            
            # Generate dataset
            dataset_stats = generator.generate_advanced_dataset(
                images_per_category=self.config['dataset']['images_per_category'],
                challenging_ratio=self.config['dataset']['challenging_ratio']
            )
            
            # Save dataset configuration
            dataset_config = {
                'generation_date': datetime.now().isoformat(),
                'config': self.config['dataset'],
                'statistics': dataset_stats
            }
            
            config_path = os.path.join(
                self.config['dataset']['base_dir'], 
                'dataset_config.json'
            )
            
            with open(config_path, 'w') as f:
                json.dump(dataset_config, f, indent=2)
            
            self.logger.info(f"✅ Step 1 completed: Dataset generated with {dataset_stats['total_saved']} images")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Step 1 failed: {e}")
            return False
    
    def step2_setup_augmentation(self):
        """Step 2: Setup advanced data augmentation"""
        self.logger.info("🎨 Step 2: Setting up advanced data augmentation...")
        
        try:
            # Initialize augmentation system
            self.augmenter = AdvancedDataAugmentation(img_size=(224, 224))
            
            # Create augmented data generators
            dataset_path = self.config['dataset']['base_dir']
            
            self.train_generator = self.augmenter.create_keras_generator(
                directory=os.path.join(dataset_path, 'train'),
                batch_size=self.config['training']['batch_size'],
                augmentation_level=self.config['augmentation']['train_level']
            )
            
            self.val_generator = self.augmenter.create_keras_generator(
                directory=os.path.join(dataset_path, 'validation'),
                batch_size=self.config['training']['batch_size'],
                augmentation_level=self.config['augmentation']['val_level']
            )
            
            self.test_generator = self.augmenter.create_keras_generator(
                directory=os.path.join(dataset_path, 'test'),
                batch_size=self.config['training']['batch_size'],
                augmentation_level='light'  # Minimal augmentation for testing
            )
            
            self.logger.info("✅ Step 2 completed: Data augmentation setup complete")
            self.logger.info(f"📊 Training samples: {self.train_generator.samples}")
            self.logger.info(f"📊 Validation samples: {self.val_generator.samples}")
            self.logger.info(f"📊 Test samples: {self.test_generator.samples}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Step 2 failed: {e}")
            return False
    
    def step3_train_models(self):
        """Step 3: Train multiple models with advanced techniques"""
        self.logger.info("🏋️ Step 3: Training models with advanced techniques...")
        
        try:
            # Initialize enhanced trainer
            trainer = EnhancedModelTrainer(
                dataset_path=self.config['dataset']['base_dir'],
                model_save_path=self.config['output']['models_dir']
            )
            
            # Override data generators with our augmented ones
            trainer.train_generator = self.train_generator
            trainer.val_generator = self.val_generator
            trainer.test_generator = self.test_generator
            
            # Train models
            self.trained_models, self.ensemble_model, self.training_results = trainer.train_all_models()
            
            # Save training configuration
            training_config = {
                'training_date': datetime.now().isoformat(),
                'config': self.config['training'],
                'models_trained': self.config['training']['models_to_train'],
                'training_results': self.training_results
            }
            
            config_path = os.path.join(
                self.config['output']['models_dir'],
                'training_config.json'
            )
            
            with open(config_path, 'w') as f:
                json.dump(training_config, f, indent=2)
            
            self.logger.info(f"✅ Step 3 completed: {len(self.trained_models)} models trained successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Step 3 failed: {e}")
            return False
    
    def step4_comprehensive_evaluation(self):
        """Step 4: Comprehensive model evaluation"""
        self.logger.info("📊 Step 4: Running comprehensive model evaluation...")
        
        try:
            # Initialize evaluation framework
            evaluator = ModelEvaluationFramework(
                models_path=self.config['output']['models_dir'],
                test_data_path=os.path.join(self.config['dataset']['base_dir'], 'test')
            )
            
            # Run comprehensive evaluation
            evaluation_results = evaluator.run_comprehensive_evaluation()
            
            # Save evaluation summary
            evaluation_summary = {
                'evaluation_date': datetime.now().isoformat(),
                'config': self.config['evaluation'],
                'results': evaluation_results
            }
            
            summary_path = os.path.join(
                self.config['output']['results_dir'],
                'evaluation_summary.json'
            )
            
            with open(summary_path, 'w') as f:
                json.dump(evaluation_summary, f, indent=2)
            
            self.logger.info(f"✅ Step 4 completed: Evaluation of {len(evaluation_results)} models completed")
            return evaluation_results
            
        except Exception as e:
            self.logger.error(f"❌ Step 4 failed: {e}")
            return None
    
    def step5_generate_final_report(self, evaluation_results):
        """Step 5: Generate comprehensive final report"""
        self.logger.info("📝 Step 5: Generating comprehensive final report...")
        
        try:
            # Create comprehensive report
            report_content = self.create_comprehensive_report(evaluation_results)
            
            # Save report
            report_path = os.path.join(
                self.config['output']['results_dir'],
                'comprehensive_training_report.md'
            )
            
            with open(report_path, 'w') as f:
                f.write(report_content)
            
            # Create executive summary
            summary = self.create_executive_summary(evaluation_results)
            
            summary_path = os.path.join(
                self.config['output']['results_dir'],
                'executive_summary.json'
            )
            
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)
            
            self.logger.info(f"✅ Step 5 completed: Final report generated")
            self.logger.info(f"📄 Report saved to: {report_path}")
            self.logger.info(f"📋 Summary saved to: {summary_path}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Step 5 failed: {e}")
            return False
    
    def create_comprehensive_report(self, evaluation_results):
        """Create comprehensive training report"""
        report = []
        report.append("# Comprehensive Model Training Report\n")
        report.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report.append("\n---\n")
        
        # Executive Summary
        report.append("## Executive Summary\n")
        if evaluation_results:
            best_model = max(evaluation_results, key=lambda x: x['overall_accuracy'])
            report.append(f"- **Best Performing Model:** {best_model['model_name']}\n")
            report.append(f"- **Best Accuracy:** {best_model['overall_accuracy']:.4f}\n")
            report.append(f"- **Total Models Trained:** {len(evaluation_results)}\n")
            report.append(f"- **Dataset Size:** {best_model['dataset_size']} test images\n")
        
        # Configuration Summary
        report.append("\n## Configuration Summary\n")
        report.append(f"- **Dataset Images per Category:** {self.config['dataset']['images_per_category']}\n")
        report.append(f"- **Challenging Examples Ratio:** {self.config['dataset']['challenging_ratio']}\n")
        report.append(f"- **Training Epochs:** {self.config['training']['epochs']}\n")
        report.append(f"- **Batch Size:** {self.config['training']['batch_size']}\n")
        report.append(f"- **Augmentation Level:** {self.config['augmentation']['train_level']}\n")
        
        # Model Performance Details
        if evaluation_results:
            report.append("\n## Model Performance Details\n")
            report.append("| Model | Accuracy | Precision | Recall | F1-Score | Inference Time |\n")
            report.append("|-------|----------|-----------|--------|----------|----------------|\n")
            
            for result in evaluation_results:
                model_name = result['model_name']
                accuracy = result['overall_accuracy']
                precision = result['classification_report']['macro avg']['precision']
                recall = result['classification_report']['macro avg']['recall']
                f1_score = result['classification_report']['macro avg']['f1-score']
                inference_time = result['performance_metrics']['inference_time_per_image']
                
                report.append(
                    f"| {model_name} | {accuracy:.4f} | {precision:.4f} | "
                    f"{recall:.4f} | {f1_score:.4f} | {inference_time:.4f}s |\n"
                )
        
        # Training Pipeline Steps
        report.append("\n## Training Pipeline Steps\n")
        report.append("1. **Dataset Generation:** Advanced dataset with challenging examples\n")
        report.append("2. **Data Augmentation:** Heavy augmentation with geometric, color, and noise transforms\n")
        report.append("3. **Model Training:** Multiple architectures with transfer learning\n")
        report.append("4. **Evaluation:** Comprehensive metrics and visualizations\n")
        report.append("5. **Reporting:** Detailed analysis and recommendations\n")
        
        # Recommendations
        report.append("\n## Recommendations\n")
        if evaluation_results:
            best_model = max(evaluation_results, key=lambda x: x['overall_accuracy'])
            fastest_model = min(evaluation_results, key=lambda x: x['performance_metrics']['inference_time_per_image'])
            
            report.append(f"- **For Production:** Use {best_model['model_name']} for best accuracy\n")
            report.append(f"- **For Real-time Applications:** Use {fastest_model['model_name']} for speed\n")
            report.append("- **For Ensemble:** Combine top 3 models for maximum performance\n")
            report.append("- **For Mobile:** Consider MobileNet variants for deployment\n")
        
        return ''.join(report)
    
    def create_executive_summary(self, evaluation_results):
        """Create executive summary"""
        if not evaluation_results:
            return {"status": "No evaluation results available"}
        
        best_model = max(evaluation_results, key=lambda x: x['overall_accuracy'])
        fastest_model = min(evaluation_results, key=lambda x: x['performance_metrics']['inference_time_per_image'])
        
        summary = {
            'pipeline_completion_date': datetime.now().isoformat(),
            'total_models_trained': len(evaluation_results),
            'best_model': {
                'name': best_model['model_name'],
                'accuracy': best_model['overall_accuracy'],
                'precision': best_model['classification_report']['macro avg']['precision'],
                'recall': best_model['classification_report']['macro avg']['recall'],
                'f1_score': best_model['classification_report']['macro avg']['f1-score']
            },
            'fastest_model': {
                'name': fastest_model['model_name'],
                'inference_time': fastest_model['performance_metrics']['inference_time_per_image'],
                'accuracy': fastest_model['overall_accuracy']
            },
            'dataset_statistics': {
                'images_per_category': self.config['dataset']['images_per_category'],
                'challenging_ratio': self.config['dataset']['challenging_ratio'],
                'test_images': best_model['dataset_size']
            },
            'training_configuration': self.config,
            'improvement_recommendations': [
                "Consider increasing dataset size for better generalization",
                "Experiment with different augmentation strategies",
                "Try ensemble methods for production deployment",
                "Implement hard negative mining for difficult cases"
            ]
        }
        
        return summary
    
    def run_complete_pipeline(self):
        """Run the complete training pipeline"""
        self.logger.info("🚀 Starting comprehensive training pipeline...")
        
        pipeline_start_time = datetime.now()
        
        try:
            # Step 1: Generate Dataset
            if not self.step1_generate_dataset():
                raise Exception("Dataset generation failed")
            
            # Step 2: Setup Augmentation
            if not self.step2_setup_augmentation():
                raise Exception("Augmentation setup failed")
            
            # Step 3: Train Models
            if not self.step3_train_models():
                raise Exception("Model training failed")
            
            # Step 4: Comprehensive Evaluation
            evaluation_results = self.step4_comprehensive_evaluation()
            if evaluation_results is None:
                raise Exception("Model evaluation failed")
            
            # Step 5: Generate Final Report
            if not self.step5_generate_final_report(evaluation_results):
                raise Exception("Report generation failed")
            
            # Calculate total time
            pipeline_end_time = datetime.now()
            total_time = pipeline_end_time - pipeline_start_time
            
            self.logger.info(f"🎉 Complete pipeline finished successfully!")
            self.logger.info(f"⏱️ Total time: {total_time}")
            self.logger.info(f"📊 Best model accuracy: {max(evaluation_results, key=lambda x: x['overall_accuracy'])['overall_accuracy']:.4f}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Pipeline failed: {e}")
            return False

def main():
    """Main function to run the training pipeline"""
    parser = argparse.ArgumentParser(description='Comprehensive Model Training Pipeline')
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--images-per-category', type=int, default=300, help='Images per category')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = None
    
    # Override with command line arguments
    if config is None:
        pipeline = ComprehensiveTrainingPipeline()
        config = pipeline.config
    
    if args.images_per_category:
        config['dataset']['images_per_category'] = args.images_per_category
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    
    # Initialize and run pipeline
    pipeline = ComprehensiveTrainingPipeline(config)
    success = pipeline.run_complete_pipeline()
    
    if success:
        print("\n🎉 Training pipeline completed successfully!")
        print(f"📁 Results saved to: {config['output']['results_dir']}")
        print(f"🤖 Models saved to: {config['output']['models_dir']}")
    else:
        print("\n❌ Training pipeline failed. Check logs for details.")
        sys.exit(1)

if __name__ == "__main__":
    main()