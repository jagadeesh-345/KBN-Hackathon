import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime
import pandas as pd
from pathlib import Path
import time
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluationFramework:
    def __init__(self, models_path="enhanced_models", test_data_path="dataset_advanced/test"):
        self.models_path = models_path
        self.test_data_path = test_data_path
        self.class_names = ['garbage', 'potholes', 'others']
        self.img_size = (224, 224)
        
        # Create evaluation results directory
        self.results_path = os.path.join(models_path, "evaluation_results")
        os.makedirs(self.results_path, exist_ok=True)
        
        print(f"🔬 Model Evaluation Framework initialized")
        print(f"📂 Models path: {models_path}")
        print(f"🧪 Test data path: {test_data_path}")
        print(f"📊 Results will be saved to: {self.results_path}")
    
    def load_test_data(self):
        """Load and preprocess test data"""
        print("📥 Loading test data...")
        
        test_images = []
        test_labels = []
        test_filenames = []
        
        for class_idx, class_name in enumerate(self.class_names):
            class_path = os.path.join(self.test_data_path, class_name)
            if not os.path.exists(class_path):
                print(f"⚠️ Warning: {class_path} does not exist")
                continue
            
            for filename in os.listdir(class_path):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(class_path, filename)
                    
                    # Load and preprocess image
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = cv2.resize(img, self.img_size)
                        img = img.astype(np.float32) / 255.0
                        
                        test_images.append(img)
                        test_labels.append(class_idx)
                        test_filenames.append(f"{class_name}/{filename}")
        
        test_images = np.array(test_images)
        test_labels = np.array(test_labels)
        
        print(f"✅ Loaded {len(test_images)} test images")
        print(f"📊 Class distribution: {dict(zip(self.class_names, np.bincount(test_labels)))}")
        
        return test_images, test_labels, test_filenames
    
    def load_model(self, model_path):
        """Load a trained model"""
        try:
            model = keras.models.load_model(model_path)
            print(f"✅ Loaded model: {os.path.basename(model_path)}")
            return model
        except Exception as e:
            print(f"❌ Error loading model {model_path}: {e}")
            return None
    
    def evaluate_single_model(self, model, model_name, test_images, test_labels, test_filenames):
        """Comprehensive evaluation of a single model"""
        print(f"🔍 Evaluating {model_name}...")
        
        # Get predictions
        start_time = time.time()
        predictions = model.predict(test_images, batch_size=32, verbose=0)
        inference_time = time.time() - start_time
        
        predicted_classes = np.argmax(predictions, axis=1)
        predicted_probs = np.max(predictions, axis=1)
        
        # Basic metrics
        accuracy = np.mean(predicted_classes == test_labels)
        
        # Detailed classification report
        report = classification_report(
            test_labels, predicted_classes,
            target_names=self.class_names,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(test_labels, predicted_classes)
        
        # Per-class analysis
        class_analysis = {}
        for i, class_name in enumerate(self.class_names):
            class_mask = test_labels == i
            if np.sum(class_mask) > 0:
                class_predictions = predicted_classes[class_mask]
                class_accuracy = np.mean(class_predictions == i)
                class_confidence = np.mean(predicted_probs[class_mask])
                
                class_analysis[class_name] = {
                    'accuracy': float(class_accuracy),
                    'avg_confidence': float(class_confidence),
                    'sample_count': int(np.sum(class_mask))
                }
        
        # Confidence analysis
        confidence_stats = {
            'mean_confidence': float(np.mean(predicted_probs)),
            'std_confidence': float(np.std(predicted_probs)),
            'min_confidence': float(np.min(predicted_probs)),
            'max_confidence': float(np.max(predicted_probs))
        }
        
        # Error analysis - find misclassified samples
        misclassified_indices = np.where(predicted_classes != test_labels)[0]
        error_analysis = []
        
        for idx in misclassified_indices[:20]:  # Top 20 errors
            error_info = {
                'filename': test_filenames[idx],
                'true_class': self.class_names[test_labels[idx]],
                'predicted_class': self.class_names[predicted_classes[idx]],
                'confidence': float(predicted_probs[idx]),
                'prediction_scores': predictions[idx].tolist()
            }
            error_analysis.append(error_info)
        
        # Performance metrics
        performance_metrics = {
            'inference_time_total': float(inference_time),
            'inference_time_per_image': float(inference_time / len(test_images)),
            'fps': float(len(test_images) / inference_time)
        }
        
        # Compile results
        evaluation_results = {
            'model_name': model_name,
            'evaluation_date': datetime.now().isoformat(),
            'dataset_size': len(test_images),
            'overall_accuracy': float(accuracy),
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'class_analysis': class_analysis,
            'confidence_stats': confidence_stats,
            'error_analysis': error_analysis,
            'performance_metrics': performance_metrics
        }
        
        return evaluation_results, predictions
    
    def create_visualizations(self, model_name, evaluation_results, predictions, test_labels):
        """Create comprehensive visualizations"""
        print(f"📊 Creating visualizations for {model_name}...")
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Confusion Matrix
        plt.figure(figsize=(10, 8))
        cm = np.array(evaluation_results['confusion_matrix'])
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Create subplot for both raw and normalized
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Raw confusion matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, yticklabels=self.class_names, ax=ax1)
        ax1.set_title(f'{model_name} - Confusion Matrix (Raw Counts)')
        ax1.set_ylabel('True Label')
        ax1.set_xlabel('Predicted Label')
        
        # Normalized confusion matrix
        sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names, ax=ax2)
        ax2.set_title(f'{model_name} - Confusion Matrix (Normalized)')
        ax2.set_ylabel('True Label')
        ax2.set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_path, f'{model_name}_confusion_matrices.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Class Performance Bar Chart
        plt.figure(figsize=(12, 8))
        
        class_names = list(evaluation_results['class_analysis'].keys())
        accuracies = [evaluation_results['class_analysis'][cls]['accuracy'] for cls in class_names]
        confidences = [evaluation_results['class_analysis'][cls]['avg_confidence'] for cls in class_names]
        
        x = np.arange(len(class_names))
        width = 0.35
        
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        # Accuracy bars
        bars1 = ax1.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
        ax1.set_ylabel('Accuracy', color='blue')
        ax1.set_ylim(0, 1)
        ax1.tick_params(axis='y', labelcolor='blue')
        
        # Confidence bars on secondary axis
        ax2 = ax1.twinx()
        bars2 = ax2.bar(x + width/2, confidences, width, label='Avg Confidence', 
                        alpha=0.8, color='orange')
        ax2.set_ylabel('Average Confidence', color='orange')
        ax2.set_ylim(0, 1)
        ax2.tick_params(axis='y', labelcolor='orange')
        
        # Labels and title
        ax1.set_xlabel('Classes')
        ax1.set_title(f'{model_name} - Per-Class Performance')
        ax1.set_xticks(x)
        ax1.set_xticklabels(class_names)
        
        # Add value labels on bars
        for bar, val in zip(bars1, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom')
        
        for bar, val in zip(bars2, confidences):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom')
        
        # Legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_path, f'{model_name}_class_performance.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Confidence Distribution
        plt.figure(figsize=(12, 8))
        
        predicted_classes = np.argmax(predictions, axis=1)
        max_probs = np.max(predictions, axis=1)
        
        # Create subplots for each class
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        # Overall confidence distribution
        axes[0].hist(max_probs, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0].set_title('Overall Confidence Distribution')
        axes[0].set_xlabel('Confidence Score')
        axes[0].set_ylabel('Frequency')
        axes[0].axvline(np.mean(max_probs), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(max_probs):.3f}')
        axes[0].legend()
        
        # Per-class confidence distributions
        for i, class_name in enumerate(self.class_names):
            class_mask = predicted_classes == i
            if np.sum(class_mask) > 0:
                class_confidences = max_probs[class_mask]
                axes[i+1].hist(class_confidences, bins=20, alpha=0.7, 
                              color=sns.color_palette()[i], edgecolor='black')
                axes[i+1].set_title(f'{class_name.title()} - Confidence Distribution')
                axes[i+1].set_xlabel('Confidence Score')
                axes[i+1].set_ylabel('Frequency')
                axes[i+1].axvline(np.mean(class_confidences), color='red', linestyle='--',
                                 label=f'Mean: {np.mean(class_confidences):.3f}')
                axes[i+1].legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_path, f'{model_name}_confidence_distributions.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Visualizations saved for {model_name}")
    
    def compare_models(self, all_results):
        """Create model comparison visualizations and analysis"""
        print("📊 Creating model comparison analysis...")
        
        # Extract comparison data
        model_names = [result['model_name'] for result in all_results]
        accuracies = [result['overall_accuracy'] for result in all_results]
        
        # Per-class accuracies
        class_accuracies = {class_name: [] for class_name in self.class_names}
        inference_times = []
        
        for result in all_results:
            for class_name in self.class_names:
                if class_name in result['class_analysis']:
                    class_accuracies[class_name].append(result['class_analysis'][class_name]['accuracy'])
                else:
                    class_accuracies[class_name].append(0)
            
            inference_times.append(result['performance_metrics']['inference_time_per_image'])
        
        # 1. Overall Accuracy Comparison
        plt.figure(figsize=(12, 8))
        
        bars = plt.bar(model_names, accuracies, color=sns.color_palette("husl", len(model_names)))
        plt.title('Model Accuracy Comparison', fontsize=16, fontweight='bold')
        plt.ylabel('Accuracy', fontsize=12)
        plt.xlabel('Models', fontsize=12)
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_path, 'model_accuracy_comparison.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Per-Class Performance Heatmap
        plt.figure(figsize=(10, 8))
        
        # Create matrix for heatmap
        performance_matrix = []
        for model_name in model_names:
            model_row = []
            for class_name in self.class_names:
                # Find the result for this model
                model_result = next(r for r in all_results if r['model_name'] == model_name)
                if class_name in model_result['class_analysis']:
                    model_row.append(model_result['class_analysis'][class_name]['accuracy'])
                else:
                    model_row.append(0)
            performance_matrix.append(model_row)
        
        performance_matrix = np.array(performance_matrix)
        
        sns.heatmap(performance_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                   xticklabels=self.class_names, yticklabels=model_names,
                   cbar_kws={'label': 'Accuracy'})
        plt.title('Per-Class Accuracy Heatmap', fontsize=16, fontweight='bold')
        plt.xlabel('Classes', fontsize=12)
        plt.ylabel('Models', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_path, 'per_class_accuracy_heatmap.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Performance vs Speed Trade-off
        plt.figure(figsize=(10, 8))
        
        scatter = plt.scatter(inference_times, accuracies, 
                            s=100, c=range(len(model_names)), 
                            cmap='viridis', alpha=0.7)
        
        # Add model labels
        for i, (x, y, name) in enumerate(zip(inference_times, accuracies, model_names)):
            plt.annotate(name, (x, y), xytext=(5, 5), textcoords='offset points',
                        fontsize=10, fontweight='bold')
        
        plt.xlabel('Inference Time per Image (seconds)', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Model Performance vs Speed Trade-off', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_path, 'performance_speed_tradeoff.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create comparison summary
        comparison_summary = {
            'comparison_date': datetime.now().isoformat(),
            'models_compared': len(all_results),
            'best_overall_accuracy': {
                'model': model_names[np.argmax(accuracies)],
                'accuracy': float(max(accuracies))
            },
            'fastest_model': {
                'model': model_names[np.argmin(inference_times)],
                'inference_time': float(min(inference_times))
            },
            'detailed_comparison': all_results
        }
        
        with open(os.path.join(self.results_path, 'model_comparison_summary.json'), 'w') as f:
            json.dump(comparison_summary, f, indent=2)
        
        print(f"✅ Model comparison analysis completed")
        print(f"🏆 Best model: {comparison_summary['best_overall_accuracy']['model']} "
              f"({comparison_summary['best_overall_accuracy']['accuracy']:.4f} accuracy)")
        
        return comparison_summary
    
    def run_comprehensive_evaluation(self):
        """Run comprehensive evaluation on all available models"""
        print("🚀 Starting comprehensive model evaluation...")
        
        # Load test data
        test_images, test_labels, test_filenames = self.load_test_data()
        
        if len(test_images) == 0:
            print("❌ No test data found!")
            return
        
        # Find all model files
        model_files = []
        for file in os.listdir(self.models_path):
            if file.endswith('.h5'):
                model_files.append(file)
        
        if not model_files:
            print("❌ No model files found!")
            return
        
        print(f"📋 Found {len(model_files)} models to evaluate")
        
        all_results = []
        all_predictions = {}
        
        # Evaluate each model
        for model_file in model_files:
            model_path = os.path.join(self.models_path, model_file)
            model_name = model_file.replace('.h5', '')
            
            print(f"\n{'='*60}")
            print(f"Evaluating: {model_name}")
            print(f"{'='*60}")
            
            # Load and evaluate model
            model = self.load_model(model_path)
            if model is not None:
                try:
                    results, predictions = self.evaluate_single_model(
                        model, model_name, test_images, test_labels, test_filenames
                    )
                    
                    # Create visualizations
                    self.create_visualizations(model_name, results, predictions, test_labels)
                    
                    # Save individual results
                    with open(os.path.join(self.results_path, f'{model_name}_detailed_results.json'), 'w') as f:
                        json.dump(results, f, indent=2)
                    
                    all_results.append(results)
                    all_predictions[model_name] = predictions
                    
                    print(f"✅ {model_name} evaluation completed")
                    
                except Exception as e:
                    print(f"❌ Error evaluating {model_name}: {e}")
        
        # Create comparison analysis
        if len(all_results) > 1:
            comparison_summary = self.compare_models(all_results)
        
        # Generate final report
        self.generate_final_report(all_results)
        
        print(f"\n🎉 Comprehensive evaluation completed!")
        print(f"📊 Results saved to: {self.results_path}")
        
        return all_results
    
    def generate_final_report(self, all_results):
        """Generate a comprehensive final report"""
        print("📝 Generating final evaluation report...")
        
        report_content = []
        report_content.append("# Model Evaluation Report\n")
        report_content.append(f"**Evaluation Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report_content.append(f"**Number of Models Evaluated:** {len(all_results)}\n")
        report_content.append("\n---\n")
        
        # Summary table
        report_content.append("## Model Performance Summary\n")
        report_content.append("| Model | Overall Accuracy | Avg Inference Time | Best Class | Worst Class |\n")
        report_content.append("|-------|------------------|-------------------|------------|-------------|\n")
        
        for result in all_results:
            model_name = result['model_name']
            accuracy = result['overall_accuracy']
            inference_time = result['performance_metrics']['inference_time_per_image']
            
            # Find best and worst performing classes
            class_accs = {k: v['accuracy'] for k, v in result['class_analysis'].items()}
            best_class = max(class_accs, key=class_accs.get)
            worst_class = min(class_accs, key=class_accs.get)
            
            report_content.append(
                f"| {model_name} | {accuracy:.4f} | {inference_time:.4f}s | "
                f"{best_class} ({class_accs[best_class]:.3f}) | "
                f"{worst_class} ({class_accs[worst_class]:.3f}) |\n"
            )
        
        report_content.append("\n---\n")
        
        # Detailed analysis for each model
        for result in all_results:
            report_content.append(f"## {result['model_name']} - Detailed Analysis\n")
            report_content.append(f"**Overall Accuracy:** {result['overall_accuracy']:.4f}\n")
            report_content.append(f"**Dataset Size:** {result['dataset_size']} images\n")
            
            # Per-class performance
            report_content.append("\n### Per-Class Performance\n")
            for class_name, class_data in result['class_analysis'].items():
                report_content.append(
                    f"- **{class_name.title()}:** {class_data['accuracy']:.4f} accuracy, "
                    f"{class_data['avg_confidence']:.4f} avg confidence "
                    f"({class_data['sample_count']} samples)\n"
                )
            
            # Top errors
            if result['error_analysis']:
                report_content.append("\n### Top Misclassifications\n")
                for i, error in enumerate(result['error_analysis'][:5]):
                    report_content.append(
                        f"{i+1}. {error['filename']}: {error['true_class']} → "
                        f"{error['predicted_class']} (confidence: {error['confidence']:.3f})\n"
                    )
            
            report_content.append("\n---\n")
        
        # Save report
        report_path = os.path.join(self.results_path, 'evaluation_report.md')
        with open(report_path, 'w') as f:
            f.writelines(report_content)
        
        print(f"✅ Final report saved to: {report_path}")

if __name__ == "__main__":
    # Initialize evaluation framework
    evaluator = ModelEvaluationFramework(
        models_path="enhanced_models",
        test_data_path="dataset_advanced/test"
    )
    
    # Run comprehensive evaluation
    results = evaluator.run_comprehensive_evaluation()
    
    print("\n✅ Model evaluation framework completed!")
    print("📊 Check the evaluation_results folder for detailed analysis.")