#!/usr/bin/env python3
"""Model evaluation module for MemPersist project.

This script performs comprehensive evaluation of all trained models,
including metrics calculation, visualization, SHAP analysis, and error analysis.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import traceback

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import shap
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.logging import RichHandler

# Configure logging with Rich
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)]
)
logger = logging.getLogger("mempersist.evaluate_models")

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PROCESSED_DIR, MODELS_DIR, FEATURES_DIR

# Initialize Rich console
console = Console()

# Set plot style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class ModelEvaluator:
    """Comprehensive model evaluator with SHAP analysis and visualization."""
    
    def __init__(self):
        """Initialize the model evaluator with test data and trained models."""
        self.models_dir = MODELS_DIR
        self.features_dir = FEATURES_DIR
        
        # Load test data
        self.X_test, self.y_test = self._load_test_data()
        
        # Load feature names
        self.feature_names = self._load_feature_names()
        
        # Load all trained models
        self.models = self._load_models()
        
        # Initialize results storage
        self.results = {}
        self.shap_values = {}
        self.error_analysis = {}
        
        logger.info(f"ModelEvaluator initialized")
        logger.info(f"Test samples: {len(self.X_test)}")
        logger.info(f"Features: {self.X_test.shape[1]}")
        logger.info(f"Models loaded: {list(self.models.keys())}")
    
    def _load_test_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load test data.
        
        Returns:
            Tuple[np.ndarray, np.ndarray]: (X_test, y_test)
        """
        X_path = PROCESSED_DIR / "X_test.csv"
        y_path = PROCESSED_DIR / "y_test.csv"
        
        if not X_path.exists() or not y_path.exists():
            raise FileNotFoundError("Test data files not found")
        
        X = pd.read_csv(X_path).values
        y = pd.read_csv(y_path).values.ravel()
        
        return X, y
    
    def _load_feature_names(self) -> List[str]:
        """Load feature names from metadata.
        
        Returns:
            List[str]: Feature names
        """
        # Try to load from split metadata
        metadata_path = PROCESSED_DIR / "split_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                return metadata.get('feature_names', [])
        
        # Try to load from selected features
        selected_path = MODELS_DIR / "selected_features.json"
        if selected_path.exists():
            with open(selected_path, 'r') as f:
                return json.load(f)
        
        # Fallback to generic names
        return [f"feature_{i}" for i in range(self.X_test.shape[1])]
    
    def _load_models(self) -> Dict[str, Any]:
        """Load all trained models from models directory.
        
        Returns:
            Dict: Model name -> model instance
        """
        models = {}
        model_files = list(self.models_dir.glob("*.pkl"))
        
        # Exclude non-model files
        exclude_patterns = ['scaler.pkl', 'feature_selector.pkl']
        model_files = [f for f in model_files if f.name not in exclude_patterns]
        
        for model_path in model_files:
            try:
                model_name = model_path.stem
                model = joblib.load(model_path)
                models[model_name] = model
                logger.debug(f"Loaded model: {model_name}")
            except Exception as e:
                logger.warning(f"Failed to load {model_path.name}: {e}")
        
        return models
    
    def evaluate_all_models(self) -> Dict[str, Dict]:
        """Evaluate all loaded models on test data.
        
        Returns:
            Dict: Model name -> evaluation results
        """
        console.print("\n[bold cyan]Evaluating all models...[/bold cyan]")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("[cyan]Evaluating models...", total=len(self.models))
            
            for model_name, model in self.models.items():
                try:
                    results = self._evaluate_single_model(model_name, model)
                    self.results[model_name] = results
                    progress.update(task, advance=1)
                except Exception as e:
                    logger.error(f"Error evaluating {model_name}: {e}")
                    logger.debug(traceback.format_exc())
                    progress.update(task, advance=1)
        
        # Save results
        self._save_results()
        
        return self.results
    
    def _evaluate_single_model(self, model_name: str, model: Any) -> Dict:
        """Evaluate a single model.
        
        Args:
            model_name: Name of the model
            model: Trained model instance
            
        Returns:
            Dict: Evaluation results
        """
        # Get predictions
        y_pred = model.predict(self.X_test)
        
        # Get probabilities if available
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(self.X_test)[:, 1]
        else:
            y_proba = None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred, zero_division=0),
            'recall': recall_score(self.y_test, y_pred, zero_division=0),
            'f1': f1_score(self.y_test, y_pred, zero_division=0),
        }
        
        # Add AUC-ROC if probabilities available
        if y_proba is not None:
            metrics['auc_roc'] = roc_auc_score(self.y_test, y_proba)
            # Get ROC curve data
            fpr, tpr, _ = roc_curve(self.y_test, y_proba)
            metrics['roc_data'] = {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist()
            }
        else:
            metrics['auc_roc'] = 0.0
            metrics['roc_data'] = None
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        metrics['confusion_matrix'] = {
            'tn': int(cm[0, 0]),
            'fp': int(cm[0, 1]),
            'fn': int(cm[1, 0]),
            'tp': int(cm[1, 1])
        }
        
        # Per-class metrics
        metrics['classification_report'] = classification_report(
            self.y_test, y_pred, output_dict=True
        )
        
        # Store predictions for error analysis
        metrics['predictions'] = {
            'true': self.y_test.tolist(),
            'pred': y_pred.tolist(),
            'proba': y_proba.tolist() if y_proba is not None else None
        }
        
        return metrics
    
    def generate_confusion_matrices(self) -> None:
        """Generate confusion matrix plots for all models."""
        if not self.results:
            logger.warning("No results to plot. Run evaluate_all_models first.")
            return
        
        n_models = len(self.results)
        n_cols = 3
        n_rows = (n_models + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        axes = axes.flatten() if n_models > 1 else [axes]
        
        for idx, (model_name, results) in enumerate(self.results.items()):
            cm_data = results['confusion_matrix']
            cm = np.array([
                [cm_data['tn'], cm_data['fp']],
                [cm_data['fn'], cm_data['tp']]
            ])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       xticklabels=['Clean', 'Infected'],
                       yticklabels=['Clean', 'Infected'])
            axes[idx].set_title(f'{model_name}\nAccuracy: {results["accuracy"]:.3f}')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        # Hide unused subplots
        for idx in range(len(self.results), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        # Save figure
        save_path = self.features_dir / "confusion_matrices.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved confusion matrices to {save_path}")
    
    def generate_roc_curves(self) -> None:
        """Generate ROC curves for all models on a single plot."""
        if not self.results:
            logger.warning("No results to plot. Run evaluate_all_models first.")
            return
        
        plt.figure(figsize=(10, 8))
        
        for model_name, results in self.results.items():
            if results['roc_data'] is not None:
                fpr = results['roc_data']['fpr']
                tpr = results['roc_data']['tpr']
                auc = results['auc_roc']
                plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})', linewidth=2)
        
        # Add diagonal line (random classifier)
        plt.plot([0, 1], [0, 1], 'k--', label='Random', alpha=0.5)
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - All Models')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        # Save figure
        save_path = self.features_dir / "roc_curves.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved ROC curves to {save_path}")
    
    def compute_shap_values(self, model_name: str = "xgboost", 
                           n_samples: int = 100) -> Optional[np.ndarray]:
        """Compute SHAP values for a specified model.
        
        Args:
            model_name: Name of model to explain
            n_samples: Number of samples to use for KernelExplainer
            
        Returns:
            Optional[np.ndarray]: SHAP values if successful
        """
        if model_name not in self.models:
            logger.error(f"Model {model_name} not found")
            return None
        
        model = self.models[model_name]
        
        console.print(f"\n[bold cyan]Computing SHAP values for {model_name}...[/bold cyan]")
        
        try:
            # Select appropriate explainer
            if 'xgb' in model_name.lower() or 'forest' in model_name.lower() or 'tree' in model_name.lower():
                # Tree-based models
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(self.X_test)
                
            elif 'logistic' in model_name.lower() or 'linear' in model_name.lower():
                # Linear models
                explainer = shap.LinearExplainer(model, self.X_test)
                shap_values = explainer.shap_values(self.X_test)
                
            else:
                # Other models (use KernelExplainer with background sample)
                background = shap.sample(self.X_test, min(100, len(self.X_test)))
                explainer = shap.KernelExplainer(model.predict_proba, background)
                shap_values = explainer.shap_values(self.X_test[:n_samples])
            
            # Handle multi-class output (take values for positive class)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # For binary classification
            
            self.shap_values[model_name] = shap_values
            
            # Generate SHAP plots
            self._generate_shap_plots(model_name, shap_values)
            
            # Save SHAP values
            shap_path = self.features_dir / f"shap_values_{model_name}.npy"
            np.save(shap_path, shap_values)
            logger.info(f"Saved SHAP values to {shap_path}")
            
            return shap_values
            
        except Exception as e:
            logger.error(f"Error computing SHAP values for {model_name}: {e}")
            logger.debug(traceback.format_exc())
            return None
    
    def _generate_shap_plots(self, model_name: str, shap_values: np.ndarray) -> None:
        """Generate SHAP summary and bar plots.
        
        Args:
            model_name: Name of the model
            shap_values: SHAP values array
        """
        # Summary plot (beeswarm)
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values, self.X_test, 
            feature_names=self.feature_names,
            show=False,
            max_display=20
        )
        plt.tight_layout()
        summary_path = self.features_dir / f"shap_summary_{model_name}.png"
        plt.savefig(summary_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved SHAP summary plot to {summary_path}")
        
        # Bar plot (mean absolute SHAP)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values, self.X_test,
            feature_names=self.feature_names,
            plot_type="bar",
            show=False,
            max_display=20
        )
        plt.tight_layout()
        bar_path = self.features_dir / f"shap_bar_{model_name}.png"
        plt.savefig(bar_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved SHAP bar plot to {bar_path}")
    
    def get_feature_importance_from_shap(self, model_name: str = "xgboost") -> pd.DataFrame:
        """Get feature importance from SHAP values.
        
        Args:
            model_name: Name of the model
            
        Returns:
            pd.DataFrame: Feature importance ranking
        """
        if model_name not in self.shap_values:
            logger.warning(f"No SHAP values for {model_name}. Computing now...")
            self.compute_shap_values(model_name)
        
        shap_values = self.shap_values.get(model_name)
        if shap_values is None:
            return pd.DataFrame()
        
        # Compute mean absolute SHAP values per feature
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'mean_abs_shap': mean_abs_shap
        })
        importance_df = importance_df.sort_values('mean_abs_shap', ascending=False)
        importance_df['rank'] = range(1, len(importance_df) + 1)
        
        return importance_df
    
    def analyze_errors(self, model_name: str = "xgboost") -> Dict:
        """Analyze false positives and false negatives for a model.
        
        Args:
            model_name: Name of the model to analyze
            
        Returns:
            Dict: Error analysis results
        """
        if model_name not in self.results:
            logger.error(f"No results for model {model_name}")
            return {}
        
        results = self.results[model_name]
        predictions = results['predictions']
        
        true_labels = np.array(predictions['true'])
        pred_labels = np.array(predictions['pred'])
        
        # Get sample IDs if available (would need to load from test data)
        # For now, use indices as sample IDs
        sample_ids = [f"sample_{i}" for i in range(len(true_labels))]
        
        # Identify errors
        fp_indices = np.where((pred_labels == 1) & (true_labels == 0))[0]
        fn_indices = np.where((pred_labels == 0) & (true_labels == 1))[0]
        
        # Get SHAP values for error analysis
        shap_values = self.shap_values.get(model_name)
        
        error_analysis = {
            'false_positives': [],
            'false_negatives': [],
            'summary': {
                'false_positives_count': len(fp_indices),
                'false_negatives_count': len(fn_indices),
                'total_errors': len(fp_indices) + len(fn_indices),
                'error_rate': (len(fp_indices) + len(fn_indices)) / len(true_labels)
            }
        }
        
        # Analyze false positives
        for idx in fp_indices[:10]:  # Limit to first 10 for analysis
            error_info = {
                'sample_id': sample_ids[idx],
                'true_label': 0,
                'predicted_label': 1,
                'confidence': predictions['proba'][idx] if predictions['proba'] else None,
                'top_features': []
            }
            
            # Get top contributing features from SHAP if available
            if shap_values is not None and idx < len(shap_values):
                shap_row = shap_values[idx]
                top_indices = np.argsort(np.abs(shap_row))[-3:]
                for feat_idx in top_indices:
                    error_info['top_features'].append({
                        'feature': self.feature_names[feat_idx],
                        'shap_value': float(shap_row[feat_idx])
                    })
            
            error_analysis['false_positives'].append(error_info)
        
        # Analyze false negatives
        for idx in fn_indices[:10]:
            error_info = {
                'sample_id': sample_ids[idx],
                'true_label': 1,
                'predicted_label': 0,
                'confidence': 1 - predictions['proba'][idx] if predictions['proba'] else None,
                'top_features': []
            }
            
            # Get top contributing features from SHAP if available
            if shap_values is not None and idx < len(shap_values):
                shap_row = shap_values[idx]
                top_indices = np.argsort(np.abs(shap_row))[-3:]
                for feat_idx in top_indices:
                    error_info['top_features'].append({
                        'feature': self.feature_names[feat_idx],
                        'shap_value': float(shap_row[feat_idx])
                    })
            
            error_analysis['false_negatives'].append(error_info)
        
        self.error_analysis[model_name] = error_analysis
        
        # Save error analysis
        error_path = MODELS_DIR / "error_analysis.json"
        with open(error_path, 'w') as f:
            json.dump(error_analysis, f, indent=2)
        
        logger.info(f"Saved error analysis to {error_path}")
        
        return error_analysis
    
    def _save_results(self) -> None:
        """Save evaluation results to JSON."""
        # Create serializable version of results
        serializable_results = {}
        for model_name, results in self.results.items():
            # Remove large arrays
            serializable_results[model_name] = {
                k: v for k, v in results.items() 
                if k not in ['predictions', 'roc_data']
            }
        
        results_path = MODELS_DIR / "evaluation_results.json"
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Saved evaluation results to {results_path}")
        
        # Also save as CSV for easy viewing
        df = self._create_results_dataframe()
        csv_path = MODELS_DIR / "evaluation_results.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved evaluation results CSV to {csv_path}")
    
    def _create_results_dataframe(self) -> pd.DataFrame:
        """Create DataFrame of results for easy viewing.
        
        Returns:
            pd.DataFrame: Results table
        """
        data = []
        
        for model_name, results in self.results.items():
            row = {
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1': results['f1'],
                'AUC-ROC': results['auc_roc'],
                'TP': results['confusion_matrix']['tp'],
                'TN': results['confusion_matrix']['tn'],
                'FP': results['confusion_matrix']['fp'],
                'FN': results['confusion_matrix']['fn']
            }
            data.append(row)
        
        return pd.DataFrame(data)
    
    def print_final_report(self) -> None:
        """Print comprehensive final evaluation report."""
        if not self.results:
            logger.warning("No results to report. Run evaluate_all_models first.")
            return
        
        console.print("\n[bold cyan]" + "="*60)
        console.print("              MODEL EVALUATION FINAL REPORT")
        console.print("="*60 + "[/bold cyan]\n")
        
        # Performance comparison table
        table = Table(title="Model Performance Comparison")
        table.add_column("Model", style="cyan")
        table.add_column("Accuracy", justify="right")
        table.add_column("Precision", justify="right")
        table.add_column("Recall", justify="right")
        table.add_column("F1", justify="right")
        table.add_column("AUC-ROC", justify="right")
        
        # Find best values for highlighting
        best_f1 = max((r['f1'] for r in self.results.values()), default=0)
        best_auc = max((r['auc_roc'] for r in self.results.values()), default=0)
        
        for model_name, results in self.results.items():
            f1_str = f"[green]{results['f1']:.4f}[/green]" if results['f1'] == best_f1 else f"{results['f1']:.4f}"
            auc_str = f"[green]{results['auc_roc']:.4f}[/green]" if results['auc_roc'] == best_auc else f"{results['auc_roc']:.4f}"
            
            table.add_row(
                model_name,
                f"{results['accuracy']:.4f}",
                f"{results['precision']:.4f}",
                f"{results['recall']:.4f}",
                f1_str,
                auc_str
            )
        
        console.print(table)
        
        # Confusion matrices summary
        console.print("\n[bold cyan]Confusion Matrices:[/bold cyan]")
        for model_name, results in self.results.items():
            cm = results['confusion_matrix']
            console.print(
                f"  {model_name:20} "
                f"TP:{cm['tp']:3} TN:{cm['tn']:3} "
                f"FP:{cm['fp']:3} FN:{cm['fn']:3}"
            )
        
        # Error analysis summary
        console.print("\n[bold cyan]Error Analysis:[/bold cyan]")
        for model_name in self.results.keys():
            if model_name in self.error_analysis:
                errors = self.error_analysis[model_name]['summary']
                console.print(
                    f"  {model_name:20} "
                    f"Errors: {errors['total_errors']:3} "
                    f"(FP: {errors['false_positives_count']}, "
                    f"FN: {errors['false_negatives_count']}) "
                    f"Rate: {errors['error_rate']:.2%}"
                )
        
        # Feature importance
        console.print("\n[bold cyan]Top 10 Most Important Features:[/bold cyan]")
        
        # Use SHAP from best model for feature importance
        best_model = max(self.results.items(), key=lambda x: x[1]['f1'])[0]
        
        if best_model in self.shap_values:
            importance_df = self.get_feature_importance_from_shap(best_model)
            if not importance_df.empty:
                imp_table = Table(title=f"Feature Importance ({best_model})")
                imp_table.add_column("Rank", style="cyan", justify="right")
                imp_table.add_column("Feature", style="white")
                imp_table.add_column("Mean |SHAP|", justify="right")
                
                for _, row in importance_df.head(10).iterrows():
                    imp_table.add_row(
                        str(int(row['rank'])),
                        row['feature'],
                        f"{row['mean_abs_shap']:.4f}"
                    )
                
                console.print(imp_table)
        
        # SHAP plots saved confirmation
        console.print("\n[bold cyan]Visualizations Saved:[/bold cyan]")
        console.print(f"  • Confusion matrices: {self.features_dir}/confusion_matrices.png")
        console.print(f"  • ROC curves: {self.features_dir}/roc_curves.png")
        
        if self.shap_values:
            console.print(f"  • SHAP summary plots: {self.features_dir}/shap_summary_*.png")
            console.print(f"  • SHAP bar plots: {self.features_dir}/shap_bar_*.png")
        
        console.print("\n[bold cyan]" + "="*60 + "[/bold cyan]")
    
    def run_complete_evaluation(self) -> Dict:
        """Run complete evaluation pipeline.
        
        Returns:
            Dict: Complete evaluation report
        """
        console.print("[bold cyan]Starting Complete Model Evaluation[/bold cyan]")
        
        # Step 1: Evaluate all models
        results = self.evaluate_all_models()
        
        # Step 2: Generate confusion matrices
        self.generate_confusion_matrices()
        
        # Step 3: Generate ROC curves
        self.generate_roc_curves()
        
        # Step 4: Compute SHAP values for best model
        best_model = max(results.items(), key=lambda x: x[1]['f1'])[0]
        self.compute_shap_values(best_model)
        
        # Step 5: Analyze errors for best model
        self.analyze_errors(best_model)
        
        # Step 6: Print final report
        self.print_final_report()
        
        # Create complete report
        complete_report = {
            'model_performance': results,
            'best_model': best_model,
            'error_analysis': self.error_analysis,
            'feature_importance': {
                model: self.get_feature_importance_from_shap(model).to_dict('records')
                for model in self.shap_values.keys()
            } if self.shap_values else {}
        }
        
        # Save complete report
        report_path = MODELS_DIR / "complete_evaluation_report.json"
        with open(report_path, 'w') as f:
            json.dump(complete_report, f, indent=2, default=str)
        
        logger.info(f"Saved complete evaluation report to {report_path}")
        
        return complete_report


def main() -> int:
    """Main entry point."""
    console.print("[bold cyan]MemPersist Model Evaluation Pipeline[/bold cyan]")
    console.print("=" * 60)
    
    try:
        # Check if test data exists
        test_files = [
            PROCESSED_DIR / "X_test.csv",
            PROCESSED_DIR / "y_test.csv"
        ]
        for file_path in test_files:
            if not file_path.exists():
                logger.error(f"Required test file not found: {file_path}")
                logger.error("Run preprocessing script first")
                return 1
        
        # Initialize evaluator
        evaluator = ModelEvaluator()
        
        if not evaluator.models:
            logger.error("No trained models found in models directory")
            return 1
        
        # Run complete evaluation
        report = evaluator.run_complete_evaluation()
        
        console.print("\n[bold green]Evaluation Complete![/bold green]")
        console.print(f"Best model: {report['best_model']}")
        
        return 0
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Evaluation interrupted by user[/yellow]")
        return 130
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return 1
    except Exception as e:
        logger.exception("Unexpected error")
        console.print(f"[red]Error: {e}[/red]")
        return 2


if __name__ == "__main__":
    sys.exit(main())