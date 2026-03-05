#!/usr/bin/env python3
"""Model training module for MemPersist project.

This module trains and tunes all 5 ML models for memory forensics classification,
performs hyperparameter optimization, and saves the best models.
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import traceback

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from xgboost import XGBClassifier
from rich.console import Console
from rich.table import Table
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn,
    TaskProgressColumn, TimeRemainingColumn
)
from rich.logging import RichHandler

# Configure logging with Rich
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)]
)
logger = logging.getLogger("mempersist.train_models")

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PROCESSED_DIR, MODELS_DIR

# Initialize Rich console
console = Console()


class ModelTrainer:
    """Trains and evaluates multiple ML models for memory forensics."""
    
    def __init__(self):
        """Initialize the model trainer with training and validation data."""
        self.models_dir = MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # Load data
        self.X_train, self.y_train = self._load_data('train')
        self.X_val, self.y_val = self._load_data('val')
        
        # Load feature names
        self.feature_names = self._load_feature_names()
        
        # Initialize results storage
        self.results = {}
        self.training_times = {}
        self.best_models = {}
        
        logger.info(f"ModelTrainer initialized")
        logger.info(f"Training samples: {len(self.X_train)}")
        logger.info(f"Validation samples: {len(self.X_val)}")
        logger.info(f"Features: {self.X_train.shape[1]}")
    
    def _load_data(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load training or validation data.
        
        Args:
            split: Data split ('train', 'val', or 'test')
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (X, y)
        """
        X_path = PROCESSED_DIR / f"X_{split}.csv"
        y_path = PROCESSED_DIR / f"y_{split}.csv"
        
        if not X_path.exists() or not y_path.exists():
            raise FileNotFoundError(f"Data files for {split} split not found")
        
        X = pd.read_csv(X_path).values
        y = pd.read_csv(y_path).values.ravel()
        
        logger.debug(f"Loaded {split} data: X shape {X.shape}, y shape {y.shape}")
        return X, y
    
    def _load_feature_names(self) -> List[str]:
        """Load feature names from split metadata.
        
        Returns:
            List[str]: List of feature names
        """
        metadata_path = PROCESSED_DIR / "split_metadata.json"
        
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                return metadata.get('feature_names', [])
        
        logger.warning("Feature names metadata not found, using generic names")
        return [f"feature_{i}" for i in range(self.X_train.shape[1])]
    
    def define_models(self) -> Dict[str, Tuple[Any, Dict]]:
        """Define all models and their hyperparameter grids.
        
        Returns:
            Dict: Model name -> (model instance, param_grid)
        """
        models = {
            "logistic_regression": (
                LogisticRegression(
                    random_state=42,
                    max_iter=1000,
                    class_weight='balanced',
                    n_jobs=-1
                ),
                {
                    "C": [0.01, 0.1, 1.0, 10.0],
                    "solver": ["lbfgs", "liblinear"],
                    "penalty": ["l2"]  # lbfgs only supports l2
                }
            ),
            
            "random_forest": (
                RandomForestClassifier(
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1
                ),
                {
                    "n_estimators": [50, 100, 200, 300],
                    "max_depth": [10, 20, 30, None],
                    "min_samples_split": [2, 5, 10],
                    "min_samples_leaf": [1, 2, 4],
                    "max_features": ["sqrt", "log2"]
                }
            ),
            
            "xgboost": (
                XGBClassifier(
                    random_state=42,
                    eval_metric="logloss",
                    use_label_encoder=False,
                    n_jobs=-1
                ),
                {
                    "learning_rate": [0.01, 0.05, 0.1, 0.3],
                    "max_depth": [3, 5, 7, 9],
                    "n_estimators": [100, 200, 300],
                    "subsample": [0.8, 0.9, 1.0],
                    "colsample_bytree": [0.8, 0.9, 1.0],
                    "scale_pos_weight": [1, 1.5, 2.0]
                }
            ),
            
            "svm": (
                SVC(
                    probability=True,
                    random_state=42,
                    class_weight="balanced",
                    cache_size=1000
                ),
                {
                    "kernel": ["rbf", "linear"],
                    "C": [0.1, 1.0, 10.0, 100.0],
                    "gamma": ["scale", "auto", 0.001, 0.01],
                    "degree": [3]  # only for poly kernel, but we'll keep it
                }
            ),
            
            "neural_network": (
                MLPClassifier(
                    random_state=42,
                    max_iter=100,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=10,
                    verbose=False
                ),
                {
                    "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
                    "learning_rate_init": [0.001, 0.01],
                    "alpha": [0.0001, 0.001],
                    "activation": ["relu", "tanh"],
                    "batch_size": [32, 64]
                }
            )
        }
        
        logger.info(f"Defined {len(models)} models with hyperparameter grids")
        return models
    
    def train_single_model(self, name: str, model: Any, 
                          param_grid: Dict) -> Dict[str, Any]:
        """Train a single model with hyperparameter tuning.
        
        Args:
            name: Model name
            model: Model instance
            param_grid: Hyperparameter grid for GridSearchCV
            
        Returns:
            Dict: Training results and metrics
        """
        logger.info(f"Training {name}...")
        
        start_time = time.time()
        
        # Create progress bar for grid search
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=console
        ) as progress:
            
            # Calculate total fits
            n_params = 1
            for param_values in param_grid.values():
                n_params *= len(param_values)
            total_fits = n_params * 5  # 5-fold CV
            
            task = progress.add_task(
                f"[cyan]Grid search {name}...", 
                total=total_fits
            )
            
            # Custom callback to update progress
            class ProgressCallback:
                def __call__(self, *args, **kwargs):
                    progress.update(task, advance=1)
            
            # Perform grid search
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=5,
                scoring='f1',
                n_jobs=-1,
                verbose=0,
                return_train_score=True
            )
            
            # Fit with progress tracking (approximate)
            grid_search.fit(self.X_train, self.y_train)
            
            # Complete progress bar
            progress.update(task, completed=total_fits)
        
        # Calculate training time
        training_time = time.time() - start_time
        self.training_times[name] = training_time
        
        # Get best model
        best_model = grid_search.best_estimator_
        
        # Evaluate on validation set
        y_pred = best_model.predict(self.X_val)
        y_proba = best_model.predict_proba(self.X_val)[:, 1] if hasattr(best_model, "predict_proba") else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(self.y_val, y_pred),
            'precision': precision_score(self.y_val, y_pred, zero_division=0),
            'recall': recall_score(self.y_val, y_pred, zero_division=0),
            'f1': f1_score(self.y_val, y_pred, zero_division=0),
        }
        
        # Add AUC-ROC if probability predictions available
        if y_proba is not None:
            try:
                metrics['auc_roc'] = roc_auc_score(self.y_val, y_proba)
            except:
                metrics['auc_roc'] = 0.0
        else:
            metrics['auc_roc'] = 0.0
        
        # Get confusion matrix
        cm = confusion_matrix(self.y_val, y_pred)
        
        # Compile results
        results = {
            'name': name,
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': {
                'mean_train_score': grid_search.cv_results_['mean_train_score'].tolist(),
                'mean_test_score': grid_search.cv_results_['mean_test_score'].tolist(),
                'std_test_score': grid_search.cv_results_['std_test_score'].tolist()
            },
            'validation_metrics': metrics,
            'confusion_matrix': {
                'tn': int(cm[0, 0]),
                'fp': int(cm[0, 1]),
                'fn': int(cm[1, 0]),
                'tp': int(cm[1, 1])
            },
            'training_time_seconds': training_time,
            'feature_importance': self._get_feature_importance(best_model, name)
        }
        
        # Save model
        model_path = self.models_dir / f"{name}.pkl"
        joblib.dump(best_model, model_path)
        logger.info(f"Saved {name} model to {model_path}")
        
        # Store in results
        self.results[name] = results
        self.best_models[name] = best_model
        
        # Log results
        logger.info(f"{name} - F1: {metrics['f1']:.4f}, "
                   f"Accuracy: {metrics['accuracy']:.4f}, "
                   f"Time: {training_time:.1f}s")
        
        return results
    
    def _get_feature_importance(self, model: Any, model_name: str) -> Optional[List[float]]:
        """Extract feature importance if available.
        
        Args:
            model: Trained model
            model_name: Name of the model
            
        Returns:
            Optional[List[float]]: Feature importance scores or None
        """
        try:
            if hasattr(model, 'feature_importances_'):
                # Tree-based models
                return model.feature_importances_.tolist()
            elif hasattr(model, 'coef_'):
                # Linear models
                if len(model.coef_.shape) == 1:
                    return np.abs(model.coef_).tolist()
                else:
                    return np.abs(model.coef_[0]).tolist()
            else:
                return None
        except:
            return None
    
    def train_all_models(self) -> pd.DataFrame:
        """Train all defined models and collect results.
        
        Returns:
            pd.DataFrame: Results comparison table
        """
        models_dict = self.define_models()
        
        console.print("\n[bold cyan]Starting model training...[/bold cyan]")
        
        # Train each model
        for name, (model, param_grid) in models_dict.items():
            try:
                self.train_single_model(name, model, param_grid)
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                logger.debug(traceback.format_exc())
                
                # Store error result
                self.results[name] = {
                    'name': name,
                    'error': str(e),
                    'validation_metrics': {
                        'accuracy': 0.0,
                        'precision': 0.0,
                        'recall': 0.0,
                        'f1': 0.0,
                        'auc_roc': 0.0
                    }
                }
        
        # Create comparison DataFrame
        df_results = self._create_comparison_df()
        
        # Print comparison table
        self._print_comparison_table(df_results)
        
        # Save results
        self._save_results()
        
        # Identify best model
        best_model = self.identify_best_model()
        
        return df_results
    
    def _create_comparison_df(self) -> pd.DataFrame:
        """Create DataFrame with all model results.
        
        Returns:
            pd.DataFrame: Results comparison
        """
        data = []
        
        for name, results in self.results.items():
            if 'error' in results:
                row = {
                    'Model': name,
                    'Accuracy': 0.0,
                    'Precision': 0.0,
                    'Recall': 0.0,
                    'F1': 0.0,
                    'AUC-ROC': 0.0,
                    'Best Params': 'ERROR',
                    'Training Time (s)': 0.0
                }
            else:
                metrics = results['validation_metrics']
                row = {
                    'Model': name,
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1': metrics['f1'],
                    'AUC-ROC': metrics['auc_roc'],
                    'Best Params': str(results['best_params']),
                    'Training Time (s)': results['training_time_seconds']
                }
            data.append(row)
        
        return pd.DataFrame(data)
    
    def _print_comparison_table(self, df: pd.DataFrame) -> None:
        """Print rich comparison table of all models.
        
        Args:
            df: Results DataFrame
        """
        table = Table(title="Model Performance Comparison")
        
        table.add_column("Model", style="cyan")
        table.add_column("Accuracy", justify="right")
        table.add_column("Precision", justify="right")
        table.add_column("Recall", justify="right")
        table.add_column("F1", justify="right")
        table.add_column("AUC-ROC", justify="right")
        table.add_column("Time (s)", justify="right")
        
        # Sort by F1 score
        df_sorted = df.sort_values('F1', ascending=False)
        
        for _, row in df_sorted.iterrows():
            # Color code based on F1 score
            f1 = row['F1']
            if f1 >= 0.9:
                f1_str = f"[green]{f1:.4f}[/green]"
            elif f1 >= 0.8:
                f1_str = f"[yellow]{f1:.4f}[/yellow]"
            else:
                f1_str = f"[red]{f1:.4f}[/red]"
            
            table.add_row(
                row['Model'],
                f"{row['Accuracy']:.4f}",
                f"{row['Precision']:.4f}",
                f"{row['Recall']:.4f}",
                f1_str,
                f"{row['AUC-ROC']:.4f}",
                f"{row['Training Time (s)']:.1f}"
            )
        
        console.print(table)
    
    def _save_results(self) -> None:
        """Save training results to JSON."""
        results_path = self.models_dir / "training_results.json"
        
        # Prepare serializable results
        serializable_results = {}
        for name, results in self.results.items():
            serializable_results[name] = results
        
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Saved training results to {results_path}")
        
        # Also save as CSV for easy viewing
        df = self._create_comparison_df()
        csv_path = self.models_dir / "training_results.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved training results CSV to {csv_path}")
    
    def identify_best_model(self) -> str:
        """Identify the best model based on validation F1 score.
        
        Returns:
            str: Name of best model
        """
        best_model = None
        best_f1 = -1
        
        for name, results in self.results.items():
            if 'error' in results:
                continue
            
            f1 = results['validation_metrics']['f1']
            if f1 > best_f1:
                best_f1 = f1
                best_model = name
        
        if best_model:
            logger.info(f"Best model: {best_model} with F1={best_f1:.4f}")
            
            # Save best model name to metadata
            metadata = {
                'best_model_name': best_model,
                'best_model_f1': best_f1,
                'training_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'feature_names': self.feature_names,
                'results_summary': {
                    name: {
                        'f1': results['validation_metrics']['f1'],
                        'accuracy': results['validation_metrics']['accuracy']
                    }
                    for name, results in self.results.items() if 'error' not in results
                }
            }
            
            metadata_path = self.models_dir / "model_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Saved model metadata to {metadata_path}")
        
        return best_model if best_model else "No valid model"
    
    def plot_learning_curves(self, model_name: str) -> None:
        """Plot learning curves for a specific model.
        
        Args:
            model_name: Name of model to plot
        """
        if model_name not in self.results or 'error' in self.results[model_name]:
            logger.warning(f"Cannot plot learning curves for {model_name}")
            return
        
        import matplotlib.pyplot as plt
        
        results = self.results[model_name]
        cv_results = results.get('cv_results', {})
        
        if not cv_results:
            return
        
        # Extract train and test scores
        train_scores = cv_results.get('mean_train_score', [])
        test_scores = cv_results.get('mean_test_score', [])
        
        if not train_scores:
            return
        
        # Create plot
        plt.figure(figsize=(10, 6))
        plt.plot(train_scores, label='Train', marker='o')
        plt.plot(test_scores, label='Validation', marker='s')
        plt.xlabel('Parameter Combination Index')
        plt.ylabel('F1 Score')
        plt.title(f'Learning Curves - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Save plot
        plot_path = self.models_dir / f"{model_name}_learning_curves.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved learning curves to {plot_path}")


def prepare_data_splits() -> bool:
    """Check if data splits exist, create them if needed.
    
    Returns:
        bool: True if data splits are ready
    """
    required_files = [
        PROCESSED_DIR / "X_train.csv",
        PROCESSED_DIR / "y_train.csv",
        PROCESSED_DIR / "X_val.csv",
        PROCESSED_DIR / "y_val.csv"
    ]
    
    for file_path in required_files:
        if not file_path.exists():
            logger.error(f"Required data file not found: {file_path}")
            logger.error("Run preprocessing script first")
            return False
    
    return True


def main() -> int:
    """Main entry point."""
    console.print("[bold cyan]MemPersist Model Training Pipeline[/bold cyan]")
    console.print("=" * 60)
    
    try:
        # Check if data splits exist
        if not prepare_data_splits():
            return 1
        
        # Initialize trainer
        console.print("\n[bold]Initializing model trainer...[/bold]")
        trainer = ModelTrainer()
        
        # Train all models
        console.print("\n[bold]Training all models...[/bold]")
        results_df = trainer.train_all_models()
        
        # Plot learning curves for best models
        console.print("\n[bold]Generating learning curves...[/bold]")
        for model_name in trainer.results.keys():
            if 'error' not in trainer.results[model_name]:
                trainer.plot_learning_curves(model_name)
        
        # Identify best model
        best_model = trainer.identify_best_model()
        
        # Print final summary
        console.print("\n[bold green]Training Complete![/bold green]")
        console.print(f"Best Model: [cyan]{best_model}[/cyan]")
        
        # Show training times
        console.print("\n[bold]Training Times:[/bold]")
        for name, time_taken in trainer.training_times.items():
            console.print(f"  {name:20}: {time_taken:.1f} seconds")
        
        total_time = sum(trainer.training_times.values())
        console.print(f"  {'TOTAL':20}: {total_time:.1f} seconds")
        
        console.print(f"\nModels saved to: {MODELS_DIR}")
        
        return 0
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user[/yellow]")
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