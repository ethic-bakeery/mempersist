#!/usr/bin/env python3
"""Feature selection module for MemPersist project.

This module performs comprehensive feature selection on raw features,
removing constant, highly correlated, and low-information features
to produce a final feature set for model training.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.logging import RichHandler

# Configure logging with Rich
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)]
)
logger = logging.getLogger("mempersist.feature_selection")

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import FEATURES_DIR, MODELS_DIR

# Initialize Rich console
console = Console()

# Feature categories for coloring
FEATURE_CATEGORIES = {
    'process': ['total_process_count', 'root_process_count', 'user_process_count',
                'orphaned_process_count', 'processes_from_tmp', 'processes_from_home',
                'systemd_child_count', 'cron_child_count', 'bash_child_count',
                'max_process_tree_depth', 'processes_with_suspicious_names',
                'processes_with_network', 'short_lived_process_count',
                'long_running_process_count', 'process_cmdline_length_avg',
                'process_cmdline_length_max', 'hidden_process_count',
                'process_name_entropy_avg'],
    'network': ['listening_port_count', 'established_connection_count',
                'external_connection_count', 'listening_ports_high',
                'suspicious_ports_count', 'connection_per_process_ratio',
                'processes_listening_count', 'ssh_connection_count',
                'local_connection_count', 'unusual_protocol_count',
                'network_ip_entropy', 'processes_with_network_ratio'],
    'module': ['loaded_module_count', 'module_from_tmp', 'module_from_home',
               'module_from_root_home', 'unsigned_module_count',
               'recently_loaded_module_count', 'module_name_entropy_avg',
               'hidden_module_count'],
    'filesystem': ['tmp_file_count', 'dev_shm_file_count', 'systemd_unit_file_count',
                   'cron_file_count', 'bashrc_modification_indicator',
                   'profile_modification_indicator', 'ssh_key_file_count',
                   'ld_preload_file_exists', 'hidden_file_count',
                   'recent_file_creation_count'],
    'behavioral': ['bash_history_length', 'bash_history_suspicious_commands',
                   'ld_preload_env_detected', 'ld_library_path_modified',
                   'suid_binary_count', 'scheduled_task_exists',
                   'systemd_user_service_count', 'systemd_service_recent_start',
                   'ssh_agent_forwarding_detected', 'environment_variable_count_avg',
                   'unusual_environment_variable_count', 'shell_history_gaps',
                   'recently_modified_binary_count', 'rootkit_signature_count',
                   'boot_time_anomaly']
}

# Category colors for plotting
CATEGORY_COLORS = {
    'process': '#1f77b4',  # blue
    'network': '#ff7f0e',  # orange
    'module': '#2ca02c',   # green
    'filesystem': '#d62728',  # red
    'behavioral': '#9467bd'  # purple
}


class FeatureSelector:
    """Performs multi-stage feature selection for ML model training."""
    
    def __init__(self, variance_threshold: float = 0.01, 
                 correlation_threshold: float = 0.95,
                 random_state: int = 42):
        """Initialize the feature selector.
        
        Args:
            variance_threshold: Threshold for removing low-variance features
            correlation_threshold: Threshold for removing highly correlated features
            random_state: Random seed for reproducibility
        """
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.random_state = random_state
        
        self.selector = VarianceThreshold(threshold=variance_threshold)
        self.scaler = StandardScaler()
        
        # Tracking selected features at each stage
        self.feature_counts = {}
        self.removed_features = []
        self.mutual_info_scores = {}
        self.rf_importance_scores = {}
        
        logger.info(f"FeatureSelector initialized with var_thresh={variance_threshold}, "
                   f"corr_thresh={correlation_threshold}")
    
    def load_data(self, file_path: Path) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Load raw features and separate X, y, and sample_id.
        
        Args:
            file_path: Path to raw_features.csv
            
        Returns:
            Tuple[pd.DataFrame, pd.Series, pd.Series]: (X, y, sample_id)
        """
        logger.info(f"Loading data from {file_path}")
        
        df = pd.read_csv(file_path)
        logger.info(f"Loaded DataFrame with shape {df.shape}")
        
        # Separate sample_id, label, and features
        sample_id = df['sample_id'] if 'sample_id' in df.columns else None
        y = df['label'] if 'label' in df.columns else None
        
        # Feature columns (everything except sample_id and label)
        feature_cols = [col for col in df.columns if col not in ['sample_id', 'label']]
        X = df[feature_cols]
        
        logger.info(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
        
        return X, y, sample_id
    
    def remove_constant_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Remove features with variance below threshold.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            pd.DataFrame: Features after removing constants
        """
        logger.info("Step 1: Removing constant/low-variance features")
        
        original_cols = X.columns.tolist()
        
        # Fit variance threshold
        self.selector.fit(X)
        
        # Get mask of features to keep
        keep_mask = self.selector.get_support()
        X_reduced = X.loc[:, keep_mask]
        
        # Log removed features
        removed = [col for col, keep in zip(original_cols, keep_mask) if not keep]
        for feature in removed:
            variance = X[feature].var()
            self.removed_features.append({
                'feature': feature,
                'stage': 'variance_threshold',
                'reason': f'Low variance: {variance:.6f} < {self.variance_threshold}'
            })
        
        logger.info(f"  Removed {len(removed)} constant/low-variance features")
        logger.info(f"  Remaining features: {X_reduced.shape[1]}")
        
        self.feature_counts['after_variance'] = X_reduced.shape[1]
        return X_reduced
    
    def remove_correlated_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Remove highly correlated features, keeping the one with higher variance.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            pd.DataFrame: Features after removing correlations
        """
        logger.info(f"Step 2: Removing highly correlated features (|r| > {self.correlation_threshold})")
        
        # Compute correlation matrix
        corr_matrix = X.corr().abs()
        
        # Get upper triangle of correlation matrix
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # Find features to drop
        to_drop = set()
        feature_variances = X.var()
        
        for column in upper.columns:
            # Find highly correlated pairs for this column
            correlated = upper[column][upper[column] > self.correlation_threshold].index.tolist()
            
            for corr_feat in correlated:
                if column not in to_drop and corr_feat not in to_drop:
                    # Drop the feature with lower variance
                    if feature_variances[column] < feature_variances[corr_feat]:
                        to_drop.add(column)
                        self.removed_features.append({
                            'feature': column,
                            'stage': 'correlation',
                            'reason': f'High correlation with {corr_feat} (r={upper[column][corr_feat]:.3f}), '
                                     f'lower variance ({feature_variances[column]:.6f})'
                        })
                    else:
                        to_drop.add(corr_feat)
                        self.removed_features.append({
                            'feature': corr_feat,
                            'stage': 'correlation',
                            'reason': f'High correlation with {column} (r={upper[column][corr_feat]:.3f}), '
                                     f'lower variance ({feature_variances[corr_feat]:.6f})'
                        })
        
        X_reduced = X.drop(columns=to_drop)
        
        logger.info(f"  Removed {len(to_drop)} highly correlated features")
        logger.info(f"  Remaining features: {X_reduced.shape[1]}")
        
        self.feature_counts['after_correlation'] = X_reduced.shape[1]
        return X_reduced
    
    def mutual_information_selection(self, X: pd.DataFrame, y: pd.Series, 
                                    top_k: int = 50) -> pd.DataFrame:
        """Select top K features by mutual information score.
        
        Args:
            X: Feature DataFrame
            y: Target labels
            top_k: Number of top features to keep
            
        Returns:
            pd.DataFrame: Features after MI selection
        """
        logger.info(f"Step 3: Mutual Information selection (top {top_k})")
        
        # Compute mutual information scores
        mi_scores = mutual_info_classif(X, y, random_state=self.random_state)
        
        # Store scores for report
        for feature, score in zip(X.columns, mi_scores):
            self.mutual_info_scores[feature] = float(score)
        
        # Create series for ranking
        mi_series = pd.Series(mi_scores, index=X.columns)
        mi_series = mi_series.sort_values(ascending=False)
        
        # Select top K
        top_features = mi_series.head(top_k).index.tolist()
        X_reduced = X[top_features]
        
        # Log removed features
        removed = [f for f in X.columns if f not in top_features]
        for feature in removed[:10]:  # Log first 10 for brevity
            self.removed_features.append({
                'feature': feature,
                'stage': 'mutual_info',
                'reason': f'Low MI score: {mi_series[feature]:.4f}'
            })
        if len(removed) > 10:
            self.removed_features.append({
                'feature': f'... and {len(removed) - 10} more',
                'stage': 'mutual_info',
                'reason': 'Low MI scores'
            })
        
        logger.info(f"  Top MI score: {mi_series.iloc[0]:.4f}")
        logger.info(f"  Bottom kept MI score: {mi_series.iloc[top_k-1]:.4f}")
        logger.info(f"  Remaining features: {X_reduced.shape[1]}")
        
        self.feature_counts['after_mutual_info'] = X_reduced.shape[1]
        return X_reduced
    
    def random_forest_selection(self, X: pd.DataFrame, y: pd.Series, 
                               top_k: int = 45) -> Tuple[pd.DataFrame, RandomForestClassifier]:
        """Select top K features by Random Forest importance.
        
        Args:
            X: Feature DataFrame
            y: Target labels
            top_k: Number of top features to keep
            
        Returns:
            Tuple[pd.DataFrame, RandomForestClassifier]: (Features after RF selection, trained model)
        """
        logger.info(f"Step 4: Random Forest importance selection (top {top_k})")
        
        # Train Random Forest
        rf = RandomForestClassifier(
            n_estimators=50,
            random_state=self.random_state,
            n_jobs=-1
        )
        rf.fit(X, y)
        
        # Get feature importances
        importances = rf.feature_importances_
        
        # Store scores for report
        for feature, importance in zip(X.columns, importances):
            self.rf_importance_scores[feature] = float(importance)
        
        # Create series for ranking
        imp_series = pd.Series(importances, index=X.columns)
        imp_series = imp_series.sort_values(ascending=False)
        
        # Select top K
        top_features = imp_series.head(top_k).index.tolist()
        X_reduced = X[top_features]
        
        # Log removed features
        removed = [f for f in X.columns if f not in top_features]
        for feature in removed[:10]:  # Log first 10 for brevity
            self.removed_features.append({
                'feature': feature,
                'stage': 'random_forest',
                'reason': f'Low RF importance: {imp_series[feature]:.4f}'
            })
        if len(removed) > 10:
            self.removed_features.append({
                'feature': f'... and {len(removed) - 10} more',
                'stage': 'random_forest',
                'reason': 'Low RF importance'
            })
        
        logger.info(f"  Top RF importance: {imp_series.iloc[0]:.4f}")
        logger.info(f"  Bottom kept RF importance: {imp_series.iloc[top_k-1]:.4f}")
        logger.info(f"  Remaining features: {X_reduced.shape[1]}")
        
        self.feature_counts['after_random_forest'] = X_reduced.shape[1]
        return X_reduced, rf
    
    def intersection_selection(self, X_mi: pd.DataFrame, X_rf: pd.DataFrame) -> pd.DataFrame:
        """Take intersection of features selected by MI and RF.
        
        Args:
            X_mi: Features after MI selection
            X_rf: Features after RF selection
            
        Returns:
            pd.DataFrame: Final feature set (intersection)
        """
        logger.info("Step 5: Taking intersection of MI and RF selected features")
        
        mi_features = set(X_mi.columns)
        rf_features = set(X_rf.columns)
        
        final_features = mi_features.intersection(rf_features)
        
        # Convert to list and sort by combined score
        feature_scores = {}
        for feature in final_features:
            mi_score = self.mutual_info_scores.get(feature, 0)
            rf_score = self.rf_importance_scores.get(feature, 0)
            # Combined score (normalized)
            feature_scores[feature] = (mi_score + rf_score) / 2
        
        # Sort by combined score
        final_features = sorted(feature_scores.keys(), 
                               key=lambda x: feature_scores[x], 
                               reverse=True)
        
        X_final = X_mi[final_features]  # Use X_mi as reference
        
        logger.info(f"  MI features: {len(mi_features)}")
        logger.info(f"  RF features: {len(rf_features)}")
        logger.info(f"  Intersection: {len(final_features)} features")
        
        self.feature_counts['final'] = len(final_features)
        return X_final
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Run complete feature selection pipeline.
        
        Args:
            X: Feature DataFrame
            y: Target labels
            
        Returns:
            pd.DataFrame: Final selected features
        """
        self.feature_counts['original'] = X.shape[1]
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console
        ) as progress:
            # Step 1: Remove constants
            task = progress.add_task("[cyan]Removing constant features...", total=5)
            X1 = self.remove_constant_features(X)
            progress.update(task, advance=1)
            
            # Step 2: Remove correlated
            progress.update(task, description="[cyan]Removing correlated features...")
            X2 = self.remove_correlated_features(X1)
            progress.update(task, advance=1)
            
            # Step 3: Mutual Information
            progress.update(task, description="[cyan]Computing mutual information...")
            X3 = self.mutual_information_selection(X2, y)
            progress.update(task, advance=1)
            
            # Step 4: Random Forest
            progress.update(task, description="[cyan]Training Random Forest...")
            X4, rf_model = self.random_forest_selection(X2, y)  # Use X2 (pre-MI) for RF
            progress.update(task, advance=1)
            
            # Step 5: Intersection
            progress.update(task, description="[cyan]Computing intersection...")
            X_final = self.intersection_selection(X3, X4)
            progress.update(task, advance=1)
        
        # Fit scaler on final features
        self.scaler.fit(X_final)
        
        # Save models
        self.save_models(rf_model)
        
        return X_final
    
    def save_models(self, rf_model: RandomForestClassifier) -> None:
        """Save scaler and feature selector models.
        
        Args:
            rf_model: Trained Random Forest model
        """
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        
        # Save scaler
        scaler_path = MODELS_DIR / "scaler.pkl"
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"Saved scaler to {scaler_path}")
        
        # Save feature selector (the variance threshold selector)
        selector_path = MODELS_DIR / "feature_selector.pkl"
        joblib.dump(self.selector, selector_path)
        logger.info(f"Saved feature selector to {selector_path}")
        
        # Also save the list of selected features
        selected_features_path = MODELS_DIR / "selected_features.json"
        selected_features = self.scaler.feature_names_in_.tolist() if hasattr(self.scaler, 'feature_names_in_') else []
        with open(selected_features_path, 'w') as f:
            json.dump(selected_features, f, indent=2)
        logger.info(f"Saved selected features list to {selected_features_path}")
    
    def generate_report(self, X_final: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive feature selection report.
        
        Args:
            X_final: Final selected features DataFrame
            
        Returns:
            Dict: Complete report
        """
        report = {
            'feature_counts': self.feature_counts,
            'final_features': X_final.columns.tolist(),
            'removed_features': self.removed_features,
            'mutual_info_scores': dict(sorted(
                self.mutual_info_scores.items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:50]),  # Top 50 MI scores
            'rf_importance_scores': dict(sorted(
                self.rf_importance_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )[:50]),  # Top 50 RF scores
            'final_feature_categories': self.categorize_features(X_final.columns.tolist()),
            'parameters': {
                'variance_threshold': self.variance_threshold,
                'correlation_threshold': self.correlation_threshold,
                'random_state': self.random_state,
                'mi_top_k': 50,
                'rf_top_k': 45
            }
        }
        
        return report
    
    def categorize_features(self, features: List[str]) -> Dict[str, List[str]]:
        """Categorize features by their source extractor.
        
        Args:
            features: List of feature names
            
        Returns:
            Dict: Features grouped by category
        """
        categorized = defaultdict(list)
        
        for feature in features:
            found = False
            for category, category_features in FEATURE_CATEGORIES.items():
                if feature in category_features:
                    categorized[category].append(feature)
                    found = True
                    break
            if not found:
                categorized['unknown'].append(feature)
        
        return dict(categorized)
    
    def save_report(self, report: Dict[str, Any]) -> None:
        """Save selection report to JSON.
        
        Args:
            report: Report dictionary
        """
        report_path = FEATURES_DIR / "feature_selection_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        logger.info(f"Saved selection report to {report_path}")
    
    def save_final_features(self, X_final: pd.DataFrame, y: pd.Series, 
                           sample_id: Optional[pd.Series] = None) -> None:
        """Save final selected features with labels.
        
        Args:
            X_final: Final selected features
            y: Target labels
            sample_id: Sample identifiers (optional)
        """
        # Combine features with label and sample_id
        df_final = X_final.copy()
        df_final['label'] = y.values
        
        if sample_id is not None:
            df_final['sample_id'] = sample_id.values
        
        # Save to CSV
        output_path = FEATURES_DIR / "final_features.csv"
        df_final.to_csv(output_path, index=False)
        logger.info(f"Saved final features to {output_path}")
        logger.info(f"Final feature set shape: {df_final.shape}")
    
    def plot_feature_importance(self, features: List[str]) -> None:
        """Create horizontal bar chart of feature importance.
        
        Args:
            features: List of final feature names
        """
        # Get importance scores
        importance_data = []
        for feature in features:
            mi_score = self.mutual_info_scores.get(feature, 0)
            rf_score = self.rf_importance_scores.get(feature, 0)
            combined = (mi_score + rf_score) / 2
            
            # Determine category
            category = 'unknown'
            for cat, cat_features in FEATURE_CATEGORIES.items():
                if feature in cat_features:
                    category = cat
                    break
            
            importance_data.append({
                'feature': feature,
                'combined_score': combined,
                'category': category,
                'color': CATEGORY_COLORS.get(category, '#808080')
            })
        
        # Sort by combined score
        importance_data.sort(key=lambda x: x['combined_score'], reverse=True)
        
        # Take top 20
        top_20 = importance_data[:20]
        
        # Create plot
        plt.figure(figsize=(12, 8))
        
        # Create horizontal bars
        y_pos = np.arange(len(top_20))
        colors = [item['color'] for item in top_20]
        
        bars = plt.barh(y_pos, [item['combined_score'] for item in top_20], 
                       color=colors, alpha=0.8)
        
        # Customize plot
        plt.yticks(y_pos, [item['feature'][:30] + ('...' if len(item['feature']) > 30 else '') 
                          for item in top_20])
        plt.xlabel('Combined Importance Score (MI + RF)')
        plt.title('Top 20 Most Important Features by Category')
        
        # Add value labels
        for i, (bar, item) in enumerate(zip(bars, top_20)):
            plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                    f'{item["combined_score"]:.3f}', 
                    va='center', fontsize=8)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=CATEGORY_COLORS['process'], label='Process'),
            Patch(facecolor=CATEGORY_COLORS['network'], label='Network'),
            Patch(facecolor=CATEGORY_COLORS['module'], label='Module'),
            Patch(facecolor=CATEGORY_COLORS['filesystem'], label='Filesystem'),
            Patch(facecolor=CATEGORY_COLORS['behavioral'], label='Behavioral')
        ]
        plt.legend(handles=legend_elements, loc='lower right')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = FEATURES_DIR / "feature_importance.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved feature importance plot to {plot_path}")
    
    def print_summary_table(self, features: List[str]) -> None:
        """Print rich table of final features with scores and ranks.
        
        Args:
            features: List of final feature names
        """
        table = Table(title="Final Feature Selection Results")
        
        table.add_column("Rank", style="cyan", justify="right")
        table.add_column("Feature", style="white")
        table.add_column("Category", style="magenta")
        table.add_column("MI Score", justify="right", style="green")
        table.add_column("RF Score", justify="right", style="blue")
        table.add_column("Combined", justify="right", style="yellow")
        
        # Prepare data
        feature_data = []
        for feature in features:
            mi_score = self.mutual_info_scores.get(feature, 0)
            rf_score = self.rf_importance_scores.get(feature, 0)
            combined = (mi_score + rf_score) / 2
            
            # Determine category
            category = 'unknown'
            for cat, cat_features in FEATURE_CATEGORIES.items():
                if feature in cat_features:
                    category = cat
                    break
            
            feature_data.append({
                'feature': feature,
                'category': category,
                'mi_score': mi_score,
                'rf_score': rf_score,
                'combined': combined
            })
        
        # Sort by combined score
        feature_data.sort(key=lambda x: x['combined'], reverse=True)
        
        # Add rows
        for i, data in enumerate(feature_data[:25], 1):  # Show top 25
            table.add_row(
                str(i),
                data['feature'][:35] + ('...' if len(data['feature']) > 35 else ''),
                data['category'],
                f"{data['mi_score']:.4f}",
                f"{data['rf_score']:.4f}",
                f"{data['combined']:.4f}"
            )
        
        if len(feature_data) > 25:
            table.add_row(
                "...",
                f"[dim]{len(feature_data) - 25} more features[/dim]",
                "",
                "",
                "",
                ""
            )
        
        console.print(table)


def main() -> int:
    """Main entry point."""
    console.print("[bold cyan]MemPersist Feature Selection Pipeline[/bold cyan]")
    console.print("=" * 60)
    
    try:
        # Load raw features
        raw_features_path = FEATURES_DIR / "raw_features.csv"
        if not raw_features_path.exists():
            logger.error(f"Raw features not found at {raw_features_path}")
            logger.error("Run feature_engineering/combine_features.py first")
            return 1
        
        # Initialize selector
        selector = FeatureSelector(
            variance_threshold=0.01,
            correlation_threshold=0.95,
            random_state=42
        )
        
        # Load data
        console.print("\n[bold]Loading data...[/bold]")
        X, y, sample_id = selector.load_data(raw_features_path)
        
        if y is None:
            logger.error("No label column found in data")
            return 1
        
        # Run feature selection
        console.print("\n[bold]Running feature selection pipeline...[/bold]")
        X_final = selector.fit_transform(X, y)
        
        # Generate report
        report = selector.generate_report(X_final)
        selector.save_report(report)
        
        # Save final features
        selector.save_final_features(X_final, y, sample_id)
        
        # Plot importance
        selector.plot_feature_importance(X_final.columns.tolist())
        
        # Print summary
        console.print("\n[bold]Feature Selection Summary:[/bold]")
        console.print(f"  Original features: {report['feature_counts']['original']}")
        console.print(f"  After variance: {report['feature_counts']['after_variance']}")
        console.print(f"  After correlation: {report['feature_counts']['after_correlation']}")
        console.print(f"  After mutual info: {report['feature_counts']['after_mutual_info']}")
        console.print(f"  After random forest: {report['feature_counts']['after_random_forest']}")
        console.print(f"  [bold green]Final features: {report['feature_counts']['final']}[/bold green]")
        
        # Print feature categories
        console.print("\n[bold]Final Features by Category:[/bold]")
        for category, features in report['final_feature_categories'].items():
            console.print(f"  {category}: {len(features)} features")
        
        # Print detailed table
        console.print("\n")
        selector.print_summary_table(X_final.columns.tolist())
        
        console.print("\n[bold green]Feature selection complete![/bold green]")
        console.print(f"Results saved to {FEATURES_DIR}")
        console.print(f"Models saved to {MODELS_DIR}")
        
        return 0
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
        return 130
    except Exception as e:
        logger.exception("Unexpected error")
        console.print(f"[red]Error: {e}[/red]")
        return 2


if __name__ == "__main__":
    sys.exit(main())