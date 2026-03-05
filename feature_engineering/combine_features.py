#!/usr/bin/env python3
"""Feature combination pipeline for MemPersist project.

This module combines all feature extractors into a unified pipeline,
processes all samples, and creates a consolidated feature DataFrame.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import traceback

import pandas as pd
import numpy as np
from tqdm import tqdm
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
logger = logging.getLogger("mempersist.combine_features")

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DATA_DIR, FEATURES_DIR, METADATA_DIR,
    CLEAN_BASELINE_DIR, CONTROLLED_INFECTED_DIR, PROGRESSIVE_INFECTED_DIR
)

# Import feature extractors
try:
    from feature_engineering.process_features import ProcessFeatureExtractor
    from feature_engineering.network_features import NetworkFeatureExtractor
    from feature_engineering.module_features import ModuleFeatureExtractor
    from feature_engineering.filesystem_features import FilesystemFeatureExtractor
    from feature_engineering.behavioral_features import BehavioralFeatureExtractor
except ImportError as e:
    logger.error(f"Failed to import feature extractors: {e}")
    logger.error("Make sure all feature extraction modules exist")
    sys.exit(1)

# Initialize Rich console
console = Console()


class FeaturePipeline:
    """Pipeline for extracting and combining all features."""
    
    # Expected feature counts from each extractor
    EXPECTED_FEATURE_COUNTS = {
        'process': 18,
        'network': 12,
        'module': 8,
        'filesystem': 10,
        'behavioral': 15
    }
    
    def __init__(self):
        """Initialize the feature pipeline with all extractors."""
        self.process_extractor = ProcessFeatureExtractor()
        self.network_extractor = NetworkFeatureExtractor()
        self.module_extractor = ModuleFeatureExtractor()
        self.filesystem_extractor = FilesystemFeatureExtractor()
        self.behavioral_extractor = BehavioralFeatureExtractor()
        
        self.feature_names: List[str] = []
        self.extractor_errors: Dict[str, int] = {
            'process': 0,
            'network': 0,
            'module': 0,
            'filesystem': 0,
            'behavioral': 0
        }
        
        logger.info("Feature pipeline initialized with 5 extractors")
    
    def extract_all(self, parsed_data: Dict[str, Any], 
                   sample_id: str, label: int) -> Dict[str, Any]:
        """Run all feature extractors on a single sample.
        
        Args:
            parsed_data: Parsed volatility data for the sample
            sample_id: Sample identifier
            label: Ground truth label (0=clean, 1=infected)
            
        Returns:
            Dict[str, Any]: Combined feature dictionary with sample_id and label
        """
        combined_features = {
            'sample_id': sample_id,
            'label': label
        }
        
        # Extract features from each extractor with error handling
        extractors = [
            ('process', self.process_extractor, self.EXPECTED_FEATURE_COUNTS['process']),
            ('network', self.network_extractor, self.EXPECTED_FEATURE_COUNTS['network']),
            ('module', self.module_extractor, self.EXPECTED_FEATURE_COUNTS['module']),
            ('filesystem', self.filesystem_extractor, self.EXPECTED_FEATURE_COUNTS['filesystem']),
            ('behavioral', self.behavioral_extractor, self.EXPECTED_FEATURE_COUNTS['behavioral'])
        ]
        
        for extractor_name, extractor, expected_count in extractors:
            try:
                features = extractor.extract(parsed_data)
                
                # Verify we got the expected number of features
                if len(features) != expected_count:
                    logger.warning(
                        f"{extractor_name} extractor returned {len(features)} features, "
                        f"expected {expected_count}"
                    )
                
                # Add features to combined dict
                for feature_name, value in features.items():
                    combined_features[feature_name] = value
                    
            except Exception as e:
                logger.error(f"Error in {extractor_name} extractor for sample {sample_id}: {e}")
                logger.debug(traceback.format_exc())
                
                # Track error count
                self.extractor_errors[extractor_name] += 1
                
                # Fill with zeros for this extractor's features
                # We need the feature names from a successful run or a template
                if not self.feature_names:
                    # Can't fill zeros without feature names
                    logger.warning(f"Cannot fill zeros for {extractor_name} - feature names unknown")
                else:
                    # Get features that belong to this extractor (by prefix/convention)
                    prefix = extractor_name
                    for feature_name in self.feature_names:
                        if feature_name.startswith(prefix) or feature_name in self._get_extractor_features(extractor_name):
                            combined_features[feature_name] = 0.0
        
        # Initialize feature names on first successful extraction
        if not self.feature_names and len(combined_features) > 2:  # More than sample_id and label
            # Extract feature names (exclude sample_id and label)
            self.feature_names = [
                k for k in combined_features.keys() 
                if k not in ['sample_id', 'label']
            ]
            logger.info(f"Initialized {len(self.feature_names)} feature names")
        
        return combined_features
    
    def _get_extractor_features(self, extractor_name: str) -> List[str]:
        """Get list of feature names for a specific extractor.
        
        Args:
            extractor_name: Name of extractor ('process', 'network', etc.)
            
        Returns:
            List[str]: List of feature names for that extractor
        """
        # This is a mapping of expected feature names by extractor
        # In practice, we'd get these from the extractor classes themselves
        feature_maps = {
            'process': [
                'total_process_count', 'root_process_count', 'user_process_count',
                'orphaned_process_count', 'processes_from_tmp', 'processes_from_home',
                'systemd_child_count', 'cron_child_count', 'bash_child_count',
                'max_process_tree_depth', 'processes_with_suspicious_names',
                'processes_with_network', 'short_lived_process_count',
                'long_running_process_count', 'process_cmdline_length_avg',
                'process_cmdline_length_max', 'hidden_process_count',
                'process_name_entropy_avg'
            ],
            'network': [
                'listening_port_count', 'established_connection_count',
                'external_connection_count', 'listening_ports_high',
                'suspicious_ports_count', 'connection_per_process_ratio',
                'processes_listening_count', 'ssh_connection_count',
                'local_connection_count', 'unusual_protocol_count',
                'network_ip_entropy', 'processes_with_network_ratio'
            ],
            'module': [
                'loaded_module_count', 'module_from_tmp', 'module_from_home',
                'module_from_root_home', 'unsigned_module_count',
                'recently_loaded_module_count', 'module_name_entropy_avg',
                'hidden_module_count'
            ],
            'filesystem': [
                'tmp_file_count', 'dev_shm_file_count', 'systemd_unit_file_count',
                'cron_file_count', 'bashrc_modification_indicator',
                'profile_modification_indicator', 'ssh_key_file_count',
                'ld_preload_file_exists', 'hidden_file_count',
                'recent_file_creation_count'
            ],
            'behavioral': [
                'bash_history_length', 'bash_history_suspicious_commands',
                'ld_preload_env_detected', 'ld_library_path_modified',
                'suid_binary_count', 'scheduled_task_exists',
                'systemd_user_service_count', 'systemd_service_recent_start',
                'ssh_agent_forwarding_detected', 'environment_variable_count_avg',
                'unusual_environment_variable_count', 'shell_history_gaps',
                'recently_modified_binary_count', 'rootkit_signature_count',
                'boot_time_anomaly'
            ]
        }
        
        return feature_maps.get(extractor_name, [])
    
    def process_all_samples(self, 
                           parsed_volatility_path: Path,
                           metadata_path: Path) -> pd.DataFrame:
        """Process all samples and create feature DataFrame.
        
        Args:
            parsed_volatility_path: Path to parsed_volatility.json
            metadata_path: Path to metadata directory with label files
            
        Returns:
            pd.DataFrame: Complete feature DataFrame
        """
        logger.info(f"Loading parsed volatility data from {parsed_volatility_path}")
        
        # Load parsed volatility data
        try:
            with open(parsed_volatility_path, 'r') as f:
                parsed_data = json.load(f)
        except FileNotFoundError:
            logger.error(f"Parsed volatility file not found: {parsed_volatility_path}")
            return pd.DataFrame()
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing JSON: {e}")
            return pd.DataFrame()
        
        # Load labels
        labels = load_labels(metadata_path)
        logger.info(f"Loaded labels for {len(labels)} samples")
        
        # Prepare list of samples to process
        samples_to_process = []
        for sample_id, data in parsed_data.items():
            if sample_id in labels:
                samples_to_process.append((sample_id, data, labels[sample_id]))
            else:
                logger.warning(f"No label found for sample {sample_id}, skipping")
        
        logger.info(f"Processing {len(samples_to_process)} samples with labels")
        
        if not samples_to_process:
            logger.warning("No samples to process")
            return pd.DataFrame()
        
        # Process all samples with progress bar
        all_features = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console
        ) as progress:
            task = progress.add_task(
                "[cyan]Extracting features...", 
                total=len(samples_to_process)
            )
            
            for sample_id, data, label in samples_to_process:
                try:
                    features = self.extract_all(data, sample_id, label)
                    all_features.append(features)
                    
                    # Update progress description
                    progress.update(
                        task, 
                        advance=1,
                        description=f"[cyan]Extracting features... [{sample_id[:20]}]"
                    )
                    
                except Exception as e:
                    logger.error(f"Error processing sample {sample_id}: {e}")
                    logger.debug(traceback.format_exc())
                    progress.update(task, advance=1)
        
        if not all_features:
            logger.error("No features extracted successfully")
            return pd.DataFrame()
        
        # Create DataFrame
        df = pd.DataFrame(all_features)
        
        # Ensure all expected feature columns exist
        if self.feature_names:
            for feature in self.feature_names:
                if feature not in df.columns:
                    df[feature] = 0.0
                    logger.debug(f"Added missing feature column: {feature}")
        
        # Reorder columns: sample_id, label, then all features
        feature_cols = [col for col in df.columns if col not in ['sample_id', 'label']]
        df = df[['sample_id', 'label'] + feature_cols]
        
        logger.info(f"Created DataFrame with shape {df.shape}")
        
        # Save raw features
        self.save_features(df)
        
        # Print feature statistics
        self.print_feature_statistics(df)
        
        # Print error summary
        self.print_error_summary()
        
        return df
    
    def save_features(self, df: pd.DataFrame) -> None:
        """Save features to CSV files.
        
        Args:
            df: Feature DataFrame
        """
        # Ensure features directory exists
        FEATURES_DIR.mkdir(parents=True, exist_ok=True)
        
        # Save raw features
        raw_features_path = FEATURES_DIR / "raw_features.csv"
        df.to_csv(raw_features_path, index=False)
        logger.info(f"Saved raw features to {raw_features_path}")
        
        # Also save a version with metadata
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'num_samples': len(df),
            'num_features': len(df.columns) - 2,  # Exclude sample_id and label
            'feature_names': list(df.columns[2:]),
            'class_distribution': df['label'].value_counts().to_dict(),
            'extractor_errors': self.extractor_errors
        }
        
        metadata_path = FEATURES_DIR / "feature_extraction_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Saved feature metadata to {metadata_path}")
    
    def print_feature_statistics(self, df: pd.DataFrame) -> None:
        """Print feature statistics comparing clean vs infected samples.
        
        Args:
            df: Feature DataFrame
        """
        if df.empty:
            console.print("[yellow]No data to display statistics[/yellow]")
            return
        
        # Split by label
        clean_samples = df[df['label'] == 0]
        infected_samples = df[df['label'] == 1]
        
        if len(clean_samples) == 0 or len(infected_samples) == 0:
            console.print("[yellow]Cannot compute statistics - missing one class[/yellow]")
            return
        
        # Create table
        table = Table(title="Feature Statistics: Clean vs Infected")
        table.add_column("Feature", style="cyan", no_wrap=False)
        table.add_column("Clean Mean", justify="right", style="green")
        table.add_column("Infected Mean", justify="right", style="red")
        table.add_column("Difference", justify="right", style="yellow")
        table.add_column("Discriminative", justify="center")
        
        # Compute statistics for each feature
        feature_cols = [col for col in df.columns if col not in ['sample_id', 'label']]
        
        # Sort by absolute difference (most discriminative first)
        feature_stats = []
        for feature in feature_cols:
            clean_mean = clean_samples[feature].mean()
            infected_mean = infected_samples[feature].mean()
            diff = abs(infected_mean - clean_mean)
            
            # Determine if feature is discriminative
            if diff > 1.0:
                discriminative = "✅" if infected_mean > clean_mean else "⬇️"
            elif diff > 0.5:
                discriminative = "📊"
            elif diff > 0.1:
                discriminative = "📉"
            else:
                discriminative = "❌"
            
            feature_stats.append({
                'feature': feature,
                'clean_mean': clean_mean,
                'infected_mean': infected_mean,
                'diff': diff,
                'discriminative': discriminative
            })
        
        # Sort by difference
        feature_stats.sort(key=lambda x: x['diff'], reverse=True)
        
        # Add rows to table (top 20 features)
        for stats in feature_stats[:20]:
            table.add_row(
                stats['feature'][:30] + ("..." if len(stats['feature']) > 30 else ""),
                f"{stats['clean_mean']:.4f}",
                f"{stats['infected_mean']:.4f}",
                f"{stats['diff']:.4f}",
                stats['discriminative']
            )
        
        if len(feature_stats) > 20:
            table.add_row(
                "...",
                "...",
                "...",
                "...",
                f"[dim]{len(feature_stats) - 20} more features[/dim]"
            )
        
        console.print(table)
        
        # Print overall statistics
        console.print("\n[bold]Overall Statistics:[/bold]")
        console.print(f"  Total features: {len(feature_cols)}")
        console.print(f"  Clean samples: {len(clean_samples)}")
        console.print(f"  Infected samples: {len(infected_samples)}")
        
        # Count discriminative features
        strong_discriminative = sum(1 for s in feature_stats if s['diff'] > 1.0)
        medium_discriminative = sum(1 for s in feature_stats if 0.5 < s['diff'] <= 1.0)
        
        console.print(f"  Strong discriminative features (diff > 1.0): {strong_discriminative}")
        console.print(f"  Medium discriminative features (diff 0.5-1.0): {medium_discriminative}")
    
    def print_error_summary(self) -> None:
        """Print summary of extractor errors."""
        total_errors = sum(self.extractor_errors.values())
        
        if total_errors > 0:
            console.print("\n[bold yellow]Extractor Error Summary:[/bold yellow]")
            for extractor, count in self.extractor_errors.items():
                if count > 0:
                    console.print(f"  {extractor:10}: {count} errors")
        else:
            logger.info("No extractor errors recorded")
    
    def get_feature_names(self) -> List[str]:
        """Get list of all feature names.
        
        Returns:
            List[str]: List of feature names in order
        """
        return self.feature_names.copy()


def load_labels(metadata_dir: Path) -> Dict[str, int]:
    """Load labels from metadata JSON files.
    
    Args:
        metadata_dir: Path to metadata directory
        
    Returns:
        Dict[str, int]: Dictionary mapping sample_id to label (0=clean, 1=infected)
    """
    labels = {}
    
    # Define metadata files and their labels
    metadata_files = [
        (metadata_dir / "clean_baseline_meta.json", 0),
        (metadata_dir / "controlled_infected_meta.json", 1),
        (metadata_dir / "progressive_infected_meta.json", 1)
    ]
    
    for file_path, label in metadata_files:
        if not file_path.exists():
            logger.warning(f"Metadata file not found: {file_path}")
            continue
        
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Handle different metadata formats
            if isinstance(data, list):
                # List of samples
                for sample in data:
                    if isinstance(sample, dict) and 'sample_id' in sample:
                        labels[sample['sample_id']] = label
                    elif isinstance(sample, str):
                        labels[sample] = label
            elif isinstance(data, dict):
                # Dictionary of samples
                if 'samples' in data:
                    for sample_id in data['samples']:
                        labels[sample_id] = label
                else:
                    # Assume keys are sample_ids
                    for sample_id in data.keys():
                        labels[sample_id] = label
            
            logger.debug(f"Loaded {len(data)} samples from {file_path.name}")
            
        except Exception as e:
            logger.error(f"Error loading metadata from {file_path}: {e}")
    
    logger.info(f"Total labels loaded: {len(labels)}")
    return labels


def verify_sample_directories() -> Tuple[int, int, int]:
    """Verify that sample directories exist and count expected files.
    
    Returns:
        Tuple[int, int, int]: (clean_count, controlled_count, progressive_count)
    """
    counts = {}
    
    directories = {
        'clean': CLEAN_BASELINE_DIR,
        'controlled': CONTROLLED_INFECTED_DIR,
        'progressive': PROGRESSIVE_INFECTED_DIR
    }
    
    for name, directory in directories.items():
        if directory.exists():
            lime_files = list(directory.glob("*.lime"))
            counts[name] = len(lime_files)
            logger.info(f"{name}: {counts[name]} .lime files found")
        else:
            logger.warning(f"Directory not found: {directory}")
            counts[name] = 0
    
    return counts.get('clean', 0), counts.get('controlled', 0), counts.get('progressive', 0)


def main() -> int:
    """Main entry point.
    
    Returns:
        int: Exit code (0 for success, 1 for errors)
    """
    console.print("[bold cyan]MemPersist Feature Extraction Pipeline[/bold cyan]")
    console.print("=" * 60)
    
    try:
        # Verify sample directories
        console.print("\n[bold]Checking sample directories:[/bold]")
        clean_count, controlled_count, progressive_count = verify_sample_directories()
        
        console.print(f"  Clean baseline: {clean_count} samples")
        console.print(f"  Controlled infected: {controlled_count} samples")
        console.print(f"  Progressive infected: {progressive_count} samples")
        console.print(f"  Total: {clean_count + controlled_count + progressive_count} samples")
        
        # Check if parsed volatility data exists
        parsed_volatility_path = METADATA_DIR / "parsed_volatility.json"
        if not parsed_volatility_path.exists():
            logger.error(f"Parsed volatility data not found at {parsed_volatility_path}")
            logger.error("Run volatility_analysis/parse_outputs.py first")
            return 1
        
        # Initialize pipeline
        console.print("\n[bold]Initializing feature pipeline...[/bold]")
        pipeline = FeaturePipeline()
        
        # Process all samples
        console.print("\n[bold]Processing samples...[/bold]")
        df = pipeline.process_all_samples(parsed_volatility_path, METADATA_DIR)
        
        if df.empty:
            logger.error("No features extracted")
            return 1
        
        # Print final summary
        console.print("\n[bold green]Feature Extraction Complete![/bold green]")
        console.print(f"  DataFrame shape: {df.shape}")
        console.print(f"  Samples: {len(df)}")
        console.print(f"  Features: {len(df.columns) - 2}")
        
        # Class distribution
        class_dist = df['label'].value_counts()
        console.print("\n[bold]Class Distribution:[/bold]")
        console.print(f"  Clean (0): {class_dist.get(0, 0)} samples")
        console.print(f"  Infected (1): {class_dist.get(1, 0)} samples")
        
        # Save feature list
        feature_list_path = FEATURES_DIR / "feature_list.txt"
        with open(feature_list_path, 'w') as f:
            for feature in df.columns[2:]:
                f.write(f"{feature}\n")
        
        console.print(f"\nFeature list saved to {feature_list_path}")
        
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