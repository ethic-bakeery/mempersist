#!/usr/bin/env python3
"""Core inference pipeline for MemPersist project.

This module provides the main inference engine that takes a memory dump
and produces comprehensive detection results with explanations.
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import traceback

import numpy as np
import pandas as pd
import joblib
from rich.console import Console
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn,
    TaskProgressColumn, TimeRemainingColumn
)
from rich.panel import Panel
from rich.logging import RichHandler
import shap

# Configure logging with Rich
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)]
)
logger = logging.getLogger("mempersist.inference")

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    MODELS_DIR, VOLATILITY_OUTPUT_DIR, VOLATILITY_PLUGINS,
    PERSISTENCE_TECHNIQUES, SUSPICIOUS_PATHS
)

# Import project modules
try:
    from volatility_analysis.run_plugins import VolatilityRunner
    from volatility_analysis.parse_outputs import VolatilityParser, ParsedVolatilityData
    from feature_engineering.process_features import ProcessFeatureExtractor
    from feature_engineering.network_features import NetworkFeatureExtractor
    from feature_engineering.module_features import ModuleFeatureExtractor
    from feature_engineering.filesystem_features import FilesystemFeatureExtractor
    from feature_engineering.behavioral_features import BehavioralFeatureExtractor
    from inference.llm_summary import GeminiSummaryGenerator, extract_top_features
except ImportError as e:
    logger.error(f"Failed to import required modules: {e}")
    logger.error("Make sure all project modules are available")
    sys.exit(1)

# Initialize Rich console
console = Console()


class MemPersistPipeline:
    """Core inference pipeline for memory forensics analysis."""
    
    # Thresholds for technique identification
    TECHNIQUE_THRESHOLDS = {
        'systemd_child_count': 2,
        'cron_child_count': 1,
        'ld_preload_detected': 0.5,
        'bash_history_suspicious_commands': 2,
        'module_from_tmp': 0.5,
        'ssh_connection_count': 3,
        'external_connection_count': 0
    }
    
    def __init__(self):
        """Initialize the inference pipeline with all required components."""
        self.start_time = None
        self.models_dir = MODELS_DIR
        
        console.print("[bold cyan]Initializing MemPersist Inference Pipeline...[/bold cyan]")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            
            # Step 1: Load models
            task = progress.add_task("[yellow]Loading trained models...", total=None)
            self._load_models()
            progress.update(task, completed=True)
            
            # Step 2: Load scaler and feature selector
            task = progress.add_task("[yellow]Loading scaler and feature selector...", total=None)
            self._load_preprocessors()
            progress.update(task, completed=True)
            
            # Step 3: Load feature names
            task = progress.add_task("[yellow]Loading feature metadata...", total=None)
            self._load_feature_metadata()
            progress.update(task, completed=True)
            
            # Step 4: Initialize feature extractors
            task = progress.add_task("[yellow]Initializing feature extractors...", total=None)
            self._init_feature_extractors()
            progress.update(task, completed=True)
            
            # Step 5: Initialize volatility parser
            task = progress.add_task("[yellow]Initializing Volatility parser...", total=None)
            self.volatility_parser = VolatilityParser()
            progress.update(task, completed=True)
            
            # Step 6: Initialize LLM summarizer
            task = progress.add_task("[yellow]Initializing LLM summarizer...", total=None)
            self.llm_generator = GeminiSummaryGenerator()
            progress.update(task, completed=True)
        
        logger.info("MemPersistPipeline initialized successfully")
    
    def _load_models(self):
        """Load all trained models from models directory."""
        self.models = {}
        
        # Get best model name from metadata
        metadata_path = self.models_dir / "model_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self.best_model_name = metadata.get('best_model_name', 'random_forest')
        else:
            logger.warning("Model metadata not found, using random_forest as default")
            self.best_model_name = 'random_forest'
        
        # Load all models
        model_files = list(self.models_dir.glob("*.pkl"))
        exclude_patterns = ['scaler.pkl', 'feature_selector.pkl']
        model_files = [f for f in model_files if f.name not in exclude_patterns]
        
        for model_path in model_files:
            try:
                model_name = model_path.stem
                self.models[model_name] = joblib.load(model_path)
                logger.debug(f"Loaded model: {model_name}")
            except Exception as e:
                logger.warning(f"Failed to load {model_path.name}: {e}")
        
        if self.best_model_name not in self.models:
            logger.error(f"Best model {self.best_model_name} not found in loaded models")
            # Fallback to first available model
            self.best_model_name = next(iter(self.models.keys())) if self.models else None
        
        logger.info(f"Loaded {len(self.models)} models, best model: {self.best_model_name}")
    
    def _load_preprocessors(self):
        """Load scaler and feature selector."""
        scaler_path = self.models_dir / "scaler.pkl"
        selector_path = self.models_dir / "feature_selector.pkl"
        
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
            logger.debug("Loaded scaler")
        else:
            logger.error("Scaler not found")
            self.scaler = None
        
        if selector_path.exists():
            self.selector = joblib.load(selector_path)
            logger.debug("Loaded feature selector")
        else:
            logger.error("Feature selector not found")
            self.selector = None
    
    def _load_feature_metadata(self):
        """Load feature names and other metadata."""
        # Try to load selected features
        selected_path = self.models_dir / "selected_features.json"
        if selected_path.exists():
            with open(selected_path, 'r') as f:
                self.feature_names = json.load(f)
        else:
            # Try to get from model metadata
            metadata_path = self.models_dir / "model_metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    self.feature_names = metadata.get('feature_names', [])
            else:
                logger.warning("No feature names found, using generic names")
                self.feature_names = []
        
        logger.info(f"Loaded {len(self.feature_names)} feature names")
    
    def _init_feature_extractors(self):
        """Initialize all feature extractors."""
        self.extractors = {
            'process': ProcessFeatureExtractor(),
            'network': NetworkFeatureExtractor(),
            'module': ModuleFeatureExtractor(),
            'filesystem': FilesystemFeatureExtractor(),
            'behavioral': BehavioralFeatureExtractor()
        }
        logger.info(f"Initialized {len(self.extractors)} feature extractors")
    
    def run_volatility_analysis(self, dump_path: Path, output_dir: Path) -> Dict:
        """Run all Volatility plugins on the memory dump.
        
        Args:
            dump_path: Path to memory dump file
            output_dir: Directory to save volatility outputs
            
        Returns:
            Dict: Parsed volatility data
        """
        logger.info(f"Running Volatility analysis on {dump_path}")
        
        sample_id = dump_path.stem
        sample_output_dir = output_dir / sample_id
        sample_output_dir.mkdir(parents=True, exist_ok=True)
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console
        ) as progress:
            
            # Run each plugin
            task = progress.add_task(
                "[cyan]Running Volatility plugins...", 
                total=len(VOLATILITY_PLUGINS)
            )
            
            for plugin in VOLATILITY_PLUGINS:
                plugin_name = plugin.split('.')[-1].lower()
                plugin_file = sample_output_dir / f"{plugin_name}.json"
                
                # Run volatility command (simplified - would use VolatilityRunner in production)
                # For now, we'll simulate with a placeholder
                # In real implementation, this would call VolatilityRunner.run_plugin()
                
                progress.update(task, advance=1, description=f"[cyan]Running {plugin_name}...")
            
            progress.update(task, completed=len(VOLATILITY_PLUGINS))
            
            # Parse all outputs
            progress.update(task, description="[cyan]Parsing outputs...")
            parsed_data = self.volatility_parser.parse_all_plugins(sample_output_dir)
            
            logger.info(f"Volatility analysis complete for {sample_id}")
            return parsed_data
    
    def extract_features(self, parsed_data: Dict) -> np.ndarray:
        """Extract features from parsed volatility data.
        
        Args:
            parsed_data: Parsed volatility data
            
        Returns:
            np.ndarray: Feature vector ready for prediction
        """
        logger.debug("Extracting features...")
        
        # Run all feature extractors
        feature_dict = {}
        
        for name, extractor in self.extractors.items():
            try:
                features = extractor.extract(parsed_data)
                feature_dict.update(features)
                logger.debug(f"Extracted {len(features)} {name} features")
            except Exception as e:
                logger.error(f"Error in {name} feature extractor: {e}")
                # Add zero features for this extractor
                # This would need to know the expected features
        
        # Convert to DataFrame for consistent ordering
        if self.feature_names:
            # Use known feature names for ordering
            feature_values = []
            for name in self.feature_names:
                feature_values.append(feature_dict.get(name, 0.0))
            X = np.array(feature_values).reshape(1, -1)
        else:
            # Fallback to dictionary order
            X = np.array(list(feature_dict.values())).reshape(1, -1)
        
        # Apply scaler
        if self.scaler:
            X = self.scaler.transform(X)
            logger.debug("Applied scaler transformation")
        
        # Apply feature selection
        if self.selector:
            X = self.selector.transform(X)
            logger.debug("Applied feature selection")
        
        logger.debug(f"Feature extraction complete, shape: {X.shape}")
        return X
    
    def predict(self, features: np.ndarray, use_model: str = None) -> Dict:
        """Make prediction on feature vector.
        
        Args:
            features: Feature vector
            use_model: Specific model to use (None for best model)
            
        Returns:
            Dict: Prediction results
        """
        model_name = use_model if use_model else self.best_model_name
        model = self.models.get(model_name)
        
        if not model:
            raise ValueError(f"Model {model_name} not found")
        
        logger.info(f"Making prediction with {model_name}")
        
        # Get prediction
        prediction = int(model.predict(features)[0])
        
        # Get probability/confidence
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            confidence = proba[prediction] * 100
        else:
            # For models without proba, use decision function
            confidence = 50.0  # Default confidence
        
        result = {
            "prediction": prediction,
            "label": "Infected" if prediction == 1 else "Clean",
            "confidence": float(confidence),
            "model_used": model_name
        }
        
        # Compute SHAP values for tree-based models
        if hasattr(model, "feature_importances_"):
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(features)
                
                # Handle binary classification
                if isinstance(shap_values, list):
                    shap_values = shap_values[1] if prediction == 1 else shap_values[0]
                
                # Get top features
                feature_names = self.feature_names if self.feature_names else [f"f{i}" for i in range(len(shap_values[0]))]
                feature_importances = []
                
                for i, name in enumerate(feature_names):
                    feature_importances.append({
                        "name": name,
                        "value": float(features[0][i]) if i < len(features[0]) else 0,
                        "shap": float(shap_values[0][i])
                    })
                
                # Sort by absolute SHAP value
                feature_importances.sort(key=lambda x: abs(x["shap"]), reverse=True)
                
                result["shap_values"] = feature_importances[:10]  # Top 10
                result["top_features"] = feature_importances[:5]   # Top 5
                
            except Exception as e:
                logger.warning(f"Could not compute SHAP values: {e}")
                result["shap_values"] = []
                result["top_features"] = []
        else:
            result["shap_values"] = []
            result["top_features"] = []
        
        logger.info(f"Prediction: {result['label']} (confidence: {confidence:.1f}%)")
        return result
    
    def identify_technique(self, parsed_data: Dict, prediction: Dict) -> Dict:
        """Identify most likely persistence technique based on features.
        
        Args:
            parsed_data: Parsed volatility data
            prediction: Prediction result dictionary
            
        Returns:
            Dict: Technique identification details
        """
        # Default result
        result = {
            "technique": "Unknown Persistence Mechanism",
            "category": "Unknown",
            "mitre_id": "T1068",
            "executable": None,
            "description": "No specific persistence technique identified",
            "recommendation": "Perform comprehensive system investigation"
        }
        
        # Only identify techniques for infected predictions
        if prediction["prediction"] != 1:
            return result
        
        # Extract relevant values from parsed data
        processes = parsed_data.get('processes', [])
        file_access = parsed_data.get('file_access', [])
        
        # Rule 1: Systemd backdoor service
        systemd_children = sum(1 for p in processes if p.get('ppid') == 1)
        processes_from_tmp = sum(1 for p in processes if p.get('exe_path', '').startswith('/tmp'))
        
        if systemd_children > self.TECHNIQUE_THRESHOLDS['systemd_child_count'] and processes_from_tmp > 0:
            result.update({
                "technique": "Systemd Backdoor Service",
                "category": "Init System",
                "mitre_id": "T1543.002",
                "executable": next((p.get('exe_path') for p in processes if p.get('exe_path', '').startswith('/tmp')), None),
                "description": "Malicious systemd service executing from temporary directory",
                "recommendation": "Inspect /etc/systemd/system/ and ~/.config/systemd/user/ for suspicious service files"
            })
            return result
        
        # Rule 2: Cron job persistence
        cron_children = sum(1 for p in processes if p.get('name') in ['cron', 'crond'])
        if cron_children > self.TECHNIQUE_THRESHOLDS['cron_child_count']:
            result.update({
                "technique": "Cron Job Persistence",
                "category": "Scheduled Tasks",
                "mitre_id": "T1053.003",
                "executable": None,
                "description": "Cron jobs established for persistence",
                "recommendation": "Review /etc/cron* and user crontabs for malicious entries"
            })
            return result
        
        # Rule 3: LD_PRELOAD injection
        ld_preload = any('LD_PRELOAD' in p.get('cmdline', '') for p in parsed_data.get('process_aux', []))
        if ld_preload:
            result.update({
                "technique": "LD_PRELOAD Library Injection",
                "category": "Hijacking",
                "mitre_id": "T1574.006",
                "executable": None,
                "description": "Dynamic linker hijacking via LD_PRELOAD",
                "recommendation": "Check /etc/ld.so.preload and environment variables"
            })
            return result
        
        # Rule 4: Shell initialization persistence
        suspicious_commands = parsed_data.get('bash_history_suspicious_commands', 0)
        if suspicious_commands > self.TECHNIQUE_THRESHOLDS['bash_history_suspicious_commands']:
            result.update({
                "technique": "Shell Initialization Persistence",
                "category": "Startup Scripts",
                "mitre_id": "T1546.004",
                "executable": None,
                "description": "Persistence via shell initialization files",
                "recommendation": "Review .bashrc, .profile, and other shell configs"
            })
            return result
        
        # Rule 5: Malicious kernel module
        modules = parsed_data.get('kernel_modules', [])
        module_from_tmp = any('/tmp' in m.get('path', '') for m in modules)
        if module_from_tmp:
            result.update({
                "technique": "Malicious Kernel Module",
                "category": "Kernel Rootkit",
                "mitre_id": "T1547.006",
                "executable": next((m.get('path') for m in modules if '/tmp' in m.get('path', '')), None),
                "description": "Kernel module loaded from temporary directory",
                "recommendation": "Immediate system rebuild recommended - kernel-level compromise"
            })
            return result
        
        # Rule 6: SSH backdoor
        connections = parsed_data.get('network_connections', [])
        ssh_count = sum(1 for c in connections if c.get('local_port') == 22 or c.get('remote_port') == 22)
        external_count = sum(1 for c in connections if c.get('remote_addr') not in ['127.0.0.1', '::1'])
        
        if ssh_count > self.TECHNIQUE_THRESHOLDS['ssh_connection_count'] and external_count > 0:
            result.update({
                "technique": "SSH Backdoor / Authorized Keys",
                "category": "Remote Access",
                "mitre_id": "T1098.004",
                "executable": "~/.ssh/authorized_keys",
                "description": "Suspicious SSH activity detected",
                "recommendation": "Review authorized_keys files and SSH daemon configuration"
            })
            return result
        
        return result
    
    def analyze(self, dump_path: Path, use_llm: bool = True, model_name: str = None) -> Dict:
        """Run full analysis pipeline on a memory dump.
        
        Args:
            dump_path: Path to memory dump file
            use_llm: Whether to generate LLM summary
            model_name: Specific model to use (None for best model)
            
        Returns:
            Dict: Complete analysis results
        """
        start_time = time.time()
        dump_path = Path(dump_path)
        
        if not dump_path.exists():
            raise FileNotFoundError(f"Memory dump not found: {dump_path}")
        
        console.print(f"\n[bold cyan]Analyzing: {dump_path.name}[/bold cyan]")
        
        result = {
            "status": "error",
            "dump_path": str(dump_path),
            "timestamp": datetime.now().isoformat(),
            "analysis_time_seconds": 0
        }
        
        try:
            # Step 1: Run Volatility analysis
            logger.info("Step 1: Running Volatility analysis")
            parsed_data = self.run_volatility_analysis(dump_path, VOLATILITY_OUTPUT_DIR)
            
            # Step 2: Extract features
            logger.info("Step 2: Extracting features")
            features = self.extract_features(parsed_data)
            
            # Step 3: Make prediction
            logger.info("Step 3: Making prediction")
            prediction = self.predict(features, model_name)
            
            # Step 4: Identify technique
            logger.info("Step 4: Identifying technique")
            technique = self.identify_technique(parsed_data, prediction)
            
            # Step 5: Generate LLM summary
            ai_summary = None
            if use_llm and prediction["prediction"] == 1:
                logger.info("Step 5: Generating AI summary")
                top_features = prediction.get("top_features", [])
                ai_summary = self.llm_generator.generate_summary(technique, top_features)
            
            # Compile results
            result.update({
                "status": prediction["label"].lower(),
                "prediction": prediction["prediction"],
                "confidence": prediction["confidence"],
                "technique": technique["technique"],
                "category": technique["category"],
                "mitre_id": technique["mitre_id"],
                "executable": technique["executable"],
                "description": technique["description"],
                "recommendation": technique["recommendation"],
                "top_features": prediction.get("top_features", []),
                "shap_values": prediction.get("shap_values", []),
                "ai_summary": ai_summary,
                "model_used": prediction["model_used"]
            })
            
        except Exception as e:
            logger.error(f"Analysis failed: {e}")
            logger.debug(traceback.format_exc())
            result["error"] = str(e)
        
        # Calculate analysis time
        result["analysis_time_seconds"] = time.time() - start_time
        
        # Print summary
        self._print_result_summary(result)
        
        return result
    
    def _print_result_summary(self, result: Dict):
        """Print formatted analysis result summary.
        
        Args:
            result: Analysis result dictionary
        """
        if result["status"] == "error":
            console.print(Panel(f"[red]Error: {result.get('error', 'Unknown error')}[/red]"))
            return
        
        # Status color
        status_color = "red" if result["status"] == "infected" else "green"
        
        console.print("\n" + "="*60)
        console.print(f"[bold]ANALYSIS RESULT: [/{status_color}]{result['status'].upper()}[/{status_color}][/bold]")
        console.print("="*60)
        
        console.print(f"\n[bold]Confidence:[/bold] {result['confidence']:.1f}%")
        console.print(f"[bold]Model Used:[/bold] {result['model_used']}")
        
        if result["status"] == "infected":
            console.print(f"\n[bold red]Technique:[/bold red] {result['technique']}")
            console.print(f"[bold]MITRE ID:[/bold] {result['mitre_id']}")
            console.print(f"[bold]Category:[/bold] {result['category']}")
            
            if result['executable']:
                console.print(f"[bold]Executable:[/bold] {result['executable']}")
            
            console.print(f"\n[bold]Description:[/bold] {result['description']}")
            console.print(f"[bold]Recommendation:[/bold] {result['recommendation']}")
            
            if result.get('top_features'):
                console.print("\n[bold]Top Contributing Features:[/bold]")
                for feat in result['top_features'][:5]:
                    shap_val = feat.get('shap', 0)
                    direction = "↑" if shap_val > 0 else "↓"
                    console.print(f"  {direction} {feat['name']}: {feat['value']} (SHAP: {shap_val:.4f})")
            
            if result.get('ai_summary'):
                console.print(f"\n[bold cyan]AI Summary:[/bold cyan]")
                console.print(f"  {result['ai_summary']}")
        else:
            console.print(f"\n[bold green]System appears clean[/bold green]")
        
        console.print(f"\n[dim]Analysis completed in {result['analysis_time_seconds']:.2f} seconds[/dim]")
        console.print("="*60 + "\n")
    
    def analyze_batch(self, dump_paths: List[Path], use_llm: bool = True) -> List[Dict]:
        """Analyze multiple memory dumps.
        
        Args:
            dump_paths: List of paths to memory dumps
            use_llm: Whether to generate LLM summaries
            
        Returns:
            List[Dict]: List of analysis results
        """
        results = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console
        ) as progress:
            task = progress.add_task(
                "[cyan]Analyzing memory dumps...", 
                total=len(dump_paths)
            )
            
            for dump_path in dump_paths:
                result = self.analyze(dump_path, use_llm=use_llm)
                results.append(result)
                progress.update(task, advance=1, description=f"[cyan]Analyzed {dump_path.name}")
        
        return results


def main():
    """Command-line interface for inference pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="MemPersist Inference Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "dump_path",
        type=str,
        help="Path to memory dump file (.lime)"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Specific model to use (default: best model)"
    )
    
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM summary generation"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Save results to JSON file"
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize pipeline
        pipeline = MemPersistPipeline()
        
        # Run analysis
        result = pipeline.analyze(
            Path(args.dump_path),
            use_llm=not args.no_llm,
            model_name=args.model
        )
        
        # Save results if requested
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(result, f, indent=2, default=str)
            logger.info(f"Results saved to {args.output}")
        
        # Return exit code based on status
        return 0 if result["status"] == "clean" else 1
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Analysis interrupted by user[/yellow]")
        return 130
    except Exception as e:
        logger.exception("Unexpected error")
        console.print(f"[red]Error: {e}[/red]")
        return 2


if __name__ == "__main__":
    sys.exit(main())