#!/usr/bin/env python3
"""Volatility 3 plugin executor for MemPersist project.

This script runs Volatility 3 plugins on all memory dumps and saves the JSON output
to structured directories for further feature extraction.
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Set
import traceback

from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('mempersist.run_plugins')

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
try:
    from config import (
        CLEAN_BASELINE_DIR,
        CONTROLLED_INFECTED_DIR,
        PROGRESSIVE_INFECTED_DIR,
        VOLATILITY_OUTPUT_DIR,
        VOLATILITY_PLUGINS
    )
except ImportError as e:
    logger.error(f"Failed to import config: {e}")
    logger.error("Make sure config.py exists in the project root")
    sys.exit(1)


class VolatilityRunner:
    """Runs Volatility 3 plugins on memory dumps and manages output."""
    
    # Volatility command timeout in seconds
    VOLATILITY_TIMEOUT = 300
    
    # Maximum number of retry attempts for failed plugins
    MAX_RETRIES = 3
    
    # Maximum number of parallel workers
    MAX_WORKERS = 2
    
    # Required plugins that must be present for a sample to be considered processed
    REQUIRED_PLUGINS = [p.split('.')[-1].lower() for p in VOLATILITY_PLUGINS]
    
    def __init__(self, force_rerun: bool = False):
        """Initialize the Volatility runner.
        
        Args:
            force_rerun: If True, rerun plugins even if output exists
        """
        self.force_rerun = force_rerun
        self.results: Dict[str, Dict[str, Any]] = {}
        self.errors: Dict[str, List[Dict[str, Any]]] = {}
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
        
        # Ensure output directory exists
        VOLATILITY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Volatility output directory: {VOLATILITY_OUTPUT_DIR}")
        logger.info(f"Force rerun: {force_rerun}")
        logger.info(f"Required plugins: {', '.join(self.REQUIRED_PLUGINS)}")
    
    def get_memory_dumps(self) -> List[Tuple[str, Path, str]]:
        """Get all memory dumps from the three source directories.
        
        Returns:
            List[Tuple[str, Path, str]]: List of (sample_id, file_path, category)
        """
        dumps = []
        categories = {
            'clean_baseline': CLEAN_BASELINE_DIR,
            'controlled_infected': CONTROLLED_INFECTED_DIR,
            'progressive_infected': PROGRESSIVE_INFECTED_DIR
        }
        
        for category, directory in categories.items():
            if not directory.exists():
                logger.warning(f"Directory not found: {directory}")
                continue
            
            for file_path in directory.glob('*.lime'):
                sample_id = file_path.stem  # Remove .lime extension
                dumps.append((sample_id, file_path, category))
                logger.debug(f"Found dump: {sample_id} ({category})")
        
        logger.info(f"Found {len(dumps)} memory dumps to process")
        return dumps
    
    def get_sample_output_dir(self, sample_id: str) -> Path:
        """Get output directory for a sample.
        
        Args:
            sample_id: Sample identifier
            
        Returns:
            Path: Output directory path
        """
        return VOLATILITY_OUTPUT_DIR / sample_id
    
    def get_existing_plugins(self, sample_id: str) -> Set[str]:
        """Get set of plugins that already have output files for a sample.
        
        Args:
            sample_id: Sample identifier
            
        Returns:
            Set[str]: Set of plugin names that have output files
        """
        output_dir = self.get_sample_output_dir(sample_id)
        if not output_dir.exists():
            return set()
        
        existing = set()
        for plugin_file in output_dir.glob('*.json'):
            plugin_name = plugin_file.stem
            existing.add(plugin_name)
        
        return existing
    
    def is_sample_processed(self, sample_id: str) -> bool:
        """Check if all plugins have been processed for a sample.
        
        Args:
            sample_id: Sample identifier
            
        Returns:
            bool: True if all plugins have output files
        """
        if self.force_rerun:
            return False
        
        existing_plugins = self.get_existing_plugins(sample_id)
        return all(plugin in existing_plugins for plugin in self.REQUIRED_PLUGINS)
    
    def run_plugin(self, dump_path: Path, sample_id: str, plugin: str, 
                   retry_count: int = 0) -> Tuple[bool, Optional[Path], Optional[str]]:
        """Run a single Volatility plugin on a memory dump.
        
        Args:
            dump_path: Path to memory dump file
            sample_id: Sample identifier
            plugin: Full Volatility plugin name (e.g., linux.pslist.PsList)
            retry_count: Current retry attempt number
            
        Returns:
            Tuple[bool, Optional[Path], Optional[str]]: 
                (success, output_file_path, error_message)
        """
        plugin_name = plugin.split('.')[-1].lower()
        output_dir = self.get_sample_output_dir(sample_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        json_file = output_dir / f"{plugin_name}.json"
        error_file = output_dir / f"{plugin_name}_error.txt"
        
        # Skip if already processed and not forcing rerun
        if not self.force_rerun and json_file.exists():
            logger.debug(f"Skipping {sample_id}/{plugin_name} - already processed")
            return True, json_file, None
        
        # Build command
        cmd = ['vol', '-f', str(dump_path), '-r', 'json', plugin]
        
        try:
            logger.debug(f"Running: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.VOLATILITY_TIMEOUT,
                check=False
            )
            
            # Check for errors in execution
            if result.returncode != 0:
                error_msg = f"Volatility returned code {result.returncode}"
                if result.stderr:
                    error_msg += f": {result.stderr[:200]}"
                
                # Save error to file
                with open(error_file, 'w') as f:
                    f.write(f"Command: {' '.join(cmd)}\n")
                    f.write(f"Return code: {result.returncode}\n")
                    f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                    f.write("-" * 80 + "\n")
                    f.write("STDERR:\n")
                    f.write(result.stderr)
                    f.write("-" * 80 + "\n")
                    f.write("STDOUT:\n")
                    f.write(result.stdout)
                
                # Retry logic
                if retry_count < self.MAX_RETRIES - 1:
                    wait_time = 2 ** retry_count
                    logger.warning(f"Retry {retry_count + 1}/{self.MAX_RETRIES} for "
                                 f"{sample_id}/{plugin_name} in {wait_time}s")
                    time.sleep(wait_time)
                    return self.run_plugin(dump_path, sample_id, plugin, retry_count + 1)
                
                return False, None, error_msg
            
            # Try to parse JSON to validate it
            try:
                json_data = json.loads(result.stdout)
                
                # Add metadata to JSON
                output_data = {
                    "plugin": plugin,
                    "plugin_name": plugin_name,
                    "sample_id": sample_id,
                    "dump_file": str(dump_path.name),
                    "timestamp": datetime.now().isoformat(),
                    "data": json_data
                }
                
                # Save JSON output
                with open(json_file, 'w') as f:
                    json.dump(output_data, f, indent=2)
                
                logger.debug(f"Successfully saved {json_file}")
                return True, json_file, None
                
            except json.JSONDecodeError as e:
                error_msg = f"Invalid JSON output: {str(e)}"
                
                # Save raw output for debugging
                with open(error_file, 'w') as f:
                    f.write(f"Command: {' '.join(cmd)}\n")
                    f.write(f"JSON Decode Error: {str(e)}\n")
                    f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                    f.write("-" * 80 + "\n")
                    f.write("Raw output (first 1000 chars):\n")
                    f.write(result.stdout[:1000])
                
                # Retry for JSON errors
                if retry_count < self.MAX_RETRIES - 1:
                    wait_time = 2 ** retry_count
                    logger.warning(f"JSON error, retry {retry_count + 1}/{self.MAX_RETRIES} "
                                 f"for {sample_id}/{plugin_name} in {wait_time}s")
                    time.sleep(wait_time)
                    return self.run_plugin(dump_path, sample_id, plugin, retry_count + 1)
                
                return False, None, error_msg
                
        except subprocess.TimeoutExpired:
            error_msg = f"Timeout after {self.VOLATILITY_TIMEOUT} seconds"
            
            # Save timeout error
            with open(error_file, 'w') as f:
                f.write(f"Command: {' '.join(cmd)}\n")
                f.write(f"Error: {error_msg}\n")
                f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            
            # Retry for timeouts
            if retry_count < self.MAX_RETRIES - 1:
                wait_time = 2 ** retry_count
                logger.warning(f"Timeout, retry {retry_count + 1}/{self.MAX_RETRIES} "
                             f"for {sample_id}/{plugin_name} in {wait_time}s")
                time.sleep(wait_time)
                return self.run_plugin(dump_path, sample_id, plugin, retry_count + 1)
            
            return False, None, error_msg
            
        except subprocess.SubprocessError as e:
            error_msg = f"Subprocess error: {str(e)}"
            
            with open(error_file, 'w') as f:
                f.write(f"Command: {' '.join(cmd)}\n")
                f.write(f"Error: {error_msg}\n")
                f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                f.write(traceback.format_exc())
            
            return False, None, error_msg
            
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            
            with open(error_file, 'w') as f:
                f.write(f"Command: {' '.join(cmd)}\n")
                f.write(f"Error: {error_msg}\n")
                f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                f.write(traceback.format_exc())
            
            return False, None, error_msg
    
    def process_sample(self, sample_id: str, dump_path: Path, category: str,
                       pbar: Optional[tqdm] = None) -> Dict[str, Any]:
        """Process all plugins for a single sample.
        
        Args:
            sample_id: Sample identifier
            dump_path: Path to memory dump file
            category: Sample category (clean_baseline, controlled_infected, etc.)
            pbar: Optional tqdm progress bar for inner progress
            
        Returns:
            Dict[str, Any]: Processing results for this sample
        """
        results = {
            "sample_id": sample_id,
            "category": category,
            "path": str(dump_path),
            "size_gb": dump_path.stat().st_size / (1024**3),
            "plugins": {},
            "success_count": 0,
            "failure_count": 0,
            "skipped_count": 0,
            "status": "pending"
        }
        
        # Check if already processed
        if self.is_sample_processed(sample_id):
            logger.debug(f"Sample {sample_id} already fully processed, skipping")
            results["status"] = "skipped"
            results["skipped_count"] = len(self.REQUIRED_PLUGINS)
            if pbar:
                pbar.update(len(self.REQUIRED_PLUGINS))
            return results
        
        # Get existing plugins to avoid reprocessing
        existing_plugins = self.get_existing_plugins(sample_id)
        
        # Process each plugin
        for plugin in VOLATILITY_PLUGINS:
            plugin_name = plugin.split('.')[-1].lower()
            
            # Skip if already exists and not forcing rerun
            if not self.force_rerun and plugin_name in existing_plugins:
                results["plugins"][plugin_name] = {
                    "status": "skipped",
                    "output": str(self.get_sample_output_dir(sample_id) / f"{plugin_name}.json")
                }
                results["skipped_count"] += 1
                if pbar:
                    pbar.update(1)
                continue
            
            # Run the plugin
            success, output_file, error = self.run_plugin(dump_path, sample_id, plugin)
            
            if success:
                results["plugins"][plugin_name] = {
                    "status": "success",
                    "output": str(output_file)
                }
                results["success_count"] += 1
            else:
                results["plugins"][plugin_name] = {
                    "status": "failed",
                    "error": error
                }
                results["failure_count"] += 1
                
                # Track errors for summary
                error_key = f"{sample_id}/{plugin_name}"
                if error_key not in self.errors:
                    self.errors[error_key] = []
                self.errors[error_key].append({
                    "error": error,
                    "timestamp": datetime.now().isoformat(),
                    "retry_count": self.MAX_RETRIES
                })
            
            if pbar:
                pbar.update(1)
        
        results["status"] = "completed"
        if results["failure_count"] > 0:
            results["status"] = "partial" if results["success_count"] > 0 else "failed"
        
        return results
    
    def run_all(self) -> Dict[str, Any]:
        """Run all plugins on all memory dumps using thread pool.
        
        Returns:
            Dict[str, Any]: Complete run report
        """
        self.start_time = datetime.now()
        dumps = self.get_memory_dumps()
        
        if not dumps:
            logger.warning("No memory dumps found to process")
            return {}
        
        total_plugins = len(dumps) * len(VOLATILITY_PLUGINS)
        logger.info(f"Processing {len(dumps)} samples with {len(VOLATILITY_PLUGINS)} plugins each")
        logger.info(f"Total plugin executions: {total_plugins}")
        
        # Create progress bars
        with tqdm(total=len(dumps), desc="Samples", position=0, colour="green") as sample_pbar, \
             tqdm(total=total_plugins, desc="Plugins", position=1, colour="blue") as plugin_pbar:
            
            # Use ThreadPoolExecutor for parallel processing
            with ThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
                # Submit all tasks
                future_to_sample = {}
                for sample_id, dump_path, category in dumps:
                    future = executor.submit(
                        self.process_sample, 
                        sample_id, 
                        dump_path, 
                        category,
                        plugin_pbar
                    )
                    future_to_sample[future] = (sample_id, dump_path, category)
                
                # Process completed futures
                for future in as_completed(future_to_sample):
                    sample_id, dump_path, category = future_to_sample[future]
                    try:
                        result = future.result(timeout=600)  # 10 minute timeout per sample
                        self.results[sample_id] = result
                        
                        # Update sample progress bar description
                        status_emoji = {
                            "completed": "✅",
                            "partial": "⚠️",
                            "failed": "❌",
                            "skipped": "⏭️"
                        }.get(result["status"], "❓")
                        
                        sample_pbar.set_description(
                            f"Samples [{status_emoji}] {sample_id[:30]}"
                        )
                        sample_pbar.update(1)
                        
                        # Log sample completion
                        if result["failure_count"] > 0:
                            logger.warning(
                                f"Sample {sample_id}: {result['success_count']}✓ "
                                f"{result['failure_count']}✗ {result['skipped_count']}⏭️"
                            )
                        else:
                            logger.info(
                                f"Sample {sample_id}: {result['success_count']}✓ "
                                f"{result['skipped_count']}⏭️"
                            )
                            
                    except Exception as e:
                        logger.error(f"Error processing sample {sample_id}: {e}")
                        self.errors[sample_id] = [{
                            "error": str(e),
                            "traceback": traceback.format_exc(),
                            "timestamp": datetime.now().isoformat()
                        }]
                        sample_pbar.update(1)
        
        self.end_time = datetime.now()
        
        # Generate and save run report
        report = self.generate_report()
        self.save_report(report)
        
        return report
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive run report.
        
        Returns:
            Dict[str, Any]: Run report
        """
        total_samples = len(self.results)
        total_plugins_executions = 0
        total_success = 0
        total_failed = 0
        total_skipped = 0
        
        # Calculate totals
        for result in self.results.values():
            total_success += result.get("success_count", 0)
            total_failed += result.get("failure_count", 0)
            total_skipped += result.get("skipped_count", 0)
        
        total_plugins_executions = total_success + total_failed + total_skipped
        
        # Calculate time taken
        time_taken = 0
        if self.end_time and self.start_time:
            time_taken = (self.end_time - self.start_time).total_seconds()
        
        # Per-plugin statistics
        plugin_stats = {}
        for plugin in VOLATILITY_PLUGINS:
            plugin_name = plugin.split('.')[-1].lower()
            plugin_stats[plugin_name] = {
                "success": 0,
                "failed": 0,
                "skipped": 0
            }
        
        for result in self.results.values():
            for plugin_name, plugin_result in result["plugins"].items():
                status = plugin_result["status"]
                if status == "success":
                    plugin_stats[plugin_name]["success"] += 1
                elif status == "failed":
                    plugin_stats[plugin_name]["failed"] += 1
                else:
                    plugin_stats[plugin_name]["skipped"] += 1
        
        # Category statistics
        category_stats = {}
        for result in self.results.values():
            category = result["category"]
            if category not in category_stats:
                category_stats[category] = {
                    "total": 0,
                    "success": 0,
                    "failed": 0,
                    "skipped": 0,
                    "samples": []
                }
            category_stats[category]["total"] += 1
            category_stats[category]["success"] += result.get("success_count", 0)
            category_stats[category]["failed"] += result.get("failure_count", 0)
            category_stats[category]["skipped"] += result.get("skipped_count", 0)
            category_stats[category]["samples"].append({
                "sample_id": result["sample_id"],
                "status": result["status"],
                "success": result.get("success_count", 0),
                "failed": result.get("failure_count", 0)
            })
        
        # Sample status summary
        status_summary = {
            "completed": sum(1 for r in self.results.values() if r["status"] == "completed"),
            "partial": sum(1 for r in self.results.values() if r["status"] == "partial"),
            "failed": sum(1 for r in self.results.values() if r["status"] == "failed"),
            "skipped": sum(1 for r in self.results.values() if r["status"] == "skipped")
        }
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "run_configuration": {
                "force_rerun": self.force_rerun,
                "timeout_seconds": self.VOLATILITY_TIMEOUT,
                "max_retries": self.MAX_RETRIES,
                "max_workers": self.MAX_WORKERS,
                "plugins": VOLATILITY_PLUGINS
            },
            "summary": {
                "total_samples": total_samples,
                "total_plugins_executions": total_plugins_executions,
                "total_successful": total_success,
                "total_failed": total_failed,
                "total_skipped": total_skipped,
                "success_rate": f"{(total_success / total_plugins_executions * 100):.2f}%" if total_plugins_executions > 0 else "N/A",
                "time_taken_seconds": round(time_taken, 2),
                "time_taken_formatted": time.strftime("%H:%M:%S", time.gmtime(time_taken))
            },
            "status_summary": status_summary,
            "category_statistics": category_stats,
            "plugin_statistics": plugin_stats,
            "errors": self.errors,
            "samples": self.results
        }
        
        return report
    
    def save_report(self, report: Dict[str, Any]) -> Path:
        """Save run report to JSON file.
        
        Args:
            report: Run report dictionary
            
        Returns:
            Path: Path to saved report
        """
        report_file = VOLATILITY_OUTPUT_DIR / "run_report.json"
        
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Run report saved to {report_file}")
        
        # Also save a summary file with just the statistics
        summary_file = VOLATILITY_OUTPUT_DIR / "run_summary.json"
        summary = {
            "timestamp": report["timestamp"],
            "summary": report["summary"],
            "status_summary": report["status_summary"],
            "plugin_statistics": report["plugin_statistics"],
            "error_count": len(self.errors)
        }
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Run summary saved to {summary_file}")
        
        return report_file
    
    def print_summary(self, report: Dict[str, Any]) -> None:
        """Print summary of the run.
        
        Args:
            report: Run report dictionary
        """
        if not report:
            print("\nNo data to summarize")
            return
        
        summary = report["summary"]
        status = report["status_summary"]
        
        print("\n" + "="*60)
        print("VOLATILITY PLUGIN EXECUTION SUMMARY")
        print("="*60)
        
        print(f"\n📊 OVERALL STATISTICS:")
        print(f"  Total Samples:       {summary['total_samples']}")
        print(f"  Total Executions:    {summary['total_plugins_executions']}")
        print(f"  ✅ Successful:        {summary['total_successful']}")
        print(f"  ❌ Failed:            {summary['total_failed']}")
        print(f"  ⏭️ Skipped:           {summary['total_skipped']}")
        print(f"  Success Rate:        {summary['success_rate']}")
        print(f"  Time Taken:          {summary['time_taken_formatted']}")
        
        print(f"\n📋 SAMPLE STATUS:")
        print(f"  ✅ Completed:         {status['completed']}")
        print(f"  ⚠️ Partial:           {status['partial']}")
        print(f"  ❌ Failed:            {status['failed']}")
        print(f"  ⏭️ Skipped:           {status['skipped']}")
        
        print(f"\n🔧 PLUGIN STATISTICS:")
        plugin_stats = report["plugin_statistics"]
        for plugin, stats in plugin_stats.items():
            status_color = "✅" if stats["failed"] == 0 else "⚠️" if stats["failed"] < 3 else "❌"
            print(f"  {status_color} {plugin:20} "
                  f"✓ {stats['success']:3}  ✗ {stats['failed']:3}  ⏭️ {stats['skipped']:3}")
        
        if report["errors"]:
            print(f"\n⚠️ ERRORS ({len(report['errors'])} total):")
            for i, (error_key, errors) in enumerate(list(report["errors"].items())[:5]):
                print(f"  • {error_key}: {errors[0]['error'][:100]}...")
            if len(report["errors"]) > 5:
                print(f"  ... and {len(report['errors']) - 5} more errors")
        
        print("\n" + "="*60)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Run Volatility 3 plugins on all memory dumps",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  run_plugins.py                         # Process all dumps
  run_plugins.py --force                  # Reprocess even if output exists
  run_plugins.py --workers 4               # Use 4 parallel workers
  run_plugins.py --timeout 600             # Set timeout to 600 seconds
  run_plugins.py --retries 5                # Set max retries to 5
  run_plugins.py --verbose                  # Enable verbose logging
        """
    )
    
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force rerun even if output already exists"
    )
    
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=2,
        help="Maximum number of parallel workers (default: 2)"
    )
    
    parser.add_argument(
        "--timeout", "-t",
        type=int,
        default=300,
        help="Timeout in seconds for each plugin (default: 300)"
    )
    
    parser.add_argument(
        "--retries", "-r",
        type=int,
        default=3,
        help="Maximum retry attempts for failed plugins (default: 3)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    return parser.parse_args()


def main() -> int:
    """Main entry point.
    
    Returns:
        int: Exit code (0 for success, 1 for errors)
    """
    args = parse_arguments()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize runner
        runner = VolatilityRunner(force_rerun=args.force)
        runner.MAX_WORKERS = args.workers
        runner.VOLATILITY_TIMEOUT = args.timeout
        runner.MAX_RETRIES = args.retries
        
        # Run all plugins
        print("\n🔍 Starting Volatility plugin execution...\n")
        report = runner.run_all()
        
        if not report:
            print("\n⚠️ No processing performed")
            return 0
        
        # Print summary
        runner.print_summary(report)
        
        # Determine exit code (1 if any failures)
        if report["summary"]["total_failed"] > 0:
            print("\n❌ Some plugins failed to execute. Check the error log for details.")
            return 1
        else:
            print("\n✅ All plugins executed successfully!")
            return 0
            
    except KeyboardInterrupt:
        print("\n\n⚠️ Processing interrupted by user")
        return 130
    except Exception as e:
        logger.exception("Unexpected error")
        print(f"\n❌ Unexpected error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())