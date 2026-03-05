#!/usr/bin/env python3
"""MemPersist Batch Analysis Script

Analyzes multiple memory dumps and produces a summary report.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback

from colorama import init, Fore, Style
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.live import Live
from rich.text import Text
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

# Initialize colorama
init(autoreset=True)

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("batch_analyze")

# Import project modules
try:
    from inference.pipeline import MemPersistPipeline
except ImportError as e:
    print(f"{Fore.RED}Error importing project modules: {e}{Style.RESET_ALL}")
    sys.exit(2)

# Initialize Rich console
console = Console()


class BatchAnalyzer:
    """Analyzes multiple memory dumps in parallel."""
    
    def __init__(self, input_dir: Path, model: str = "xgboost", use_llm: bool = False):
        """Initialize batch analyzer.
        
        Args:
            input_dir: Directory containing .lime files
            model: Model name to use
            use_llm: Whether to use LLM summaries
        """
        self.input_dir = Path(input_dir)
        self.model = model
        self.use_llm = use_llm
        
        if not self.input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
        # Find all .lime files
        self.dump_files = list(self.input_dir.glob("*.lime"))
        self.dump_files.sort()
        
        if not self.dump_files:
            raise ValueError(f"No .lime files found in {input_dir}")
        
        # Initialize pipeline once
        console.print(f"{Fore.CYAN}[] Initializing MemPersist pipeline...{Style.RESET_ALL}")
        self.pipeline = MemPersistPipeline()
        
        # Results storage
        self.results = []
        self.technique_counts = {}
        self.total_time = 0
    
    def analyze_single(self, dump_path: Path, index: int, total: int) -> Dict:
        """Analyze a single memory dump.
        
        Args:
            dump_path: Path to memory dump
            index: Index in batch
            total: Total number of dumps
            
        Returns:
            Dict: Analysis result
        """
        start_time = time.time()
        
        try:
            result = self.pipeline.analyze(
                dump_path,
                use_llm=self.use_llm,
                model_name=self.model
            )
            
            analysis_time = time.time() - start_time
            result["analysis_time"] = analysis_time
            
            # Update technique counts
            if result.get("status") == "infected":
                technique = result.get("technique", "Unknown")
                self.technique_counts[technique] = self.technique_counts.get(technique, 0) + 1
            
            return {
                "index": index,
                "path": dump_path,
                "success": True,
                "result": result,
                "time": analysis_time
            }
            
        except Exception as e:
            logger.error(f"Error analyzing {dump_path.name}: {e}")
            logger.debug(traceback.format_exc())
            
            return {
                "index": index,
                "path": dump_path,
                "success": False,
                "error": str(e),
                "time": time.time() - start_time
            }
    
    def analyze_batch(self, max_workers: int = 1) -> List[Dict]:
        """Analyze all memory dumps in parallel.
        
        Args:
            max_workers: Maximum number of parallel workers
            
        Returns:
            List[Dict]: Analysis results
        """
        console.print(f"\n{Fore.CYAN}Analyzing {len(self.dump_files)} memory dumps...{Style.RESET_ALL}")
        
        results = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console
        ) as progress:
            task = progress.add_task(
                "[cyan]Processing dumps...", 
                total=len(self.dump_files)
            )
            
            # Use ThreadPoolExecutor for parallel processing
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                future_to_file = {
                    executor.submit(self.analyze_single, dump_file, i, len(self.dump_files)): dump_file
                    for i, dump_file in enumerate(self.dump_files, 1)
                }
                
                # Process completed futures
                for future in as_completed(future_to_file):
                    result = future.result()
                    results.append(result)
                    progress.update(task, advance=1)
                    
                    # Update live display
                    self._print_live_status(results, len(self.dump_files))
        
        # Sort by index
        results.sort(key=lambda x: x["index"])
        self.results = [r["result"] if r["success"] else None for r in results]
        
        return results
    
    def _print_live_status(self, results: List[Dict], total: int):
        """Print live status of batch analysis.
        
        Args:
            results: Current results
            total: Total number of dumps
        """
        console.clear()
        console.print(f"{Fore.CYAN}MemPersist Batch Analysis{Style.RESET_ALL}")
        console.print("━" * 50)
        
        completed = len(results)
        infected = sum(1 for r in results if r["success"] and r["result"].get("status") == "infected")
        clean = sum(1 for r in results if r["success"] and r["result"].get("status") == "clean")
        failed = sum(1 for r in results if not r["success"])
        
        console.print(f"Progress: {completed}/{total} ({completed/total*100:.1f}%)")
        console.print(f"Infected: {infected} | Clean: {clean} | Failed: {failed}")
        
        # Show last few results
        console.print("\n" + "━" * 50)
        for result in results[-5:]:
            if result["success"]:
                status_color = Fore.RED if result["result"]["status"] == "infected" else Fore.GREEN
                status = "INFECTED" if result["result"]["status"] == "infected" else "CLEAN"
                
                technique = result["result"].get("technique", "")
                if technique and result["result"]["status"] == "infected":
                    technique_str = f" ← {technique[:20]}"
                else:
                    technique_str = ""
                
                console.print(
                    f"[{result['index']}/{total}] {result['path'].name[:30]} ... "
                    f"[{status_color}{status}{Style.RESET_ALL}] "
                    f"({result['result']['confidence']:.1f}%)  "
                    f"[{result['time']:.1f}s]{technique_str}"
                )
            else:
                console.print(
                    f"[{result['index']}/{total}] {result['path'].name[:30]} ... "
                    f"[{Fore.RED}FAILED{Style.RESET_ALL}] {result.get('error', 'Unknown error')}"
                )
        
        console.print("━" * 50)
    
    def generate_summary(self) -> Dict:
        """Generate batch summary statistics.
        
        Returns:
            Dict: Summary statistics
        """
        total = len(self.results)
        successful = [r for r in self.results if r is not None]
        
        infected = [r for r in successful if r.get("status") == "infected"]
        clean = [r for r in successful if r.get("status") == "clean"]
        
        # Confidence levels
        high_confidence = [r for r in infected if r.get("confidence", 0) > 90]
        medium_confidence = [r for r in infected if 70 <= r.get("confidence", 0) <= 90]
        low_confidence = [r for r in infected if r.get("confidence", 0) < 70]
        
        # Calculate average time
        avg_time = sum(r.get("analysis_time_seconds", 0) for r in successful) / len(successful) if successful else 0
        
        summary = {
            "timestamp": datetime.now().isoformat(),
            "input_directory": str(self.input_dir),
            "total_dumps": total,
            "successful": len(successful),
            "failed": total - len(successful),
            "infected_count": len(infected),
            "clean_count": len(clean),
            "infection_rate": len(infected) / len(successful) * 100 if successful else 0,
            "technique_breakdown": self.technique_counts,
            "confidence_breakdown": {
                "high": len(high_confidence),
                "medium": len(medium_confidence),
                "low": len(low_confidence)
            },
            "average_time_seconds": avg_time,
            "total_time_seconds": sum(r.get("analysis_time_seconds", 0) for r in successful),
            "model_used": self.model
        }
        
        return summary
    
    def print_summary(self, summary: Dict):
        """Print batch summary in formatted table.
        
        Args:
            summary: Summary statistics
        """
        console.print("\n" + "━" * 50)
        console.print(f"{Fore.CYAN}BATCH SUMMARY{Style.RESET_ALL}")
        console.print("━" * 50)
        
        # Main statistics
        table = Table(show_header=False, box=None)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        
        table.add_row("Total Analyzed:", str(summary["total_dumps"]))
        table.add_row("Successful:", str(summary["successful"]))
        table.add_row("Failed:", str(summary["failed"]))
        table.add_row("")
        table.add_row(f"{Fore.GREEN}Clean:{Style.RESET_ALL}", str(summary["clean_count"]))
        table.add_row(f"{Fore.RED}Infected:{Style.RESET_ALL}", str(summary["infected_count"]))
        table.add_row("Infection Rate:", f"{summary['infection_rate']:.1f}%")
        
        console.print(table)
        
        # Technique breakdown
        if self.technique_counts:
            console.print("\n" + "━" * 50)
            console.print(f"{Fore.CYAN}Technique Breakdown:{Style.RESET_ALL}")
            
            tech_table = Table(show_header=False, box=None)
            tech_table.add_column("Technique", style="yellow")
            tech_table.add_column("Count", justify="right")
            
            for technique, count in sorted(self.technique_counts.items(), key=lambda x: x[1], reverse=True):
                tech_table.add_row(f"  {technique}:", str(count))
            
            console.print(tech_table)
        
        # Confidence breakdown
        console.print("\n" + "━" * 50)
        console.print(f"{Fore.CYAN}Confidence Levels:{Style.RESET_ALL}")
        
        conf_table = Table(show_header=False, box=None)
        conf_table.add_column("Level", style="magenta")
        conf_table.add_column("Count", justify="right")
        
        conf_table.add_row("  High (>90%):", str(summary["confidence_breakdown"]["high"]))
        conf_table.add_row("  Medium (70-90%):", str(summary["confidence_breakdown"]["medium"]))
        conf_table.add_row("  Low (<70%):", str(summary["confidence_breakdown"]["low"]))
        
        console.print(conf_table)
        
        # Performance
        console.print("\n" + "━" * 50)
        console.print(f"{Fore.CYAN}Performance:{Style.RESET_ALL}")
        console.print(f"  Average time per dump: {summary['average_time_seconds']:.1f} seconds")
        console.print(f"  Total time: {summary['total_time_seconds']:.1f} seconds")
    
    def save_report(self, summary: Dict, results: List[Dict], output_path: Optional[Path] = None) -> Path:
        """Save batch analysis report.
        
        Args:
            summary: Summary statistics
            results: All analysis results
            output_path: Optional custom output path
            
        Returns:
            Path: Path to saved report
        """
        # Create reports directory
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        
        if output_path:
            report_path = Path(output_path)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = reports_dir / f"batch_{timestamp}.json"
        
        # Ensure directory exists
        report_path.parent.mkdir(exist_ok=True)
        
        # Combine data
        report = {
            "summary": summary,
            "results": [r for r in results if r is not None]
        }
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        return report_path


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="MemPersist Batch Analysis - Analyze multiple memory dumps",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--input-dir", "-i",
        type=str,
        required=True,
        help="Directory containing .lime files"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="xgboost",
        choices=[
            "logistic_regression", "random_forest", "xgboost",
            "svm", "neural_network"
        ],
        help="Model to use for classification (default: xgboost)"
    )
    
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable Gemini AI summaries"
    )
    
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=1,
        choices=range(1, 4),
        help="Number of parallel workers (max: 3)"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output JSON report path"
    )
    
    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    try:
        args = parse_arguments()
        
        # Initialize batch analyzer
        analyzer = BatchAnalyzer(
            input_dir=Path(args.input_dir),
            model=args.model,
            use_llm=not args.no_llm
        )
        
        # Run batch analysis
        results = analyzer.analyze_batch(max_workers=args.workers)
        
        # Generate summary
        summary = analyzer.generate_summary()
        
        # Print summary
        analyzer.print_summary(summary)
        
        # Save report
        report_path = analyzer.save_report(summary, results, args.output)
        console.print(f"\n{Fore.CYAN}Report saved: {report_path}{Style.RESET_ALL}")
        
        # Determine exit code
        infected_count = summary["infected_count"]
        if infected_count > 0:
            console.print(f"\n{Fore.RED}❌ Found {infected_count} infected systems{Style.RESET_ALL}")
            return 1
        else:
            console.print(f"\n{Fore.GREEN}✅ All systems clean{Style.RESET_ALL}")
            return 0
            
    except KeyboardInterrupt:
        console.print(f"\n{Fore.YELLOW}Interrupted by user{Style.RESET_ALL}")
        return 130
    except Exception as e:
        console.print(f"{Fore.RED}Error: {e}{Style.RESET_ALL}")
        logger.debug(traceback.format_exc())
        return 2


if __name__ == "__main__":
    sys.exit(main())