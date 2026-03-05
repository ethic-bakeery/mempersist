#!/usr/bin/env python3
"""MemPersist v1.0 - Linux Memory Persistence Detector

Main CLI entry point for the MemPersist memory forensics ML system.
Powered by Machine Learning + Gemini AI.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Any
import traceback

from colorama import init, Fore, Style
import rich
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn,
    TaskProgressColumn, TimeRemainingColumn
)
from rich.layout import Layout
from rich.live import Live
from rich.text import Text

# Initialize colorama for cross-platform colors
init(autoreset=True)

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("mempersist")

# Import project modules
try:
    from inference.pipeline import MemPersistPipeline
    from config import MODELS_DIR, VOLATILITY_PLUGINS
except ImportError as e:
    print(f"{Fore.RED}Error importing project modules: {e}{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}Make sure you're running from the project root.{Style.RESET_ALL}")
    sys.exit(2)

# Initialize Rich console
console = Console()

# Version
VERSION = "1.0"


def print_banner():
    """Print ASCII art banner with version info."""
    banner = f"""
{Fore.CYAN}╔══════════════════════════════════════════════════════╗
║                                                      ║
║   {Fore.WHITE}███╗   ███╗███████╗███╗   ███╗██████╗ ███████╗{Fore.CYAN}   ║
║   {Fore.WHITE}████╗ ████║██╔════╝████╗ ████║██╔══██╗██╔════╝{Fore.CYAN}   ║
║   {Fore.WHITE}██╔████╔██║█████╗  ██╔████╔██║██████╔╝███████╗{Fore.CYAN}   ║
║   {Fore.WHITE}██║╚██╔╝██║██╔══╝  ██║╚██╔╝██║██╔══██╗╚════██║{Fore.CYAN}   ║
║   {Fore.WHITE}██║ ╚═╝ ██║███████╗██║ ╚═╝ ██║██║  ██║███████║{Fore.CYAN}   ║
║   {Fore.WHITE}╚═╝     ╚═╝╚══════╝╚═╝     ╚═╝╚═╝  ╚═╝╚══════╝{Fore.CYAN}   ║
║                                                      ║
║              {Fore.GREEN}MemPersist v{VERSION}{Fore.CYAN}                      ║
║        {Fore.YELLOW}Linux Memory Persistence Detector{Fore.CYAN}              ║
║        {Fore.MAGENTA}Powered by ML + Gemini AI{Fore.CYAN}                     ║
╚══════════════════════════════════════════════════════╝{Style.RESET_ALL}
"""
    console.print(banner)


def print_infected(result: Dict):
    """Print formatted infected result.
    
    Args:
        result: Analysis result dictionary
    """
    # Main result panel
    panel_content = f"""
{Fore.RED}[+] Persistence Detected!{Style.RESET_ALL}
────────────────────────────────────────────────────────
{Fore.CYAN}Technique:{Style.RESET_ALL}      {result.get('technique', 'Unknown')}
{Fore.CYAN}MITRE ATT&CK:{Style.RESET_ALL}   {result.get('mitre_id', 'N/A')}
{Fore.CYAN}Confidence:{Style.RESET_ALL}     {result.get('confidence', 0):.1f}%
{Fore.CYAN}Executable:{Style.RESET_ALL}     {result.get('executable', 'N/A')}
{Fore.CYAN}Model Used:{Style.RESET_ALL}     {result.get('model_used', 'N/A')}

{Fore.YELLOW}Description:{Style.RESET_ALL}    {result.get('description', 'N/A')}

{Fore.GREEN}Recommendation:{Style.RESET_ALL} {result.get('recommendation', 'N/A')}
"""
    
    console.print(Panel(panel_content, title="ANALYSIS RESULT", border_style="red", width=80))
    
    # Feature table
    if result.get('top_features'):
        print_feature_table(result['top_features'])
    
    # AI Summary
    if result.get('ai_summary'):
        print_ai_summary(result['ai_summary'])


def print_clean(result: Dict):
    """Print formatted clean result.
    
    Args:
        result: Analysis result dictionary
    """
    panel_content = f"""
{Fore.GREEN}[✓] System Appears Clean{Style.RESET_ALL}
────────────────────────────────────────────────────────
{Fore.CYAN}Confidence:{Style.RESET_ALL}    {result.get('confidence', 0):.1f}% Clean
{Fore.CYAN}Model Used:{Style.RESET_ALL}    {result.get('model_used', 'N/A')}
{Fore.CYAN}Scan Duration:{Style.RESET_ALL} {result.get('analysis_time_seconds', 0):.1f} seconds
"""
    
    console.print(Panel(panel_content, title="ANALYSIS RESULT", border_style="green", width=80))


def print_feature_table(features: List[Dict]):
    """Print rich table of top features.
    
    Args:
        features: List of feature dictionaries
    """
    table = Table(title="Top Memory Artifacts", width=80)
    table.add_column("Feature", style="cyan")
    table.add_column("Value", justify="right")
    table.add_column("Impact", justify="center")
    
    for feat in features[:5]:  # Top 5
        name = feat.get('name', 'Unknown')
        value = feat.get('value', 0)
        shap = feat.get('shap', 0)
        
        # Determine impact direction and color
        if shap > 0:
            impact = f"{Fore.RED}HIGH ▲{Style.RESET_ALL}"
        elif shap < 0:
            impact = f"{Fore.GREEN}LOW ▼{Style.RESET_ALL}"
        else:
            impact = f"{Fore.YELLOW}MED  ●{Style.RESET_ALL}"
        
        table.add_row(name[:30] + ("..." if len(name) > 30 else ""), str(value), impact)
    
    console.print(table)


def print_ai_summary(summary: str):
    """Print formatted AI summary.
    
    Args:
        summary: AI-generated summary text
    """
    panel_content = f"{Fore.MAGENTA}AI:{Style.RESET_ALL} {summary}"
    console.print(Panel(panel_content, title="AI SUMMARY", border_style="magenta", width=80))


def print_all_models_comparison(results: Dict[str, Dict]):
    """Print comparison table of all models.
    
    Args:
        results: Dictionary mapping model names to their results
    """
    table = Table(title="All Models Comparison", width=100)
    table.add_column("Model", style="cyan")
    table.add_column("Prediction", justify="center")
    table.add_column("Confidence", justify="right")
    table.add_column("Technique", style="yellow")
    table.add_column("Time (s)", justify="right")
    
    for model_name, result in results.items():
        # Color prediction
        if result['prediction'] == 1:
            pred = f"{Fore.RED}INFECTED{Style.RESET_ALL}"
        else:
            pred = f"{Fore.GREEN}CLEAN{Style.RESET_ALL}"
        
        table.add_row(
            model_name,
            pred,
            f"{result['confidence']:.1f}%",
            result.get('technique', 'N/A')[:20],
            f"{result.get('analysis_time_seconds', 0):.1f}"
        )
    
    console.print(table)


def save_report(result: Dict, output_path: Optional[Path] = None) -> Path:
    """Save analysis result to JSON report.
    
    Args:
        result: Analysis result dictionary
        output_path: Optional custom output path
        
    Returns:
        Path: Path to saved report
    """
    # Create reports directory if it doesn't exist
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    
    if output_path:
        report_path = Path(output_path)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = reports_dir / f"analysis_{timestamp}.json"
    
    # Ensure directory exists
    report_path.parent.mkdir(exist_ok=True)
    
    with open(report_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    
    return report_path


def parse_arguments():
    """Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="MemPersist - Linux Memory Persistence Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
{Fore.CYAN}Examples:{Style.RESET_ALL}
  {Fore.GREEN}python mempersist.py --dump /path/to/memory.lime{Style.RESET_ALL}
  {Fore.GREEN}python mempersist.py -d sample.lime --model xgboost --output result.json{Style.RESET_ALL}
  {Fore.GREEN}python mempersist.py -d sample.lime --no-llm --verbose{Style.RESET_ALL}
  {Fore.GREEN}python mempersist.py -d sample.lime --all-models{Style.RESET_ALL}
        """
    )
    
    parser.add_argument(
        "--dump", "-d",
        type=str,
        required=True,
        help="Path to .lime memory dump file"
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
        help="Disable Gemini AI summary generation"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output JSON report path"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed feature values"
    )
    
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Run all models and show comparison"
    )
    
    return parser.parse_args()


def check_prerequisites():
    """Check if all prerequisites are met.
    
    Returns:
        bool: True if all prerequisites are met
    """
    # Check if models exist
    model_files = list(MODELS_DIR.glob("*.pkl"))
    if len(model_files) < 2:  # At least some models exist
        console.print(f"{Fore.RED}Error: Trained models not found.{Style.RESET_ALL}")
        console.print(f"{Fore.YELLOW}Run 'python -m training.train_models' first.{Style.RESET_ALL}")
        return False
    
    # Check for scaler
    if not (MODELS_DIR / "scaler.pkl").exists():
        console.print(f"{Fore.RED}Error: Scaler not found.{Style.RESET_ALL}")
        return False
    
    # Check API key if not disabled
    import os
    from dotenv import load_dotenv
    load_dotenv()
    
    if not os.getenv("GEMINI_API_KEY"):
        console.print(f"{Fore.YELLOW}Warning: GEMINI_API_KEY not set in .env file.{Style.RESET_ALL}")
        console.print(f"{Fore.YELLOW}LLM summaries will be disabled.{Style.RESET_ALL}")
    
    return True


def main() -> int:
    """Main entry point.
    
    Returns:
        int: Exit code
    """
    try:
        # Print banner
        print_banner()
        
        # Parse arguments
        args = parse_arguments()
        
        # Check dump file
        dump_path = Path(args.dump)
        if not dump_path.exists():
            console.print(f"{Fore.RED}Error: Dump file not found: {dump_path}{Style.RESET_ALL}")
            return 3
        
        # Check prerequisites
        if not check_prerequisites():
            return 2
        
        # Initialize pipeline
        console.print(f"{Fore.CYAN}[] Loading models and pipeline...{Style.RESET_ALL}")
        
        try:
            pipeline = MemPersistPipeline()
        except Exception as e:
            console.print(f"{Fore.RED}Error initializing pipeline: {e}{Style.RESET_ALL}")
            logger.debug(traceback.format_exc())
            return 2
        
        # Single model analysis
        if not args.all_models:
            console.print(f"{Fore.CYAN}[] Analyzing memory dump: {dump_path.name}{Style.RESET_ALL}")
            
            # Run analysis
            result = pipeline.analyze(
                dump_path,
                use_llm=not args.no_llm,
                model_name=args.model
            )
            
            # Check for errors
            if "error" in result:
                console.print(f"{Fore.RED}Analysis error: {result['error']}{Style.RESET_ALL}")
                return 2
            
            # Print result
            if result["status"] == "infected":
                print_infected(result)
                exit_code = 1
            else:
                print_clean(result)
                exit_code = 0
            
            # Save report
            report_path = save_report(result, args.output)
            console.print(f"\n{Fore.CYAN}Report saved: {report_path}{Style.RESET_ALL}")
            console.print(f"{Fore.CYAN}Analysis completed in {result['analysis_time_seconds']:.1f} seconds{Style.RESET_ALL}")
            
            return exit_code
        
        # Run all models comparison
        else:
            console.print(f"{Fore.CYAN}[] Running all models for comparison...{Style.RESET_ALL}")
            
            model_names = [
                "logistic_regression", "random_forest", "xgboost",
                "svm", "neural_network"
            ]
            
            results = {}
            
            for model_name in model_names:
                console.print(f"{Fore.CYAN}[] Running {model_name}...{Style.RESET_ALL}")
                
                try:
                    result = pipeline.analyze(
                        dump_path,
                        use_llm=False,  # No LLM for comparison
                        model_name=model_name
                    )
                    results[model_name] = result
                except Exception as e:
                    console.print(f"{Fore.RED}Error with {model_name}: {e}{Style.RESET_ALL}")
                    results[model_name] = {
                        "prediction": -1,
                        "confidence": 0,
                        "technique": "Error",
                        "analysis_time_seconds": 0
                    }
            
            # Print comparison table
            print_all_models_comparison(results)
            
            # Save combined report
            combined_result = {
                "timestamp": datetime.now().isoformat(),
                "dump_path": str(dump_path),
                "all_models": results
            }
            report_path = save_report(combined_result, args.output)
            console.print(f"\n{Fore.CYAN}Comparison report saved: {report_path}{Style.RESET_ALL}")
            
            return 0
            
    except KeyboardInterrupt:
        console.print(f"\n{Fore.YELLOW}Interrupted by user{Style.RESET_ALL}")
        return 130
    except Exception as e:
        console.print(f"{Fore.RED}Unexpected error: {e}{Style.RESET_ALL}")
        logger.debug(traceback.format_exc())
        return 2


if __name__ == "__main__":
    sys.exit(main())#!/usr/bin/env python3
"""MemPersist v1.0 - Linux Memory Persistence Detector

Main CLI entry point for the MemPersist memory forensics ML system.
Powered by Machine Learning + Gemini AI.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Any
import traceback

from colorama import init, Fore, Style
import rich
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn,
    TaskProgressColumn, TimeRemainingColumn
)
from rich.layout import Layout
from rich.live import Live
from rich.text import Text

# Initialize colorama for cross-platform colors
init(autoreset=True)

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("mempersist")

# Import project modules
try:
    from inference.pipeline import MemPersistPipeline
    from config import MODELS_DIR, VOLATILITY_PLUGINS
except ImportError as e:
    print(f"{Fore.RED}Error importing project modules: {e}{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}Make sure you're running from the project root.{Style.RESET_ALL}")
    sys.exit(2)

# Initialize Rich console
console = Console()

# Version
VERSION = "1.0"


def print_banner():
    """Print ASCII art banner with version info."""
    banner = f"""
{Fore.CYAN}╔══════════════════════════════════════════════════════╗
║                                                      ║
║   {Fore.WHITE}███╗   ███╗███████╗███╗   ███╗██████╗ ███████╗{Fore.CYAN}   ║
║   {Fore.WHITE}████╗ ████║██╔════╝████╗ ████║██╔══██╗██╔════╝{Fore.CYAN}   ║
║   {Fore.WHITE}██╔████╔██║█████╗  ██╔████╔██║██████╔╝███████╗{Fore.CYAN}   ║
║   {Fore.WHITE}██║╚██╔╝██║██╔══╝  ██║╚██╔╝██║██╔══██╗╚════██║{Fore.CYAN}   ║
║   {Fore.WHITE}██║ ╚═╝ ██║███████╗██║ ╚═╝ ██║██║  ██║███████║{Fore.CYAN}   ║
║   {Fore.WHITE}╚═╝     ╚═╝╚══════╝╚═╝     ╚═╝╚═╝  ╚═╝╚══════╝{Fore.CYAN}   ║
║                                                      ║
║              {Fore.GREEN}MemPersist v{VERSION}{Fore.CYAN}                      ║
║        {Fore.YELLOW}Linux Memory Persistence Detector{Fore.CYAN}              ║
║        {Fore.MAGENTA}Powered by ML + Gemini AI{Fore.CYAN}                     ║
╚══════════════════════════════════════════════════════╝{Style.RESET_ALL}
"""
    console.print(banner)


def print_infected(result: Dict):
    """Print formatted infected result.
    
    Args:
        result: Analysis result dictionary
    """
    # Main result panel
    panel_content = f"""
{Fore.RED}[+] Persistence Detected!{Style.RESET_ALL}
────────────────────────────────────────────────────────
{Fore.CYAN}Technique:{Style.RESET_ALL}      {result.get('technique', 'Unknown')}
{Fore.CYAN}MITRE ATT&CK:{Style.RESET_ALL}   {result.get('mitre_id', 'N/A')}
{Fore.CYAN}Confidence:{Style.RESET_ALL}     {result.get('confidence', 0):.1f}%
{Fore.CYAN}Executable:{Style.RESET_ALL}     {result.get('executable', 'N/A')}
{Fore.CYAN}Model Used:{Style.RESET_ALL}     {result.get('model_used', 'N/A')}

{Fore.YELLOW}Description:{Style.RESET_ALL}    {result.get('description', 'N/A')}

{Fore.GREEN}Recommendation:{Style.RESET_ALL} {result.get('recommendation', 'N/A')}
"""
    
    console.print(Panel(panel_content, title="ANALYSIS RESULT", border_style="red", width=80))
    
    # Feature table
    if result.get('top_features'):
        print_feature_table(result['top_features'])
    
    # AI Summary
    if result.get('ai_summary'):
        print_ai_summary(result['ai_summary'])


def print_clean(result: Dict):
    """Print formatted clean result.
    
    Args:
        result: Analysis result dictionary
    """
    panel_content = f"""
{Fore.GREEN}[✓] System Appears Clean{Style.RESET_ALL}
────────────────────────────────────────────────────────
{Fore.CYAN}Confidence:{Style.RESET_ALL}    {result.get('confidence', 0):.1f}% Clean
{Fore.CYAN}Model Used:{Style.RESET_ALL}    {result.get('model_used', 'N/A')}
{Fore.CYAN}Scan Duration:{Style.RESET_ALL} {result.get('analysis_time_seconds', 0):.1f} seconds
"""
    
    console.print(Panel(panel_content, title="ANALYSIS RESULT", border_style="green", width=80))


def print_feature_table(features: List[Dict]):
    """Print rich table of top features.
    
    Args:
        features: List of feature dictionaries
    """
    table = Table(title="Top Memory Artifacts", width=80)
    table.add_column("Feature", style="cyan")
    table.add_column("Value", justify="right")
    table.add_column("Impact", justify="center")
    
    for feat in features[:5]:  # Top 5
        name = feat.get('name', 'Unknown')
        value = feat.get('value', 0)
        shap = feat.get('shap', 0)
        
        # Determine impact direction and color
        if shap > 0:
            impact = f"{Fore.RED}HIGH ▲{Style.RESET_ALL}"
        elif shap < 0:
            impact = f"{Fore.GREEN}LOW ▼{Style.RESET_ALL}"
        else:
            impact = f"{Fore.YELLOW}MED  ●{Style.RESET_ALL}"
        
        table.add_row(name[:30] + ("..." if len(name) > 30 else ""), str(value), impact)
    
    console.print(table)


def print_ai_summary(summary: str):
    """Print formatted AI summary.
    
    Args:
        summary: AI-generated summary text
    """
    panel_content = f"{Fore.MAGENTA}AI:{Style.RESET_ALL} {summary}"
    console.print(Panel(panel_content, title="AI SUMMARY", border_style="magenta", width=80))


def print_all_models_comparison(results: Dict[str, Dict]):
    """Print comparison table of all models.
    
    Args:
        results: Dictionary mapping model names to their results
    """
    table = Table(title="All Models Comparison", width=100)
    table.add_column("Model", style="cyan")
    table.add_column("Prediction", justify="center")
    table.add_column("Confidence", justify="right")
    table.add_column("Technique", style="yellow")
    table.add_column("Time (s)", justify="right")
    
    for model_name, result in results.items():
        # Color prediction
        if result['prediction'] == 1:
            pred = f"{Fore.RED}INFECTED{Style.RESET_ALL}"
        else:
            pred = f"{Fore.GREEN}CLEAN{Style.RESET_ALL}"
        
        table.add_row(
            model_name,
            pred,
            f"{result['confidence']:.1f}%",
            result.get('technique', 'N/A')[:20],
            f"{result.get('analysis_time_seconds', 0):.1f}"
        )
    
    console.print(table)


def save_report(result: Dict, output_path: Optional[Path] = None) -> Path:
    """Save analysis result to JSON report.
    
    Args:
        result: Analysis result dictionary
        output_path: Optional custom output path
        
    Returns:
        Path: Path to saved report
    """
    # Create reports directory if it doesn't exist
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    
    if output_path:
        report_path = Path(output_path)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = reports_dir / f"analysis_{timestamp}.json"
    
    # Ensure directory exists
    report_path.parent.mkdir(exist_ok=True)
    
    with open(report_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    
    return report_path


def parse_arguments():
    """Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="MemPersist - Linux Memory Persistence Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
{Fore.CYAN}Examples:{Style.RESET_ALL}
  {Fore.GREEN}python mempersist.py --dump /path/to/memory.lime{Style.RESET_ALL}
  {Fore.GREEN}python mempersist.py -d sample.lime --model xgboost --output result.json{Style.RESET_ALL}
  {Fore.GREEN}python mempersist.py -d sample.lime --no-llm --verbose{Style.RESET_ALL}
  {Fore.GREEN}python mempersist.py -d sample.lime --all-models{Style.RESET_ALL}
        """
    )
    
    parser.add_argument(
        "--dump", "-d",
        type=str,
        required=True,
        help="Path to .lime memory dump file"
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
        help="Disable Gemini AI summary generation"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output JSON report path"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed feature values"
    )
    
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Run all models and show comparison"
    )
    
    return parser.parse_args()


def check_prerequisites():
    """Check if all prerequisites are met.
    
    Returns:
        bool: True if all prerequisites are met
    """
    # Check if models exist
    model_files = list(MODELS_DIR.glob("*.pkl"))
    if len(model_files) < 2:  # At least some models exist
        console.print(f"{Fore.RED}Error: Trained models not found.{Style.RESET_ALL}")
        console.print(f"{Fore.YELLOW}Run 'python -m training.train_models' first.{Style.RESET_ALL}")
        return False
    
    # Check for scaler
    if not (MODELS_DIR / "scaler.pkl").exists():
        console.print(f"{Fore.RED}Error: Scaler not found.{Style.RESET_ALL}")
        return False
    
    # Check API key if not disabled
    import os
    from dotenv import load_dotenv
    load_dotenv()
    
    if not os.getenv("GEMINI_API_KEY"):
        console.print(f"{Fore.YELLOW}Warning: GEMINI_API_KEY not set in .env file.{Style.RESET_ALL}")
        console.print(f"{Fore.YELLOW}LLM summaries will be disabled.{Style.RESET_ALL}")
    
    return True


def main() -> int:
    """Main entry point.
    
    Returns:
        int: Exit code
    """
    try:
        # Print banner
        print_banner()
        
        # Parse arguments
        args = parse_arguments()
        
        # Check dump file
        dump_path = Path(args.dump)
        if not dump_path.exists():
            console.print(f"{Fore.RED}Error: Dump file not found: {dump_path}{Style.RESET_ALL}")
            return 3
        
        # Check prerequisites
        if not check_prerequisites():
            return 2
        
        # Initialize pipeline
        console.print(f"{Fore.CYAN}[] Loading models and pipeline...{Style.RESET_ALL}")
        
        try:
            pipeline = MemPersistPipeline()
        except Exception as e:
            console.print(f"{Fore.RED}Error initializing pipeline: {e}{Style.RESET_ALL}")
            logger.debug(traceback.format_exc())
            return 2
        
        # Single model analysis
        if not args.all_models:
            console.print(f"{Fore.CYAN}[] Analyzing memory dump: {dump_path.name}{Style.RESET_ALL}")
            
            # Run analysis
            result = pipeline.analyze(
                dump_path,
                use_llm=not args.no_llm,
                model_name=args.model
            )
            
            # Check for errors
            if "error" in result:
                console.print(f"{Fore.RED}Analysis error: {result['error']}{Style.RESET_ALL}")
                return 2
            
            # Print result
            if result["status"] == "infected":
                print_infected(result)
                exit_code = 1
            else:
                print_clean(result)
                exit_code = 0
            
            # Save report
            report_path = save_report(result, args.output)
            console.print(f"\n{Fore.CYAN}Report saved: {report_path}{Style.RESET_ALL}")
            console.print(f"{Fore.CYAN}Analysis completed in {result['analysis_time_seconds']:.1f} seconds{Style.RESET_ALL}")
            
            return exit_code
        
        # Run all models comparison
        else:
            console.print(f"{Fore.CYAN}[] Running all models for comparison...{Style.RESET_ALL}")
            
            model_names = [
                "logistic_regression", "random_forest", "xgboost",
                "svm", "neural_network"
            ]
            
            results = {}
            
            for model_name in model_names:
                console.print(f"{Fore.CYAN}[] Running {model_name}...{Style.RESET_ALL}")
                
                try:
                    result = pipeline.analyze(
                        dump_path,
                        use_llm=False,  # No LLM for comparison
                        model_name=model_name
                    )
                    results[model_name] = result
                except Exception as e:
                    console.print(f"{Fore.RED}Error with {model_name}: {e}{Style.RESET_ALL}")
                    results[model_name] = {
                        "prediction": -1,
                        "confidence": 0,
                        "technique": "Error",
                        "analysis_time_seconds": 0
                    }
            
            # Print comparison table
            print_all_models_comparison(results)
            
            # Save combined report
            combined_result = {
                "timestamp": datetime.now().isoformat(),
                "dump_path": str(dump_path),
                "all_models": results
            }
            report_path = save_report(combined_result, args.output)
            console.print(f"\n{Fore.CYAN}Comparison report saved: {report_path}{Style.RESET_ALL}")
            
            return 0
            
    except KeyboardInterrupt:
        console.print(f"\n{Fore.YELLOW}Interrupted by user{Style.RESET_ALL}")
        return 130
    except Exception as e:
        console.print(f"{Fore.RED}Unexpected error: {e}{Style.RESET_ALL}")
        logger.debug(traceback.format_exc())
        return 2


if __name__ == "__main__":
    sys.exit(main())