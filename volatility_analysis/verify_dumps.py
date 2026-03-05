#!/usr/bin/env python3
"""Memory dump verification script for MemPersist project.

This script verifies the integrity of Linux memory dumps (.lime files)
by checking file properties and attempting to extract kernel banners
using Volatility 3.
"""

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import re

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
logger = logging.getLogger("mempersist.verify_dumps")

# Initialize Rich console
console = Console()


class DumpVerifier:
    """Verifies Linux memory dumps using Volatility 3."""
    
    # Regular expression pattern to extract kernel version from banner
    KERNEL_VERSION_PATTERN = re.compile(r'Linux version (\d+\.\d+\.\d+[-\w.]*)')
    
    # Minimum and maximum reasonable dump sizes in bytes
    MIN_DUMP_SIZE = 1 * 1024 * 1024 * 1024  # 1 GB
    MAX_DUMP_SIZE = 32 * 1024 * 1024 * 1024  # 32 GB
    
    # Volatility command timeout in seconds
    VOLATILITY_TIMEOUT = 120
    
    def __init__(self, directory: Path):
        """Initialize the dump verifier.
        
        Args:
            directory: Path to directory containing .lime files
        """
        self.directory = Path(directory)
        if not self.directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        self.results: List[Dict] = []
        self.metadata_dir = Path("data/metadata")
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
    
    def find_lime_files(self) -> List[Path]:
        """Recursively find all .lime files in the directory.
        
        Returns:
            List[Path]: List of paths to .lime files
        """
        lime_files = list(self.directory.rglob("*.lime"))
        logger.info(f"Found {len(lime_files)} .lime files in {self.directory}")
        return lime_files
    
    def get_file_size_gb(self, file_path: Path) -> float:
        """Get file size in gigabytes.
        
        Args:
            file_path: Path to the file
            
        Returns:
            float: File size in GB
        """
        size_bytes = file_path.stat().st_size
        return size_bytes / (1024 * 1024 * 1024)
    
    def check_file_size(self, file_path: Path) -> Tuple[bool, str]:
        """Check if file size is within reasonable limits.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Tuple[bool, str]: (is_valid, message)
        """
        size_bytes = file_path.stat().st_size
        
        if size_bytes == 0:
            return False, "File is empty"
        
        if size_bytes < self.MIN_DUMP_SIZE:
            return False, f"File too small: {self.get_file_size_gb(file_path):.2f} GB (< 1 GB)"
        
        if size_bytes > self.MAX_DUMP_SIZE:
            return False, f"File too large: {self.get_file_size_gb(file_path):.2f} GB (> 32 GB)"
        
        return True, f"Size OK: {self.get_file_size_gb(file_path):.2f} GB"
    
    def extract_kernel_banner(self, file_path: Path) -> Tuple[bool, Optional[str]]:
        """Extract kernel banner using Volatility linux.banners.Banners plugin.
        
        Args:
            file_path: Path to the memory dump file
            
        Returns:
            Tuple[bool, Optional[str]]: (success, kernel_version)
        """
        try:
            # Run Volatility command
            cmd = ["vol", "-f", str(file_path), "linux.banners.Banners"]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.VOLATILITY_TIMEOUT,
                check=False
            )
            
            # Check if command executed successfully
            if result.returncode != 0:
                logger.debug(f"Volatility command failed for {file_path.name}: {result.stderr[:200]}")
                return False, None
            
            # Search for kernel version in output
            output = result.stdout
            for line in output.splitlines():
                match = self.KERNEL_VERSION_PATTERN.search(line)
                if match:
                    kernel_version = match.group(1)
                    return True, kernel_version
            
            # Check for alternative banner patterns
            if "Linux version" in output or "banner" in output.lower():
                # Found some banner but couldn't extract version
                return True, "Unknown (banner found)"
            
            return False, None
            
        except subprocess.TimeoutExpired:
            logger.warning(f"Volatility timeout for {file_path.name}")
            return False, None
        except subprocess.SubprocessError as e:
            logger.error(f"Subprocess error for {file_path.name}: {e}")
            return False, None
        except Exception as e:
            logger.error(f"Unexpected error for {file_path.name}: {e}")
            return False, None
    
    def verify_dump(self, file_path: Path) -> Dict:
        """Verify a single memory dump.
        
        Args:
            file_path: Path to the memory dump file
            
        Returns:
            Dict: Verification results
        """
        result = {
            "filename": file_path.name,
            "path": str(file_path),
            "size_gb": self.get_file_size_gb(file_path),
            "status": "UNKNOWN",
            "kernel_version": None,
            "error": None,
            "timestamp": datetime.now().isoformat()
        }
        
        # Check if file exists
        if not file_path.exists():
            result["status"] = "MISSING"
            result["error"] = "File does not exist"
            return result
        
        # Check file size
        size_valid, size_msg = self.check_file_size(file_path)
        if not size_valid:
            result["status"] = "INVALID_SIZE"
            result["error"] = size_msg
            return result
        
        # Try to extract kernel banner
        banner_found, kernel_version = self.extract_kernel_banner(file_path)
        
        if banner_found:
            result["status"] = "VALID"
            result["kernel_version"] = kernel_version
        else:
            result["status"] = "CORRUPTED"
            result["error"] = "Could not extract kernel banner"
        
        return result
    
    def verify_all(self) -> List[Dict]:
        """Verify all memory dumps in the directory.
        
        Returns:
            List[Dict]: List of verification results
        """
        lime_files = self.find_lime_files()
        
        if not lime_files:
            logger.warning(f"No .lime files found in {self.directory}")
            return []
        
        # Progress bar for verification
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console
        ) as progress:
            task = progress.add_task(
                "[cyan]Verifying memory dumps...", 
                total=len(lime_files)
            )
            
            for file_path in lime_files:
                logger.debug(f"Verifying {file_path.name}...")
                result = self.verify_dump(file_path)
                self.results.append(result)
                progress.update(task, advance=1)
        
        return self.results
    
    def save_results(self) -> Path:
        """Save verification results to JSON file.
        
        Returns:
            Path: Path to the saved JSON file
        """
        output_file = self.metadata_dir / "dump_verification.json"
        
        # Prepare data for JSON
        json_data = {
            "timestamp": datetime.now().isoformat(),
            "directory": str(self.directory),
            "total_dumps": len(self.results),
            "valid_count": sum(1 for r in self.results if r["status"] == "VALID"),
            "corrupted_count": sum(1 for r in self.results if r["status"] == "CORRUPTED"),
            "results": self.results
        }
        
        with open(output_file, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        logger.info(f"Results saved to {output_file}")
        return output_file
    
    def display_results(self) -> None:
        """Display verification results in a formatted table."""
        if not self.results:
            console.print("[yellow]No results to display[/yellow]")
            return
        
        # Create table
        table = Table(title="Memory Dump Verification Results")
        table.add_column("Filename", style="cyan", no_wrap=True)
        table.add_column("Size (GB)", justify="right", style="magenta")
        table.add_column("Status", justify="center")
        table.add_column("Kernel Version", style="green")
        table.add_column("Error", style="red")
        
        # Add rows
        for result in self.results:
            # Color code status
            if result["status"] == "VALID":
                status = f"[green]{result['status']}[/green]"
            elif result["status"] == "CORRUPTED":
                status = f"[red]{result['status']}[/red]"
            else:
                status = f"[yellow]{result['status']}[/yellow]"
            
            kernel_version = result["kernel_version"] or "N/A"
            error = result["error"] or ""
            
            table.add_row(
                result["filename"],
                f"{result['size_gb']:.2f}",
                status,
                kernel_version,
                error
            )
        
        console.print(table)
    
    def print_summary(self) -> None:
        """Print summary statistics."""
        total = len(self.results)
        valid = sum(1 for r in self.results if r["status"] == "VALID")
        corrupted = sum(1 for r in self.results if r["status"] == "CORRUPTED")
        other = total - valid - corrupted
        
        console.print("\n[bold]Summary:[/bold]")
        console.print(f"  Total dumps: {total}")
        console.print(f"  [green]Valid: {valid}[/green]")
        console.print(f"  [red]Corrupted: {corrupted}[/red]")
        if other > 0:
            console.print(f"  [yellow]Other issues: {other}[/yellow]")
    
    def get_exit_code(self) -> int:
        """Determine exit code based on verification results.
        
        Returns:
            int: 0 if no corrupted dumps, 1 if any corrupted dumps found
        """
        corrupted = sum(1 for r in self.results if r["status"] == "CORRUPTED")
        return 1 if corrupted > 0 else 0


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Verify Linux memory dumps (.lime files) using Volatility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  verify_dumps.py /path/to/memory/dumps
  verify_dumps.py data/raw_memory/clean_baseline --verbose
        """
    )
    
    parser.add_argument(
        "directory",
        type=str,
        help="Directory containing .lime files to verify"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout in seconds for Volatility commands (default: 120)"
    )
    
    return parser.parse_args()


def main() -> int:
    """Main entry point.
    
    Returns:
        int: Exit code (0 for success, 1 for corrupted dumps, 2 for errors)
    """
    args = parse_arguments()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize verifier
        verifier = DumpVerifier(Path(args.directory))
        verifier.VOLATILITY_TIMEOUT = args.timeout
        
        # Run verification
        console.print(f"[bold cyan]Verifying memory dumps in: {args.directory}[/bold cyan]")
        results = verifier.verify_all()
        
        if not results:
            console.print("[yellow]No .lime files found to verify[/yellow]")
            return 0
        
        # Display results
        verifier.display_results()
        verifier.print_summary()
        
        # Save results
        verifier.save_results()
        
        # Return exit code
        exit_code = verifier.get_exit_code()
        if exit_code == 1:
            console.print("\n[red]❌ Verification failed: Corrupted dumps detected[/red]")
        else:
            console.print("\n[green]✅ All dumps verified successfully[/green]")
        
        return exit_code
        
    except FileNotFoundError as e:
        console.print(f"[red]Error: {e}[/red]")
        return 2
    except KeyboardInterrupt:
        console.print("\n[yellow]Verification interrupted by user[/yellow]")
        return 130
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        logger.exception("Unexpected error")
        return 2


if __name__ == "__main__":
    sys.exit(main())