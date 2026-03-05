#!/usr/bin/env python3
"""Volatility JSON output parser for MemPersist project.

This script parses all Volatility 3 JSON outputs into structured Python dictionaries
ready for feature extraction and analysis.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, TypedDict
from datetime import datetime
import traceback

from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('mempersist.parse_outputs')

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
try:
    from config import VOLATILITY_OUTPUT_DIR, METADATA_DIR
except ImportError as e:
    logger.error(f"Failed to import config: {e}")
    logger.error("Make sure config.py exists in the project root")
    sys.exit(1)


# =============================================================================
# Type Definitions
# =============================================================================

class ProcessInfo(TypedDict):
    """Process information from pslist plugin."""
    pid: int
    ppid: int
    name: str
    uid: Optional[int]
    gid: Optional[int]
    exe_path: Optional[str]
    create_time: Optional[str]
    exit_time: Optional[str]
    threads: List[Dict[str, Any]]


class ProcessTreeNode(TypedDict):
    """Process tree node from pstree plugin."""
    pid: int
    name: str
    children: List['ProcessTreeNode']


class ProcessAuxInfo(TypedDict):
    """Process auxiliary information from psaux plugin."""
    pid: int
    ppid: int
    name: str
    cmdline: str
    exe_path: Optional[str]
    cwd: Optional[str]


class NetworkConnection(TypedDict):
    """Network connection from netstat plugin."""
    pid: Optional[int]
    process_name: Optional[str]
    local_addr: str
    local_port: int
    remote_addr: str
    remote_port: int
    state: str
    protocol: str


class KernelModule(TypedDict):
    """Kernel module from lsmod plugin."""
    name: str
    size: int
    load_address: Optional[str]
    used_by: List[str]
    path: Optional[str]


class BashHistory(TypedDict):
    """Bash command history from bash plugin."""
    pid: int
    process_name: str
    command: str
    timestamp: Optional[str]


class FileAccess(TypedDict):
    """File access information from enumerate_files plugin."""
    pid: int
    process_name: str
    file_path: str
    access_mode: str


class Anomaly(TypedDict):
    """Anomaly detection from check_* plugins."""
    type: str
    description: str
    severity: str
    details: Dict[str, Any]


class ParsedVolatilityData(TypedDict):
    """Complete parsed volatility data for a sample."""
    sample_id: str
    processes: List[ProcessInfo]
    process_tree: Optional[ProcessTreeNode]
    process_aux: List[ProcessAuxInfo]
    network_connections: List[NetworkConnection]
    kernel_modules: List[KernelModule]
    bash_history: List[BashHistory]
    file_access: List[FileAccess]
    afinfo_anomalies: List[Anomaly]
    syscall_anomalies: List[Anomaly]
    parsing_errors: List[str]


# =============================================================================
# VolatilityParser Class
# =============================================================================

class VolatilityParser:
    """Parser for Volatility 3 JSON outputs."""
    
    def __init__(self):
        """Initialize the parser."""
        self.parsing_errors: List[str] = []
    
    def _load_json(self, json_path: Path) -> Optional[Any]:
        """Load JSON file with error handling.
        
        Args:
            json_path: Path to JSON file
            
        Returns:
            Optional[Any]: Parsed JSON data or None if error
        """
        if not json_path.exists():
            self.parsing_errors.append(f"File not found: {json_path}")
            return None
        
        if json_path.stat().st_size == 0:
            self.parsing_errors.append(f"Empty file: {json_path}")
            return None
        
        try:
            with open(json_path, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            self.parsing_errors.append(f"JSON decode error in {json_path.name}: {e}")
            logger.debug(f"JSON decode error in {json_path}: {e}")
            return None
        except Exception as e:
            self.parsing_errors.append(f"Error loading {json_path.name}: {e}")
            logger.debug(f"Error loading {json_path}: {e}")
            return None
    
    def parse_pslist(self, json_path: Path) -> List[ProcessInfo]:
        """Parse pslist plugin output.
        
        Args:
            json_path: Path to pslist JSON file
            
        Returns:
            List[ProcessInfo]: List of processes
        """
        data = self._load_json(json_path)
        if not data:
            return []
        
        processes = []
        
        # Handle different JSON structures
        if isinstance(data, dict):
            # Check if data is wrapped with metadata
            if 'data' in data:
                data = data['data']
            elif 'rows' in data:
                data = data['rows']
        
        if not isinstance(data, list):
            logger.warning(f"Unexpected JSON structure in {json_path.name}")
            return []
        
        for item in data:
            try:
                # Extract fields with proper defaults
                process = {
                    'pid': item.get('PID', item.get('pid', 0)),
                    'ppid': item.get('PPID', item.get('ppid', 0)),
                    'name': item.get('Name', item.get('name', 'unknown')),
                    'uid': item.get('UID', item.get('uid')),
                    'gid': item.get('GID', item.get('gid')),
                    'exe_path': item.get('Path', item.get('exe_path', item.get('path'))),
                    'create_time': item.get('Start', item.get('create_time')),
                    'exit_time': item.get('Exit', item.get('exit_time')),
                    'threads': item.get('Threads', item.get('threads', []))
                }
                
                # Convert to proper types
                if isinstance(process['pid'], str):
                    process['pid'] = int(process['pid']) if process['pid'].isdigit() else 0
                if isinstance(process['ppid'], str):
                    process['ppid'] = int(process['ppid']) if process['ppid'].isdigit() else 0
                
                processes.append(ProcessInfo(**process))
                
            except Exception as e:
                logger.debug(f"Error parsing process entry: {e}")
                continue
        
        logger.debug(f"Parsed {len(processes)} processes from {json_path.name}")
        return processes
    
    def parse_pstree(self, json_path: Path) -> Optional[ProcessTreeNode]:
        """Parse pstree plugin output.
        
        Args:
            json_path: Path to pstree JSON file
            
        Returns:
            Optional[ProcessTreeNode]: Root of process tree
        """
        data = self._load_json(json_path)
        if not data:
            return None
        
        # Handle different JSON structures
        if isinstance(data, dict):
            if 'data' in data:
                data = data['data']
        
        def build_tree(node_data: Dict) -> ProcessTreeNode:
            """Recursively build process tree node."""
            return {
                'pid': int(node_data.get('PID', node_data.get('pid', 0))),
                'name': node_data.get('Name', node_data.get('name', 'unknown')),
                'children': [
                    build_tree(child) for child in node_data.get('Children', node_data.get('children', []))
                ]
            }
        
        try:
            if isinstance(data, list) and data:
                # Multiple roots, create artificial root
                root = {
                    'pid': 0,
                    'name': 'root',
                    'children': [build_tree(node) for node in data if isinstance(node, dict)]
                }
                return ProcessTreeNode(**root)
            elif isinstance(data, dict):
                return build_tree(data)
        except Exception as e:
            logger.debug(f"Error building process tree: {e}")
            self.parsing_errors.append(f"Error parsing pstree: {e}")
        
        return None
    
    def parse_psaux(self, json_path: Path) -> List[ProcessAuxInfo]:
        """Parse psaux plugin output.
        
        Args:
            json_path: Path to psaux JSON file
            
        Returns:
            List[ProcessAuxInfo]: List of process auxiliary information
        """
        data = self._load_json(json_path)
        if not data:
            return []
        
        if isinstance(data, dict) and 'data' in data:
            data = data['data']
        
        if not isinstance(data, list):
            return []
        
        processes = []
        for item in data:
            try:
                process = {
                    'pid': int(item.get('PID', item.get('pid', 0))),
                    'ppid': int(item.get('PPID', item.get('ppid', 0))),
                    'name': item.get('Name', item.get('name', 'unknown')),
                    'cmdline': item.get('Command', item.get('cmdline', item.get('command', ''))),
                    'exe_path': item.get('Path', item.get('exe_path', item.get('path'))),
                    'cwd': item.get('CWD', item.get('cwd'))
                }
                processes.append(ProcessAuxInfo(**process))
            except Exception as e:
                logger.debug(f"Error parsing psaux entry: {e}")
                continue
        
        logger.debug(f"Parsed {len(processes)} aux entries from {json_path.name}")
        return processes
    
    def parse_netstat(self, json_path: Path) -> List[NetworkConnection]:
        """Parse netstat plugin output.
        
        Args:
            json_path: Path to netstat JSON file
            
        Returns:
            List[NetworkConnection]: List of network connections
        """
        data = self._load_json(json_path)
        if not data:
            return []
        
        if isinstance(data, dict) and 'data' in data:
            data = data['data']
        
        if not isinstance(data, list):
            return []
        
        connections = []
        for item in data:
            try:
                # Parse protocol from item or determine from fields
                protocol = item.get('Protocol', item.get('protocol', 'unknown'))
                if not protocol or protocol == 'unknown':
                    if 'TCP' in item.get('_type', ''):
                        protocol = 'tcp'
                    elif 'UDP' in item.get('_type', ''):
                        protocol = 'udp'
                
                # Parse addresses
                local_addr = item.get('Local Address', item.get('local_addr', '0.0.0.0'))
                local_port = item.get('Local Port', item.get('local_port', 0))
                remote_addr = item.get('Remote Address', item.get('remote_addr', '0.0.0.0'))
                remote_port = item.get('Remote Port', item.get('remote_port', 0))
                
                # Parse state
                state = item.get('State', item.get('state', 'UNKNOWN'))
                
                # Parse process info
                pid = item.get('PID', item.get('pid'))
                if pid is not None:
                    pid = int(pid) if str(pid).isdigit() else None
                
                process_name = item.get('Process', item.get('process', item.get('name')))
                
                connection = {
                    'pid': pid,
                    'process_name': process_name,
                    'local_addr': str(local_addr),
                    'local_port': int(local_port) if str(local_port).isdigit() else 0,
                    'remote_addr': str(remote_addr),
                    'remote_port': int(remote_port) if str(remote_port).isdigit() else 0,
                    'state': str(state).upper(),
                    'protocol': str(protocol).lower()
                }
                connections.append(NetworkConnection(**connection))
            except Exception as e:
                logger.debug(f"Error parsing netstat entry: {e}")
                continue
        
        logger.debug(f"Parsed {len(connections)} connections from {json_path.name}")
        return connections
    
    def parse_lsmod(self, json_path: Path) -> List[KernelModule]:
        """Parse lsmod plugin output.
        
        Args:
            json_path: Path to lsmod JSON file
            
        Returns:
            List[KernelModule]: List of kernel modules
        """
        data = self._load_json(json_path)
        if not data:
            return []
        
        if isinstance(data, dict) and 'data' in data:
            data = data['data']
        
        if not isinstance(data, list):
            return []
        
        modules = []
        for item in data:
            try:
                # Parse used_by list
                used_by = item.get('Used by', item.get('used_by', ''))
                if isinstance(used_by, str):
                    used_by = [m.strip() for m in used_by.split(',') if m.strip()]
                elif not isinstance(used_by, list):
                    used_by = []
                
                module = {
                    'name': item.get('Name', item.get('name', 'unknown')),
                    'size': int(item.get('Size', item.get('size', 0))),
                    'load_address': item.get('Address', item.get('load_address', item.get('address'))),
                    'used_by': used_by,
                    'path': item.get('Path', item.get('path'))
                }
                modules.append(KernelModule(**module))
            except Exception as e:
                logger.debug(f"Error parsing lsmod entry: {e}")
                continue
        
        logger.debug(f"Parsed {len(modules)} modules from {json_path.name}")
        return modules
    
    def parse_bash(self, json_path: Path) -> List[BashHistory]:
        """Parse bash plugin output.
        
        Args:
            json_path: Path to bash JSON file
            
        Returns:
            List[BashHistory]: List of bash commands
        """
        data = self._load_json(json_path)
        if not data:
            return []
        
        if isinstance(data, dict) and 'data' in data:
            data = data['data']
        
        if not isinstance(data, list):
            return []
        
        commands = []
        for item in data:
            try:
                command = {
                    'pid': int(item.get('PID', item.get('pid', 0))),
                    'process_name': item.get('Process', item.get('process', 'bash')),
                    'command': item.get('Command', item.get('command', '')),
                    'timestamp': item.get('Time', item.get('timestamp'))
                }
                commands.append(BashHistory(**command))
            except Exception as e:
                logger.debug(f"Error parsing bash entry: {e}")
                continue
        
        logger.debug(f"Parsed {len(commands)} commands from {json_path.name}")
        return commands
    
    def parse_enumerate_files(self, json_path: Path) -> List[FileAccess]:
        """Parse enumerate_files plugin output.
        
        Args:
            json_path: Path to enumerate_files JSON file
            
        Returns:
            List[FileAccess]: List of file accesses
        """
        data = self._load_json(json_path)
        if not data:
            return []
        
        if isinstance(data, dict) and 'data' in data:
            data = data['data']
        
        if not isinstance(data, list):
            return []
        
        files = []
        for item in data:
            try:
                file_info = {
                    'pid': int(item.get('PID', item.get('pid', 0))),
                    'process_name': item.get('Process', item.get('process', item.get('name', 'unknown'))),
                    'file_path': item.get('Path', item.get('path', '')),
                    'access_mode': item.get('Mode', item.get('access_mode', item.get('mode', 'unknown')))
                }
                files.append(FileAccess(**file_info))
            except Exception as e:
                logger.debug(f"Error parsing enumerate_files entry: {e}")
                continue
        
        logger.debug(f"Parsed {len(files)} file accesses from {json_path.name}")
        return files
    
    def parse_check_afinfo(self, json_path: Path) -> List[Anomaly]:
        """Parse check_afinfo plugin output.
        
        Args:
            json_path: Path to check_afinfo JSON file
            
        Returns:
            List[Anomaly]: List of anomalies found
        """
        data = self._load_json(json_path)
        if not data:
            return []
        
        if isinstance(data, dict) and 'data' in data:
            data = data['data']
        
        if not isinstance(data, list):
            return []
        
        anomalies = []
        for item in data:
            try:
                anomaly = {
                    'type': 'afinfo_hook',
                    'description': item.get('Message', item.get('description', 'Network hook detected')),
                    'severity': item.get('Severity', item.get('severity', 'medium')),
                    'details': {
                        'protocol': item.get('Protocol'),
                        'hook_address': item.get('Address'),
                        'hook_type': item.get('Type')
                    }
                }
                anomalies.append(Anomaly(**anomaly))
            except Exception as e:
                logger.debug(f"Error parsing check_afinfo entry: {e}")
                continue
        
        logger.debug(f"Parsed {len(anomalies)} afinfo anomalies from {json_path.name}")
        return anomalies
    
    def parse_check_syscall(self, json_path: Path) -> List[Anomaly]:
        """Parse check_syscall plugin output.
        
        Args:
            json_path: Path to check_syscall JSON file
            
        Returns:
            List[Anomaly]: List of syscall anomalies
        """
        data = self._load_json(json_path)
        if not data:
            return []
        
        if isinstance(data, dict) and 'data' in data:
            data = data['data']
        
        if not isinstance(data, list):
            return []
        
        anomalies = []
        for item in data:
            try:
                anomaly = {
                    'type': 'syscall_hook',
                    'description': item.get('Message', item.get('description', 'Syscall table modified')),
                    'severity': item.get('Severity', item.get('severity', 'high')),
                    'details': {
                        'syscall_number': item.get('Syscall Number', item.get('number')),
                        'syscall_name': item.get('Syscall Name', item.get('name')),
                        'expected_address': item.get('Expected Address'),
                        'actual_address': item.get('Actual Address'),
                        'module': item.get('Module')
                    }
                }
                anomalies.append(Anomaly(**anomaly))
            except Exception as e:
                logger.debug(f"Error parsing check_syscall entry: {e}")
                continue
        
        logger.debug(f"Parsed {len(anomalies)} syscall anomalies from {json_path.name}")
        return anomalies
    
    def parse_all_plugins(self, sample_dir: Path) -> ParsedVolatilityData:
        """Parse all plugin outputs for a sample directory.
        
        Args:
            sample_dir: Path to sample directory containing JSON files
            
        Returns:
            ParsedVolatilityData: Unified dictionary with all parsed data
        """
        self.parsing_errors = []
        sample_id = sample_dir.name
        
        # Plugin to filename mapping
        plugin_files = {
            'pslist': 'pslist.json',
            'pstree': 'pstree.json',
            'psaux': 'psaux.json',
            'netstat': 'netstat.json',
            'lsmod': 'lsmod.json',
            'bash': 'bash.json',
            'enumerate_files': 'enumerate_files.json',
            'check_afinfo': 'check_afinfo.json',
            'check_syscall': 'check_syscall.json'
        }
        
        # Parse each plugin
        data = ParsedVolatilityData(
            sample_id=sample_id,
            processes=self.parse_pslist(sample_dir / plugin_files['pslist']),
            process_tree=self.parse_pstree(sample_dir / plugin_files['pstree']),
            process_aux=self.parse_psaux(sample_dir / plugin_files['psaux']),
            network_connections=self.parse_netstat(sample_dir / plugin_files['netstat']),
            kernel_modules=self.parse_lsmod(sample_dir / plugin_files['lsmod']),
            bash_history=self.parse_bash(sample_dir / plugin_files['bash']),
            file_access=self.parse_enumerate_files(sample_dir / plugin_files['enumerate_files']),
            afinfo_anomalies=self.parse_check_afinfo(sample_dir / plugin_files['check_afinfo']),
            syscall_anomalies=self.parse_check_syscall(sample_dir / plugin_files['check_syscall']),
            parsing_errors=self.parsing_errors
        )
        
        # Log parsing summary
        total_parsed = (
            len(data['processes']) +
            len(data['process_aux']) +
            len(data['network_connections']) +
            len(data['kernel_modules']) +
            len(data['bash_history']) +
            len(data['file_access']) +
            len(data['afinfo_anomalies']) +
            len(data['syscall_anomalies'])
        )
        
        logger.debug(f"Sample {sample_id}: Parsed {total_parsed} items with {len(self.parsing_errors)} errors")
        
        return data


# =============================================================================
# Main Processing Functions
# =============================================================================

def parse_all_samples(vol_output_dir: Path = VOLATILITY_OUTPUT_DIR) -> Dict[str, ParsedVolatilityData]:
    """Parse all sample directories in the volatility output directory.
    
    Args:
        vol_output_dir: Path to volatility output directory
        
    Returns:
        Dict[str, ParsedVolatilityData]: Dictionary mapping sample_id to parsed data
    """
    if not vol_output_dir.exists():
        logger.error(f"Volatility output directory not found: {vol_output_dir}")
        return {}
    
    # Get all sample directories (directories containing JSON files)
    sample_dirs = [
        d for d in vol_output_dir.iterdir()
        if d.is_dir() and not d.name.startswith('.')
    ]
    
    if not sample_dirs:
        logger.warning(f"No sample directories found in {vol_output_dir}")
        return {}
    
    logger.info(f"Found {len(sample_dirs)} sample directories to parse")
    
    # Parse each sample
    parser = VolatilityParser()
    parsed_data = {}
    
    with tqdm(total=len(sample_dirs), desc="Parsing samples", unit="sample") as pbar:
        for sample_dir in sample_dirs:
            try:
                data = parser.parse_all_plugins(sample_dir)
                parsed_data[sample_dir.name] = data
                
                # Update progress bar description
                error_count = len(data['parsing_errors'])
                if error_count > 0:
                    pbar.set_description(f"Parsing (⚠️ {error_count} errors)")
                else:
                    pbar.set_description(f"Parsing (✓ {sample_dir.name[:20]})")
                
            except Exception as e:
                logger.error(f"Error parsing sample {sample_dir.name}: {e}")
                logger.debug(traceback.format_exc())
                parsed_data[sample_dir.name] = ParsedVolatilityData(
                    sample_id=sample_dir.name,
                    processes=[],
                    process_tree=None,
                    process_aux=[],
                    network_connections=[],
                    kernel_modules=[],
                    bash_history=[],
                    file_access=[],
                    afinfo_anomalies=[],
                    syscall_anomalies=[],
                    parsing_errors=[f"Critical error: {str(e)}"]
                )
            
            pbar.update(1)
    
    # Save combined result
    save_parsed_data(parsed_data)
    
    return parsed_data


def save_parsed_data(parsed_data: Dict[str, ParsedVolatilityData]) -> Path:
    """Save parsed data to JSON file.
    
    Args:
        parsed_data: Dictionary of parsed data
        
    Returns:
        Path: Path to saved file
    """
    # Ensure metadata directory exists
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    
    output_file = METADATA_DIR / "parsed_volatility.json"
    
    # Convert to serializable format
    serializable_data = {}
    for sample_id, data in parsed_data.items():
        serializable_data[sample_id] = dict(data)
    
    with open(output_file, 'w') as f:
        json.dump(serializable_data, f, indent=2, default=str)
    
    logger.info(f"Saved parsed data for {len(parsed_data)} samples to {output_file}")
    
    # Also save a summary
    summary_file = METADATA_DIR / "parsing_summary.json"
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_samples": len(parsed_data),
        "samples_with_errors": sum(1 for d in parsed_data.values() if d['parsing_errors']),
        "total_parsed_items": sum(
            len(d['processes']) + len(d['process_aux']) + len(d['network_connections']) +
            len(d['kernel_modules']) + len(d['bash_history']) + len(d['file_access']) +
            len(d['afinfo_anomalies']) + len(d['syscall_anomalies'])
            for d in parsed_data.values()
        ),
        "anomalies_found": sum(
            len(d['afinfo_anomalies']) + len(d['syscall_anomalies'])
            for d in parsed_data.values()
        )
    }
    
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Saved parsing summary to {summary_file}")
    
    return output_file


def print_parsing_summary(parsed_data: Dict[str, ParsedVolatilityData]) -> None:
    """Print summary of parsed data.
    
    Args:
        parsed_data: Dictionary of parsed data
    """
    if not parsed_data:
        print("\nNo parsed data available")
        return
    
    total_samples = len(parsed_data)
    samples_with_errors = sum(1 for d in parsed_data.values() if d['parsing_errors'])
    
    total_processes = sum(len(d['processes']) for d in parsed_data.values())
    total_connections = sum(len(d['network_connections']) for d in parsed_data.values())
    total_modules = sum(len(d['kernel_modules']) for d in parsed_data.values())
    total_bash = sum(len(d['bash_history']) for d in parsed_data.values())
    total_files = sum(len(d['file_access']) for d in parsed_data.values())
    total_anomalies = sum(
        len(d['afinfo_anomalies']) + len(d['syscall_anomalies'])
        for d in parsed_data.values()
    )
    
    print("\n" + "="*60)
    print("VOLATILITY PARSING SUMMARY")
    print("="*60)
    
    print(f"\n📊 OVERALL STATISTICS:")
    print(f"  Total Samples:      {total_samples}")
    print(f"  Samples with Errors: {samples_with_errors}")
    print(f"  Total Processes:    {total_processes}")
    print(f"  Total Connections:  {total_connections}")
    print(f"  Total Modules:      {total_modules}")
    print(f"  Total Bash Commands: {total_bash}")
    print(f"  Total File Accesses: {total_files}")
    print(f"  Total Anomalies:     {total_anomalies}")
    
    if total_anomalies > 0:
        print(f"\n⚠️  ANOMALIES FOUND: {total_anomalies}")
        # Show first few anomalies
        shown = 0
        for sample_id, data in parsed_data.items():
            anomalies = data['afinfo_anomalies'] + data['syscall_anomalies']
            for anomaly in anomalies[:3]:  # Show up to 3 per sample
                if shown < 10:  # Show up to 10 total
                    print(f"  • {sample_id}: {anomaly['description']}")
                    shown += 1
    
    if samples_with_errors > 0:
        print(f"\n⚠️  SAMPLES WITH ERRORS:")
        for sample_id, data in parsed_data.items():
            if data['parsing_errors']:
                print(f"  • {sample_id}: {len(data['parsing_errors'])} errors")
                # Show first error
                if data['parsing_errors']:
                    print(f"    - {data['parsing_errors'][0][:100]}")
    
    print("\n" + "="*60)


def main() -> int:
    """Main entry point.
    
    Returns:
        int: Exit code (0 for success, 1 for errors)
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Parse Volatility 3 JSON outputs into structured data",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--volatility-dir", "-v",
        type=str,
        default=str(VOLATILITY_OUTPUT_DIR),
        help=f"Volatility output directory (default: {VOLATILITY_OUTPUT_DIR})"
    )
    
    parser.add_argument(
        "--verbose", "-V",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        vol_dir = Path(args.volatility_dir)
        logger.info(f"Parsing volatility outputs from: {vol_dir}")
        
        parsed_data = parse_all_samples(vol_dir)
        
        if not parsed_data:
            logger.warning("No data parsed")
            return 1
        
        print_parsing_summary(parsed_data)
        
        samples_with_errors = sum(1 for d in parsed_data.values() if d['parsing_errors'])
        if samples_with_errors > 0:
            logger.warning(f"Parsing completed with {samples_with_errors} samples having errors")
            return 1
        else:
            logger.info("All samples parsed successfully")
            return 0
            
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 130
    except Exception as e:
        logger.exception("Unexpected error")
        print(f"Error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())