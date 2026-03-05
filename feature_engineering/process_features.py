#!/usr/bin/env python3
"""Process feature extraction module for MemPersist project.

This module extracts 18 process-related features from parsed Volatility output
for memory forensics analysis and malware detection.
"""

import math
import logging
from collections import Counter
from typing import Dict, List, Set, Optional, Any, Union
from datetime import datetime

# Configure logging
logger = logging.getLogger(__name__)


class ProcessFeatureExtractor:
    """Extracts process-related features from parsed Volatility data.
    
    This class computes 18 process-based features used for detecting
    malicious processes and anomalies in memory dumps.
    """
    
    # Standard user applications that are allowed to run from /home
    STANDARD_USER_APPS = {
        "firefox", "chrome", "chromium", "code", "gedit", "nautilus",
        "bash", "sh", "zsh", "python", "python3", "java", "node",
        "npm", "git", "vim", "nano", "emacs", "thunar", "dolphin"
    }
    
    # Systemd child processes whitelist
    SYSTEMD_CHILD_WHITELIST = {
        "systemd-journald", "systemd-udevd", "systemd-resolved",
        "systemd-logind", "dbus-daemon", "dbus-broker",
        "NetworkManager", "sshd", "cron", "crond", "rsyslogd",
        "accounts-daemon", "polkitd", "gdm3", "gdm", "dockerd",
        "containerd", "systemd-timesyncd", "systemd-networkd",
        "systemd-userdbd", "systemd-hostnamed", "systemd-timedated",
        "upowerd", "colord", "avahi-daemon", "cupsd", "bluetoothd",
        "wpa_supplicant", "ModemManager", "udisksd", "packagekitd"
    }
    
    # Suspicious process name patterns
    SUSPICIOUS_PATTERNS = [
        "backdoor", "shell", "payload", "exploit", "inject",
        "keylog", "sniffer", "capture", "dump", "crack",
        "miner", "coin", "ransom", "worm", "trojan", "rootkit",
        "nc.exe", "ncat", "socat", "netcat", "meterpreter",
        "beacon", "cobalt", "empire", "mimikatz"
    ]
    
    def __init__(self, current_time: Optional[datetime] = None):
        """Initialize the process feature extractor.
        
        Args:
            current_time: Reference time for process age calculations.
                         If None, uses current system time.
        """
        self.current_time = current_time or datetime.now()
        logger.debug(f"ProcessFeatureExtractor initialized with current_time={self.current_time}")
    
    def extract(self, parsed_data: Dict[str, Any]) -> Dict[str, float]:
        """Extract all 18 process features from parsed Volatility data.
        
        Args:
            parsed_data: Dictionary containing parsed Volatility data from
                        parse_outputs.py. Expected to have keys:
                        'processes', 'process_tree', 'process_aux',
                        'network_connections', etc.
        
        Returns:
            Dict[str, float]: Dictionary mapping feature names to computed values.
                             All features are numeric (int or float).
        """
        # Initialize features dictionary with defaults
        features = {
            'total_process_count': 0,
            'root_process_count': 0,
            'user_process_count': 0,
            'orphaned_process_count': 0,
            'processes_from_tmp': 0,
            'processes_from_home': 0,
            'systemd_child_count': 0,
            'cron_child_count': 0,
            'bash_child_count': 0,
            'max_process_tree_depth': 0,
            'processes_with_suspicious_names': 0,
            'processes_with_network': 0,
            'short_lived_process_count': 0,
            'long_running_process_count': 0,
            'process_cmdline_length_avg': 0.0,
            'process_cmdline_length_max': 0,
            'hidden_process_count': 0,
            'process_name_entropy_avg': 0.0
        }
        
        try:
            # Extract process lists from parsed data
            processes = parsed_data.get('processes', [])
            process_tree = parsed_data.get('process_tree')
            process_aux = parsed_data.get('process_aux', [])
            network_connections = parsed_data.get('network_connections', [])
            
            if not processes:
                logger.warning("No process data found in parsed_data")
                return features
            
            # 1. Basic process counts
            features['total_process_count'] = len(processes)
            features['root_process_count'] = self._count_root_processes(processes)
            features['user_process_count'] = features['total_process_count'] - features['root_process_count']
            
            # 2. Orphaned processes
            features['orphaned_process_count'] = self._count_orphaned_processes(processes)
            
            # 3. Processes from suspicious paths
            features['processes_from_tmp'] = self._count_processes_from_tmp(processes)
            features['processes_from_home'] = self._count_processes_from_home(processes)
            
            # 4. Process hierarchy features
            features['systemd_child_count'] = self._count_systemd_children(processes)
            features['cron_child_count'] = self._count_cron_children(processes)
            features['bash_child_count'] = self._count_bash_children(processes)
            
            # 5. Process tree depth
            if process_tree:
                features['max_process_tree_depth'] = self._compute_max_tree_depth(process_tree)
            
            # 6. Suspicious process names
            features['processes_with_suspicious_names'] = self._count_suspicious_names(processes)
            
            # 7. Processes with network connections
            features['processes_with_network'] = self._count_processes_with_network(
                processes, network_connections
            )
            
            # 8. Process lifetime features
            short_lived, long_lived = self._analyze_process_lifetimes(processes)
            features['short_lived_process_count'] = short_lived
            features['long_running_process_count'] = long_lived
            
            # 9. Command line length features
            cmdline_stats = self._analyze_cmdline_lengths(process_aux)
            features['process_cmdline_length_avg'] = cmdline_stats['avg']
            features['process_cmdline_length_max'] = cmdline_stats['max']
            
            # 10. Hidden processes
            features['hidden_process_count'] = self._detect_hidden_processes(
                processes, parsed_data.get('process_tree')
            )
            
            # 11. Process name entropy
            features['process_name_entropy_avg'] = self._compute_avg_name_entropy(processes)
            
            logger.debug(f"Extracted {len([v for v in features.values() if v > 0])} non-zero features")
            
        except Exception as e:
            logger.error(f"Error extracting process features: {e}", exc_info=True)
        
        return features
    
    # =========================================================================
    # Helper Functions
    # =========================================================================
    
    def _count_root_processes(self, processes: List[Dict]) -> int:
        """Count processes running as root (UID=0).
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            int: Number of root processes
        """
        count = 0
        for proc in processes:
            uid = proc.get('uid')
            if uid == 0 or uid == '0':
                count += 1
        return count
    
    def _count_orphaned_processes(self, processes: List[Dict]) -> int:
        """Count processes whose parent doesn't exist.
        
        Excludes PID 1 and PID 2 (init/systemd and kthreadd).
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            int: Number of orphaned processes
        """
        # Create set of all valid PIDs
        valid_pids = {proc.get('pid', 0) for proc in processes}
        valid_pids.discard(0)  # Remove 0 if present
        
        count = 0
        for proc in processes:
            pid = proc.get('pid', 0)
            ppid = proc.get('ppid', 0)
            
            # Skip PID 1, 2, and processes with no PPID
            if pid in (1, 2) or ppid == 0:
                continue
            
            # Check if parent exists
            if ppid not in valid_pids:
                count += 1
                logger.debug(f"Orphaned process: PID={pid}, PPID={ppid}, name={proc.get('name')}")
        
        return count
    
    def _count_processes_from_tmp(self, processes: List[Dict]) -> int:
        """Count processes executing from temporary directories.
        
        Suspicious paths: /tmp, /dev/shm, /var/tmp, /run/user
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            int: Number of processes from temp directories
        """
        suspicious_paths = ['/tmp', '/dev/shm', '/var/tmp', '/run/user']
        
        count = 0
        for proc in processes:
            exe_path = proc.get('exe_path', '')
            if exe_path and any(exe_path.startswith(path) for path in suspicious_paths):
                count += 1
                logger.debug(f"Process from tmp: PID={proc.get('pid')}, path={exe_path}")
        
        return count
    
    def _count_processes_from_home(self, processes: List[Dict]) -> int:
        """Count non-standard processes executing from /home.
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            int: Number of suspicious processes from home directory
        """
        count = 0
        for proc in processes:
            exe_path = proc.get('exe_path', '')
            name = proc.get('name', '').lower()
            
            if exe_path and exe_path.startswith('/home'):
                # Check if it's not a standard user app
                if name not in self.STANDARD_USER_APPS:
                    count += 1
                    logger.debug(f"Suspicious process in /home: {name} at {exe_path}")
        
        return count
    
    def _count_systemd_children(self, processes: List[Dict]) -> int:
        """Count non-whitelisted children of systemd (PID 1).
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            int: Number of suspicious systemd children
        """
        count = 0
        for proc in processes:
            ppid = proc.get('ppid', 0)
            name = proc.get('name', '')
            
            if ppid == 1 and name not in self.SYSTEMD_CHILD_WHITELIST:
                count += 1
                logger.debug(f"Non-whitelisted systemd child: {name}")
        
        return count
    
    def _count_cron_children(self, processes: List[Dict]) -> int:
        """Count processes spawned by cron/crond.
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            int: Number of cron child processes
        """
        # First, find all cron processes
        cron_pids = set()
        for proc in processes:
            name = proc.get('name', '').lower()
            if 'cron' in name or name in ('crond', 'cron'):
                pid = proc.get('pid')
                if pid:
                    cron_pids.add(pid)
        
        # Count their children
        count = 0
        for proc in processes:
            ppid = proc.get('ppid')
            if ppid in cron_pids:
                count += 1
                logger.debug(f"Cron child: {proc.get('name')} (PPID={ppid})")
        
        return count
    
    def _count_bash_children(self, processes: List[Dict]) -> int:
        """Count processes spawned directly by bash or sh.
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            int: Number of bash/sh child processes
        """
        # Find all bash/sh processes
        shell_pids = set()
        for proc in processes:
            name = proc.get('name', '').lower()
            if name in ('bash', 'sh', 'zsh', 'dash', 'fish'):
                pid = proc.get('pid')
                if pid:
                    shell_pids.add(pid)
        
        # Count their children
        count = 0
        for proc in processes:
            ppid = proc.get('ppid')
            if ppid in shell_pids:
                count += 1
                logger.debug(f"Shell child: {proc.get('name')} (PPID={ppid})")
        
        return count
    
    def _compute_max_tree_depth(self, tree_node: Dict, current_depth: int = 0) -> int:
        """Recursively compute maximum depth of process tree.
        
        Args:
            tree_node: Process tree node from pstree parsing
            current_depth: Current depth in recursion
            
        Returns:
            int: Maximum depth of this branch
        """
        if not tree_node:
            return current_depth
        
        children = tree_node.get('children', [])
        if not children:
            return current_depth + 1
        
        max_child_depth = 0
        for child in children:
            child_depth = self._compute_max_tree_depth(child, current_depth + 1)
            max_child_depth = max(max_child_depth, child_depth)
        
        return max_child_depth
    
    def _count_suspicious_names(self, processes: List[Dict]) -> int:
        """Count processes with suspicious names.
        
        Suspicious indicators:
        - Contains known malware strings
        - Purely numeric
        - Very long names (>20 chars)
        - High entropy (random-looking)
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            int: Number of processes with suspicious names
        """
        count = 0
        for proc in processes:
            name = proc.get('name', '')
            if not name:
                continue
            
            # Check for known suspicious strings
            name_lower = name.lower()
            if any(pattern in name_lower for pattern in self.SUSPICIOUS_PATTERNS):
                count += 1
                logger.debug(f"Suspicious name (pattern): {name}")
                continue
            
            # Check if purely numeric
            if name.replace('.', '').isdigit():
                count += 1
                logger.debug(f"Suspicious name (numeric): {name}")
                continue
            
            # Check length
            if len(name) > 20:
                count += 1
                logger.debug(f"Suspicious name (long): {name}")
                continue
            
            # Check entropy (random-looking)
            if self._compute_entropy(name) > 3.5:
                count += 1
                logger.debug(f"Suspicious name (high entropy): {name}")
                continue
        
        return count
    
    def _compute_entropy(self, text: str) -> float:
        """Compute Shannon entropy of a string.
        
        Higher entropy indicates more random-looking text.
        
        Args:
            text: Input string
            
        Returns:
            float: Entropy in bits (0 to ~8 for ASCII)
        """
        if not text:
            return 0.0
        
        # Count character frequencies
        freq = Counter(text)
        
        # Calculate entropy: -sum(p * log2(p))
        entropy = 0.0
        for count in freq.values():
            p = count / len(text)
            entropy -= p * math.log2(p)
        
        return entropy
    
    def _count_processes_with_network(self, processes: List[Dict], 
                                      network_connections: List[Dict]) -> int:
        """Count processes that have network connections.
        
        Args:
            processes: List of process dictionaries from pslist
            network_connections: List of network connections from netstat
            
        Returns:
            int: Number of processes with network activity
        """
        # Get set of PIDs with network connections
        network_pids = set()
        for conn in network_connections:
            pid = conn.get('pid')
            if pid:
                network_pids.add(pid)
        
        # Count processes that are in the network PID set
        count = 0
        for proc in processes:
            pid = proc.get('pid')
            if pid in network_pids:
                count += 1
        
        return count
    
    def _analyze_process_lifetimes(self, processes: List[Dict]) -> tuple[int, int]:
        """Analyze process lifetimes to find short-lived and long-running processes.
        
        Short-lived: < 300 seconds
        Long-running: > 86400 seconds (24 hours)
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            tuple[int, int]: (short_lived_count, long_running_count)
        """
        short_lived = 0
        long_running = 0
        
        # Use current time if create_time not available
        for proc in processes:
            create_time = proc.get('create_time')
            if not create_time:
                continue
            
            # Parse timestamp (assuming ISO format)
            try:
                if isinstance(create_time, str):
                    proc_time = datetime.fromisoformat(create_time.replace('Z', '+00:00'))
                else:
                    # Assume it's a timestamp in seconds
                    proc_time = datetime.fromtimestamp(float(create_time))
                
                # Calculate age in seconds
                age = (self.current_time - proc_time).total_seconds()
                
                if age < 300:  # Less than 5 minutes
                    short_lived += 1
                elif age > 86400:  # More than 24 hours
                    long_running += 1
                    
            except (ValueError, TypeError) as e:
                logger.debug(f"Could not parse process time: {create_time} - {e}")
                continue
        
        return short_lived, long_running
    
    def _analyze_cmdline_lengths(self, process_aux: List[Dict]) -> Dict[str, float]:
        """Analyze command line lengths from psaux data.
        
        Args:
            process_aux: List of process auxiliary info from psaux
            
        Returns:
            Dict[str, float]: {'avg': average_length, 'max': max_length}
        """
        lengths = []
        
        for proc in process_aux:
            cmdline = proc.get('cmdline', '')
            if cmdline:
                lengths.append(len(str(cmdline)))
        
        if not lengths:
            return {'avg': 0.0, 'max': 0}
        
        return {
            'avg': sum(lengths) / len(lengths),
            'max': max(lengths)
        }
    
    def _detect_hidden_processes(self, processes: List[Dict], 
                                 process_tree: Optional[Dict]) -> int:
        """Detect hidden processes by comparing pslist and pstree counts.
        
        Args:
            processes: List of process dictionaries from pslist
            process_tree: Process tree from pstree
            
        Returns:
            int: Absolute difference between pslist and pstree process counts
        """
        pslist_count = len(processes)
        
        # Count processes in pstree
        pstree_count = 0
        
        def count_tree_nodes(node: Optional[Dict]) -> int:
            """Recursively count nodes in process tree."""
            if not node:
                return 0
            
            count = 1  # Count current node
            for child in node.get('children', []):
                count += count_tree_nodes(child)
            return count
        
        if process_tree:
            pstree_count = count_tree_nodes(process_tree)
        
        # The difference suggests hidden processes
        hidden_count = abs(pslist_count - pstree_count)
        
        if hidden_count > 0:
            logger.debug(f"Hidden processes detected: pslist={pslist_count}, pstree={pstree_count}")
        
        return hidden_count
    
    def _compute_avg_name_entropy(self, processes: List[Dict]) -> float:
        """Compute average Shannon entropy of all process names.
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            float: Average name entropy
        """
        entropies = []
        
        for proc in processes:
            name = proc.get('name', '')
            if name:
                entropy = self._compute_entropy(name)
                entropies.append(entropy)
        
        if not entropies:
            return 0.0
        
        return sum(entropies) / len(entropies)
    
    # =========================================================================
    # Public Helper Methods (for use by other modules)
    # =========================================================================
    
    def get_process_name_set(self, processes: List[Dict]) -> Set[str]:
        """Extract unique process names from process list.
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            Set[str]: Set of unique process names
        """
        return {proc.get('name', '') for proc in processes if proc.get('name')}
    
    def build_parent_map(self, processes: List[Dict]) -> Dict[int, int]:
        """Build mapping of PID to PPID.
        
        Args:
            processes: List of process dictionaries from pslist
            
        Returns:
            Dict[int, int]: Dictionary mapping PID to PPID
        """
        parent_map = {}
        for proc in processes:
            pid = proc.get('pid')
            ppid = proc.get('ppid')
            if pid is not None and ppid is not None:
                parent_map[pid] = ppid
        return parent_map
    
    def is_suspicious_name(self, name: str) -> bool:
        """Check if a process name is suspicious.
        
        Args:
            name: Process name to check
            
        Returns:
            bool: True if suspicious, False otherwise
        """
        if not name:
            return False
        
        name_lower = name.lower()
        
        # Check patterns
        if any(pattern in name_lower for pattern in self.SUSPICIOUS_PATTERNS):
            return True
        
        # Check numeric
        if name.replace('.', '').isdigit():
            return True
        
        # Check length
        if len(name) > 20:
            return True
        
        # Check entropy
        if self._compute_entropy(name) > 3.5:
            return True
        
        return False


# =============================================================================
# Standalone usage example
# =============================================================================

def example_usage():
    """Example of how to use the ProcessFeatureExtractor."""
    import json
    
    # Load parsed data
    try:
        with open('../data/metadata/parsed_volatility.json', 'r') as f:
            parsed_data = json.load(f)
    except FileNotFoundError:
        logger.warning("Example data not found, using dummy data")
        parsed_data = {
            "sample_001": {
                "processes": [
                    {"pid": 1, "ppid": 0, "name": "systemd", "uid": 0, "exe_path": "/usr/lib/systemd"},
                    {"pid": 2, "ppid": 0, "name": "kthreadd", "uid": 0, "exe_path": ""},
                    {"pid": 100, "ppid": 1, "name": "bash", "uid": 1000, "exe_path": "/bin/bash"},
                ],
                "process_tree": {
                    "pid": 0, "name": "root", "children": [
                        {"pid": 1, "name": "systemd", "children": [
                            {"pid": 100, "name": "bash", "children": []}
                        ]}
                    ]
                },
                "process_aux": [
                    {"pid": 100, "cmdline": "bash -c echo test"}
                ],
                "network_connections": [
                    {"pid": 100, "local_port": 12345}
                ]
            }
        }
    
    # Initialize extractor
    extractor = ProcessFeatureExtractor()
    
    # Extract features for first sample
    sample_id = next(iter(parsed_data))
    features = extractor.extract(parsed_data[sample_id])
    
    print(f"Features for {sample_id}:")
    for name, value in features.items():
        print(f"  {name}: {value}")


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    example_usage()