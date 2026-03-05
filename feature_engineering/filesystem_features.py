#!/usr/bin/env python3
"""Filesystem feature extraction module for MemPersist project.

This module extracts 10 filesystem-related features from parsed Volatility output
for memory forensics analysis and malware detection.
"""

import logging
import re
from pathlib import Path
from typing import Dict, List, Set, Optional, Any, Tuple
from collections import Counter

# Configure logging
logger = logging.getLogger(__name__)


class FilesystemFeatureExtractor:
    """Extracts filesystem-related features from parsed Volatility data.
    
    This class computes 10 filesystem-based features used for detecting
    malicious file activity, persistence mechanisms, and indicators of compromise.
    """
    
    # Systemd unit file patterns (non-standard locations only)
    SYSTEMD_NONSTANDARD_PATTERNS = [
        r'/etc/systemd/system/.*\.service$',
        r'/etc/systemd/system/.*\.timer$',
        r'/etc/systemd/system/.*\.path$',
        r'/etc/systemd/system/.*\.socket$',
        r'/etc/systemd/system/.*\.mount$',
        r'/etc/systemd/system/.*\.automount$',
        r'/etc/systemd/user/.*\.service$',
        r'/home/[^/]+/\.config/systemd/user/.*\.service$',
        r'/root/\.config/systemd/user/.*\.service$'
    ]
    
    # Cron-related file patterns
    CRON_PATTERNS = [
        r'/var/spool/cron/crontabs/.*',
        r'/var/spool/cron/.*',
        r'/etc/cron\.d/.*',
        r'/etc/crontab$',
        r'/etc/cron\.hourly/.*',
        r'/etc/cron\.daily/.*',
        r'/etc/cron\.weekly/.*',
        r'/etc/cron\.monthly/.*'
    ]
    
    # Legitimate hidden files (should not be counted in hidden_file_count)
    LEGITIMATE_HIDDEN_FILES = {
        '.bash_history', '.bashrc', '.bash_profile', '.profile',
        '.vimrc', '.gitconfig', '.config', '.local', '.cache',
        '.bash_logout', '.bash_aliases', '.gitignore', '.git',
        '.ssh', '.gnupg', '.mozilla', '.config', '.local',
        '.cache', '.Xauthority', '.xsession', '.xinitrc',
        '.zshrc', '.zprofile', '.zshenv', '.zlogin', '.zlogout',
        '.emacs', '.emacs.d', '.vim', '.viminfo', '.nano',
        '.selected_editor', '.sudo_as_admin_successful',
        '.wget-hsts', '.python_history', '.mysql_history',
        '.psql_history', '.mongorc.js', '.node_repl_history'
    }
    
    # Suspicious script/file extensions
    SUSPICIOUS_SCRIPT_EXTENSIONS = {
        '.sh', '.py', '.pl', '.rb', '.php', '.js', '.elf',
        '.exe', '.bin', '.out', '.jar', '.class', '.ps1',
        '.vbs', '.hta', '.jse', '.vbe', '.wsf', '.wsh',
        '.msi', '.scr', '.cpl', '.dll', '.sys', '.drv'
    }
    
    # SSH-related file patterns
    SSH_PATTERNS = [
        r'\.ssh/authorized_keys$',
        r'\.ssh/id_rsa$',
        r'\.ssh/id_rsa\.pub$',
        r'\.ssh/id_dsa$',
        r'\.ssh/id_ecdsa$',
        r'\.ssh/id_ed25519$',
        r'\.ssh/known_hosts$',
        r'\.ssh/config$',
        r'\.ssh/control$',
        r'\.ssh/environment$',
        r'\.ssh/rc$'
    ]
    
    def __init__(self):
        """Initialize the filesystem feature extractor."""
        self._compile_patterns()
        logger.debug(f"FilesystemFeatureExtractor initialized")
    
    def _compile_patterns(self):
        """Compile regex patterns for efficient matching."""
        self.systemd_patterns = [
            re.compile(p) for p in self.SYSTEMD_NONSTANDARD_PATTERNS
        ]
        self.cron_patterns = [
            re.compile(p) for p in self.CRON_PATTERNS
        ]
        self.ssh_patterns = [
            re.compile(p) for p in self.SSH_PATTERNS
        ]
    
    def extract(self, parsed_data: Dict[str, Any]) -> Dict[str, float]:
        """Extract all 10 filesystem features from parsed Volatility data.
        
        Args:
            parsed_data: Dictionary containing parsed Volatility data from
                        parse_outputs.py. Expected to have keys:
                        'file_access' (from enumerate_files)
        
        Returns:
            Dict[str, float]: Dictionary mapping feature names to computed values.
                             All features are numeric (int or float).
        """
        # Initialize features dictionary with defaults
        features = {
            'tmp_file_count': 0,
            'dev_shm_file_count': 0,
            'systemd_unit_file_count': 0,
            'cron_file_count': 0,
            'bashrc_modification_indicator': 0,
            'profile_modification_indicator': 0,
            'ssh_key_file_count': 0,
            'ld_preload_file_exists': 0,
            'hidden_file_count': 0,
            'recent_file_creation_count': 0
        }
        
        try:
            # Extract file access data
            file_access = parsed_data.get('file_access', [])
            
            if not file_access:
                logger.debug("No file access data found in parsed_data")
                return features
            
            # Process all files
            for file_info in file_access:
                file_path = file_info.get('file_path', '')
                access_mode = file_info.get('access_mode', '').lower()
                pid = file_info.get('pid')
                process_name = file_info.get('process_name', '')
                
                if not file_path:
                    continue
                
                # Feature 1: Temporary file count
                if self._is_tmp_file(file_path):
                    features['tmp_file_count'] += 1
                    
                    # Feature 2: Dev/shm file count
                    if self._is_dev_shm_file(file_path):
                        features['dev_shm_file_count'] += 1
                
                # Feature 3: Systemd unit files
                if self._is_systemd_nonstandard(file_path):
                    features['systemd_unit_file_count'] += 1
                    logger.debug(f"Systemd unit file: {file_path} by PID {pid}")
                
                # Feature 4: Cron files
                if self._is_cron_related(file_path):
                    features['cron_file_count'] += 1
                    logger.debug(f"Cron file: {file_path} by PID {pid}")
                
                # Feature 5: Bashrc modification
                if self._is_bashrc_file(file_path) and self._is_write_access(access_mode):
                    features['bashrc_modification_indicator'] = 1
                    logger.debug(f"Bashrc modification: {file_path} by PID {pid}")
                
                # Feature 6: Profile modification
                if self._is_profile_file(file_path) and self._is_write_access(access_mode):
                    features['profile_modification_indicator'] = 1
                    logger.debug(f"Profile modification: {file_path} by PID {pid}")
                
                # Feature 7: SSH key files
                if self._is_ssh_file(file_path):
                    features['ssh_key_file_count'] += 1
                    logger.debug(f"SSH file: {file_path} by PID {pid}")
                
                # Feature 8: LD_PRELOAD file
                if self._is_ld_preload_file(file_path):
                    features['ld_preload_file_exists'] = 1
                    logger.debug(f"LD_PRELOAD file: {file_path} by PID {pid}")
                
                # Feature 9: Hidden files
                if self._is_hidden_file(file_path):
                    features['hidden_file_count'] += 1
                    logger.debug(f"Hidden file: {file_path} by PID {pid}")
                
                # Feature 10: Recent suspicious file creations
                if self._is_suspicious_script(file_path):
                    features['recent_file_creation_count'] += 1
                    logger.debug(f"Suspicious script: {file_path} by PID {pid}")
            
            logger.debug(f"Extracted {len([v for v in features.values() if v > 0])} non-zero features")
            
        except Exception as e:
            logger.error(f"Error extracting filesystem features: {e}", exc_info=True)
        
        return features
    
    # =========================================================================
    # Core Feature Detection Methods
    # =========================================================================
    
    def _is_tmp_file(self, path: str) -> bool:
        """Check if file is in temporary directory.
        
        Args:
            path: File path
            
        Returns:
            bool: True if file is in /tmp or /dev/shm
        """
        return path.startswith('/tmp') or path.startswith('/dev/shm')
    
    def _is_dev_shm_file(self, path: str) -> bool:
        """Check if file is specifically in /dev/shm.
        
        Args:
            path: File path
            
        Returns:
            bool: True if file is in /dev/shm
        """
        return path.startswith('/dev/shm')
    
    def _is_systemd_nonstandard(self, path: str) -> bool:
        """Check if path is a systemd unit file in non-standard location.
        
        Args:
            path: File path
            
        Returns:
            bool: True if systemd unit file in non-standard location
        """
        for pattern in self.systemd_patterns:
            if pattern.search(path):
                # Exclude standard system directories
                if path.startswith('/usr/lib/systemd'):
                    return False
                if path.startswith('/lib/systemd'):
                    return False
                return True
        return False
    
    def _is_cron_related(self, path: str) -> bool:
        """Check if path is a cron-related file.
        
        Args:
            path: File path
            
        Returns:
            bool: True if cron-related file
        """
        for pattern in self.cron_patterns:
            if pattern.search(path):
                return True
        return False
    
    def _is_bashrc_file(self, path: str) -> bool:
        """Check if path is a .bashrc or .bash_profile file.
        
        Args:
            path: File path
            
        Returns:
            bool: True if bashrc/bash_profile file
        """
        filename = self._extract_filename(path)
        return filename in ('.bashrc', '.bash_profile')
    
    def _is_profile_file(self, path: str) -> bool:
        """Check if path is a .profile file.
        
        Args:
            path: File path
            
        Returns:
            bool: True if .profile file
        """
        filename = self._extract_filename(path)
        return filename == '.profile'
    
    def _is_ssh_file(self, path: str) -> bool:
        """Check if path is an SSH-related file.
        
        Args:
            path: File path
            
        Returns:
            bool: True if SSH-related file
        """
        for pattern in self.ssh_patterns:
            if pattern.search(path):
                return True
        
        # Also check for .ssh directory containing any file
        if '/.ssh/' in path:
            return True
        
        return False
    
    def _is_ld_preload_file(self, path: str) -> bool:
        """Check if path is the ld.so.preload file.
        
        Args:
            path: File path
            
        Returns:
            bool: True if ld.so.preload file
        """
        return path.endswith('/etc/ld.so.preload')
    
    def _is_hidden_file(self, path: str) -> bool:
        """Check if path is a hidden file (excluding legitimate ones).
        
        Args:
            path: File path
            
        Returns:
            bool: True if suspicious hidden file
        """
        filename = self._extract_filename(path)
        
        # Check if it's a hidden file (starts with .)
        if not filename.startswith('.'):
            return False
        
        # Exclude legitimate hidden files
        if filename in self.LEGITIMATE_HIDDEN_FILES:
            return False
        
        # Exclude common hidden directories
        if filename in ('.', '..'):
            return False
        
        # Check if it's a hidden directory (we want to count suspicious ones)
        if '.' in path and path.endswith('/.'):
            return False
        
        return True
    
    def _is_suspicious_script(self, path: str) -> bool:
        """Check if path is a suspicious script/executable.
        
        Args:
            path: File path
            
        Returns:
            bool: True if suspicious script/executable
        """
        # Check if in suspicious locations
        if not (path.startswith('/tmp') or path.startswith('/dev/shm') or 
                path.startswith('/home') or path.startswith('/root')):
            return False
        
        # Check file extension
        for ext in self.SUSPICIOUS_SCRIPT_EXTENSIONS:
            if path.endswith(ext):
                return True
        
        # Files with no extension in tmp are suspicious
        if path.startswith('/tmp') and '.' not in self._extract_filename(path):
            return True
        
        return False
    
    def _is_write_access(self, access_mode: str) -> bool:
        """Check if access mode indicates write operation.
        
        Args:
            access_mode: Access mode string (e.g., 'r', 'w', 'rw', 'write')
            
        Returns:
            bool: True if write access
        """
        access_lower = access_mode.lower()
        return 'w' in access_lower or 'write' in access_lower
    
    # =========================================================================
    # Helper Functions
    # =========================================================================
    
    def _extract_filename(self, path: str) -> str:
        """Extract filename from a path.
        
        Args:
            path: File path
            
        Returns:
            str: Filename (last component of path)
        """
        if not path:
            return ''
        
        # Handle paths ending with slash
        path = path.rstrip('/')
        
        # Extract last component
        parts = path.split('/')
        return parts[-1] if parts else ''
    
    def _extract_directory(self, path: str) -> str:
        """Extract directory from a path.
        
        Args:
            path: File path
            
        Returns:
            str: Directory path
        """
        if not path:
            return ''
        
        last_slash = path.rfind('/')
        if last_slash == -1:
            return ''
        
        return path[:last_slash]
    
    def get_file_access_summary(self, file_access: List[Dict]) -> Dict[str, Any]:
        """Generate summary of file access patterns.
        
        Args:
            file_access: List of file access dictionaries
            
        Returns:
            Dict: Summary statistics
        """
        if not file_access:
            return {'total_files': 0}
        
        # Count by process
        process_file_counts = Counter()
        # Count by directory
        directory_counts = Counter()
        # Count by file type
        type_counts = Counter()
        
        for file_info in file_access:
            pid = file_info.get('pid')
            path = file_info.get('file_path', '')
            
            if pid:
                process_file_counts[pid] += 1
            
            if path:
                directory = self._extract_directory(path)
                if directory:
                    directory_counts[directory] += 1
                
                # Determine file type
                filename = self._extract_filename(path)
                if '.' in filename:
                    ext = filename.split('.')[-1].lower()
                    type_counts[ext] += 1
                else:
                    type_counts['no_extension'] += 1
        
        return {
            'total_files': len(file_access),
            'unique_processes': len(process_file_counts),
            'most_active_pids': process_file_counts.most_common(5),
            'most_accessed_dirs': directory_counts.most_common(5),
            'file_type_distribution': dict(type_counts.most_common(10)),
            'suspicious_files': {
                'tmp_files': sum(1 for f in file_access if f.get('file_path', '').startswith('/tmp')),
                'dev_shm_files': sum(1 for f in file_access if f.get('file_path', '').startswith('/dev/shm')),
                'hidden_files': sum(1 for f in file_access if self._is_hidden_file(f.get('file_path', ''))),
                'cron_files': sum(1 for f in file_access if self._is_cron_related(f.get('file_path', '')))
            }
        }
    
    def get_suspicious_files(self, file_access: List[Dict]) -> List[Dict]:
        """Get list of suspicious files with reasons.
        
        Args:
            file_access: List of file access dictionaries
            
        Returns:
            List[Dict]: List of suspicious files with metadata
        """
        suspicious = []
        
        for file_info in file_access:
            reasons = []
            path = file_info.get('file_path', '')
            access_mode = file_info.get('access_mode', '')
            
            if not path:
                continue
            
            # Check various suspicious indicators
            if self._is_tmp_file(path):
                reasons.append('in_tmp')
            if self._is_dev_shm_file(path):
                reasons.append('in_dev_shm')
            if self._is_systemd_nonstandard(path):
                reasons.append('systemd_unit')
            if self._is_cron_related(path):
                reasons.append('cron_related')
            if self._is_ssh_file(path):
                reasons.append('ssh_related')
            if self._is_ld_preload_file(path):
                reasons.append('ld_preload')
            if self._is_hidden_file(path):
                reasons.append('hidden_file')
            if self._is_suspicious_script(path):
                reasons.append('suspicious_script')
            if self._is_write_access(access_mode) and self._is_bashrc_file(path):
                reasons.append('bashrc_write')
            
            if reasons:
                suspicious.append({
                    'path': path,
                    'process_name': file_info.get('process_name', 'unknown'),
                    'pid': file_info.get('pid'),
                    'access_mode': access_mode,
                    'reasons': reasons
                })
        
        return suspicious
    
    def is_systemd_nonstandard(self, path: str) -> bool:
        """Public method to check if path is non-standard systemd unit.
        
        Args:
            path: File path
            
        Returns:
            bool: True if non-standard systemd unit
        """
        return self._is_systemd_nonstandard(path)
    
    def is_cron_related(self, path: str) -> bool:
        """Public method to check if path is cron-related.
        
        Args:
            path: File path
            
        Returns:
            bool: True if cron-related
        """
        return self._is_cron_related(path)
    
    def is_hidden_file(self, path: str) -> bool:
        """Public method to check if path is a suspicious hidden file.
        
        Args:
            path: File path
            
        Returns:
            bool: True if suspicious hidden file
        """
        return self._is_hidden_file(path)
    
    def is_suspicious_script(self, path: str) -> bool:
        """Public method to check if path is a suspicious script.
        
        Args:
            path: File path
            
        Returns:
            bool: True if suspicious script
        """
        return self._is_suspicious_script(path)


# =============================================================================
# Standalone usage example
# =============================================================================

def example_usage():
    """Example of how to use the FilesystemFeatureExtractor."""
    
    # Sample file access data
    sample_file_access = [
        {
            'pid': 1234,
            'process_name': 'bash',
            'file_path': '/tmp/malicious.sh',
            'access_mode': 'w'
        },
        {
            'pid': 1234,
            'process_name': 'bash',
            'file_path': '/dev/shm/exploit',
            'access_mode': 'w'
        },
        {
            'pid': 5678,
            'process_name': 'systemd',
            'file_path': '/etc/systemd/system/evil.service',
            'access_mode': 'r'
        },
        {
            'pid': 9012,
            'process_name': 'vim',
            'file_path': '/home/user/.bashrc',
            'access_mode': 'write'
        },
        {
            'pid': 9012,
            'process_name': 'vim',
            'file_path': '/home/user/.profile',
            'access_mode': 'r'
        },
        {
            'pid': 3456,
            'process_name': 'ssh-agent',
            'file_path': '/home/user/.ssh/authorized_keys',
            'access_mode': 'r'
        },
        {
            'pid': 3456,
            'process_name': 'sshd',
            'file_path': '/etc/ld.so.preload',
            'access_mode': 'r'
        },
        {
            'pid': 7890,
            'process_name': 'bash',
            'file_path': '/home/user/.secret_script.py',
            'access_mode': 'r'
        },
        {
            'pid': 7890,
            'process_name': 'cron',
            'file_path': '/var/spool/cron/crontabs/root',
            'access_mode': 'w'
        },
        {
            'pid': 1111,
            'process_name': 'python3',
            'file_path': '/tmp/backdoor.py',
            'access_mode': 'w'
        }
    ]
    
    sample_parsed_data = {
        'file_access': sample_file_access
    }
    
    # Initialize extractor
    extractor = FilesystemFeatureExtractor()
    
    # Extract features
    features = extractor.extract(sample_parsed_data)
    
    print("Filesystem Features Extracted:")
    print("-" * 40)
    for name, value in features.items():
        print(f"{name:35}: {value}")
    
    # Get suspicious files
    suspicious = extractor.get_suspicious_files(sample_file_access)
    
    print("\nSuspicious Files Detected:")
    print("-" * 40)
    for file_info in suspicious:
        print(f"\n📁 {file_info['path']}")
        print(f"   Process: {file_info['process_name']} (PID: {file_info['pid']})")
        print(f"   Access: {file_info['access_mode']}")
        print(f"   Reasons: {', '.join(file_info['reasons'])}")
    
    # Get summary
    summary = extractor.get_file_access_summary(sample_file_access)
    
    print("\nFile Access Summary:")
    print("-" * 40)
    print(f"Total files: {summary['total_files']}")
    print(f"Unique processes: {summary['unique_processes']}")
    print("\nSuspicious files summary:")
    for key, value in summary['suspicious_files'].items():
        print(f"  {key}: {value}")
    print("\nTop accessed directories:")
    for dir_path, count in summary['most_accessed_dirs']:
        print(f"  {dir_path}: {count} files")


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    example_usage()