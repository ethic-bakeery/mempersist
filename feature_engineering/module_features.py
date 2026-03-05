#!/usr/bin/env python3
"""Kernel module feature extraction module for MemPersist project.

This module extracts 8 kernel module-related features from parsed Volatility output
for memory forensics analysis and rootkit detection.
"""

import math
import logging
from collections import Counter
from typing import Dict, List, Set, Optional, Any, Tuple
import re

# Configure logging
logger = logging.getLogger(__name__)


class ModuleFeatureExtractor:
    """Extracts kernel module-related features from parsed Volatility data.
    
    This class computes 8 kernel module-based features used for detecting
    malicious kernel modules, rootkits, and kernel-level anomalies.
    """
    
    # Whitelist of legitimate kernel modules
    KNOWN_LEGITIMATE_MODULES = {
        # Filesystems
        "ext2", "ext3", "ext4", "xfs", "btrfs", "overlay", "overlayfs",
        "ntfs", "fat", "vfat", "msdos", "isofs", "udf", "fuse",
        "dm_mod", "dm_crypt", "dm_raid", "dm_thin_pool",
        
        # Hardware drivers
        "nvidia", "nvidia_drm", "nvidia_modeset", "nvidia_uvm",
        "nouveau", "amdgpu", "radeon", "i915", "intel",
        "bluetooth", "btusb", "btintel", "btrtl", "btbcm",
        "iwlwifi", "iwldvm", "iwlmvm", "ath9k", "ath10k",
        "e1000", "e1000e", "igb", "ixgbe", "vmxnet3", "virtio_net",
        "usb_storage", "uas", "xhci_hcd", "ehci_hcd", "ohci_hcd",
        
        # Network modules
        "iptable_filter", "iptable_nat", "iptable_mangle",
        "ip6table_filter", "ip6table_nat", "ip6table_mangle",
        "nf_conntrack", "nf_nat", "nf_tables", "nft_",
        "bridge", "br_netfilter", "tun", "tap", "veth",
        "openvswitch", "vxlan", "geneve",
        
        # Virtualization
        "vboxguest", "vboxsf", "vboxvideo",
        "vmw_vmci", "vmw_vsock_vmci_transport", "vmw_balloon",
        "kvm", "kvm_intel", "kvm_amd", "virtio", "virtio_ring",
        
        # Security
        "apparmor", "selinux", "smack", "tomoyo",
        "audit", "integrity", "cryptodev",
        
        # System
        "snd", "snd_hda_intel", "snd_hda_codec", "snd_hda_core",
        "usbhid", "hid", "evdev", "input", "joydev",
        "thermal", "processor", "button", "acpi",
        "loop", "squashfs", "overlay"
    }
    
    # Suspicious module name patterns (indicative of rootkits/malware)
    SUSPICIOUS_NAME_PATTERNS = [
        r'rootkit', r'backdoor', r'hide', r'stealth',
        r'keylog', r'sniffer', r'capture', r'inject',
        r'^mod_', r'^sys_', r'^kmod_', r'^hidden',
        r'\d{5,}',  # Contains 5+ digits
        r'^[a-f0-9]{16,}$'  # Looks like hash
    ]
    
    # Suspicious path patterns
    SUSPICIOUS_PATH_PATTERNS = [
        '/tmp', '/dev/shm', '/var/tmp', '/home', '/root',
        '/run/user', '/mnt', '/media', '/opt/backdoor',
        '/usr/local/evil', '/lib/modules/.*/extra/evil',
        '/var/www/html', '/var/lib/mysql/backdoor'
    ]
    
    # Indicators of unsigned modules in used_by field
    UNSIGNED_INDICATORS = ['(P)', 'unsigned', 'tainted', 'O', 'OE']
    
    def __init__(self):
        """Initialize the module feature extractor."""
        self._compiled_name_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.SUSPICIOUS_NAME_PATTERNS
        ]
        self._compiled_path_patterns = [
            re.compile(p) for p in self.SUSPICIOUS_PATH_PATTERNS
        ]
        logger.debug(f"ModuleFeatureExtractor initialized with {len(self.KNOWN_LEGITIMATE_MODULES)} known modules")
    
    def extract(self, parsed_data: Dict[str, Any]) -> Dict[str, float]:
        """Extract all 8 kernel module features from parsed Volatility data.
        
        Args:
            parsed_data: Dictionary containing parsed Volatility data from
                        parse_outputs.py. Expected to have keys:
                        'kernel_modules' (from lsmod), 'afinfo_anomalies',
                        'syscall_anomalies'
        
        Returns:
            Dict[str, float]: Dictionary mapping feature names to computed values.
                             All features are numeric (int or float).
        """
        # Initialize features dictionary with defaults
        features = {
            'loaded_module_count': 0,
            'module_from_tmp': 0,
            'module_from_home': 0,
            'module_from_root_home': 0,
            'unsigned_module_count': 0,
            'recently_loaded_module_count': 0,
            'module_name_entropy_avg': 0.0,
            'hidden_module_count': 0
        }
        
        try:
            # Extract modules from parsed data
            modules = parsed_data.get('kernel_modules', [])
            
            # Feature 1: Total module count
            features['loaded_module_count'] = len(modules)
            
            if not modules:
                logger.debug("No kernel modules found in parsed_data")
                # Still check for hidden modules from anomalies
                features['hidden_module_count'] = self._count_hidden_modules(parsed_data)
                return features
            
            # Feature 2-4: Modules from suspicious paths
            tmp_modules, home_modules, root_home_modules = self._analyze_module_paths(modules)
            features['module_from_tmp'] = tmp_modules
            features['module_from_home'] = home_modules
            features['module_from_root_home'] = root_home_modules
            
            # Feature 5: Unsigned modules
            features['unsigned_module_count'] = self._count_unsigned_modules(modules)
            
            # Feature 6: Recently loaded modules
            features['recently_loaded_module_count'] = self._count_recently_loaded(modules)
            
            # Feature 7: Module name entropy
            features['module_name_entropy_avg'] = self._compute_avg_name_entropy(modules)
            
            # Feature 8: Hidden modules from anomalies
            features['hidden_module_count'] = self._count_hidden_modules(parsed_data)
            
            logger.debug(f"Extracted {len([v for v in features.values() if v > 0])} non-zero features")
            
        except Exception as e:
            logger.error(f"Error extracting module features: {e}", exc_info=True)
        
        return features
    
    # =========================================================================
    # Core Feature Computation Methods
    # =========================================================================
    
    def _analyze_module_paths(self, modules: List[Dict]) -> Tuple[int, int, int]:
        """Analyze module paths for suspicious locations.
        
        Args:
            modules: List of kernel module dictionaries from lsmod
            
        Returns:
            Tuple[int, int, int]: (count_from_tmp, count_from_home, count_from_root_home)
        """
        tmp_count = 0
        home_count = 0
        root_home_count = 0
        
        for module in modules:
            path = module.get('path', '')
            name = module.get('name', '')
            
            if not path:
                # For built-in modules, path might be empty - check name for clues
                if any(pattern in name.lower() for pattern in ['evil', 'backdoor', 'rootkit']):
                    logger.debug(f"Suspicious built-in module name: {name}")
                continue
            
            # Check for tmp paths
            if any(p in path for p in ['/tmp', '/dev/shm', '/var/tmp']):
                tmp_count += 1
                logger.debug(f"Module from tmp path: {name} at {path}")
            
            # Check for home paths
            if path.startswith('/home/'):
                home_count += 1
                logger.debug(f"Module from home: {name} at {path}")
            
            # Check for root home
            if path.startswith('/root/'):
                root_home_count += 1
                logger.debug(f"Module from root home: {name} at {path}")
            
            # Additional suspicious path checks
            if self._is_suspicious_path(path):
                logger.debug(f"Suspicious module path: {name} at {path}")
        
        return tmp_count, home_count, root_home_count
    
    def _count_unsigned_modules(self, modules: List[Dict]) -> int:
        """Count modules that appear to be unsigned/proprietary.
        
        Args:
            modules: List of kernel module dictionaries from lsmod
            
        Returns:
            int: Number of unsigned modules
        """
        unsigned_count = 0
        
        for module in modules:
            used_by = module.get('used_by', [])
            name = module.get('name', '')
            path = module.get('path', '')
            
            # Check used_by field for unsigned indicators
            used_by_str = ' '.join(str(u) for u in used_by)
            if any(indicator in used_by_str for indicator in self.UNSIGNED_INDICATORS):
                unsigned_count += 1
                logger.debug(f"Unsigned module (used_by): {name} - {used_by_str}")
                continue
            
            # Check path for unsigned indicators
            if any(indicator in path.lower() for indicator in ['unsigned', 'tainted']):
                unsigned_count += 1
                logger.debug(f"Unsigned module (path): {name} at {path}")
                continue
            
            # Check if module name suggests external module
            if self._is_external_module_name(name):
                unsigned_count += 1
                logger.debug(f"External module name: {name}")
        
        return unsigned_count
    
    def _count_recently_loaded(self, modules: List[Dict]) -> int:
        """Count recently loaded modules (top 3 in lsmod output).
        
        In lsmod output, modules are typically listed in reverse chronological order
        (newest first). The top 3 modules are considered "recently loaded".
        
        Args:
            modules: List of kernel module dictionaries from lsmod
            
        Returns:
            int: Number of recently loaded modules (max 3)
        """
        # Take first 3 modules as "recent"
        recent_modules = modules[:3]
        
        # Filter out known legitimate modules that might be loaded at boot
        count = 0
        for module in recent_modules:
            name = module.get('name', '')
            
            # Check if this is a suspicious recent module
            if not self._is_whitelisted_module(name):
                count += 1
                logger.debug(f"Recently loaded suspicious module: {name}")
        
        return count
    
    def _compute_avg_name_entropy(self, modules: List[Dict]) -> float:
        """Compute average Shannon entropy of module names.
        
        High entropy suggests obfuscated/random module names.
        
        Args:
            modules: List of kernel module dictionaries from lsmod
            
        Returns:
            float: Average name entropy
        """
        entropies = []
        
        for module in modules:
            name = module.get('name', '')
            if name and len(name) > 3:  # Skip very short names
                entropy = self._compute_entropy(name)
                entropies.append(entropy)
                
                # Log high entropy modules
                if entropy > 4.0:
                    logger.debug(f"High entropy module name: {name} (entropy={entropy:.2f})")
        
        if not entropies:
            return 0.0
        
        return sum(entropies) / len(entropies)
    
    def _count_hidden_modules(self, parsed_data: Dict[str, Any]) -> int:
        """Count hidden modules from anomaly checks.
        
        Args:
            parsed_data: Parsed volatility data containing anomalies
            
        Returns:
            int: Number of hidden module indicators
        """
        hidden_count = 0
        
        # Check afinfo anomalies (network hook detection)
        afinfo_anomalies = parsed_data.get('afinfo_anomalies', [])
        for anomaly in afinfo_anomalies:
            # Each anomaly could indicate a hidden network hook
            if anomaly.get('type') == 'afinfo_hook':
                hidden_count += 1
                logger.debug(f"afinfo anomaly: {anomaly.get('description')}")
        
        # Check syscall anomalies (syscall table hooking)
        syscall_anomalies = parsed_data.get('syscall_anomalies', [])
        for anomaly in syscall_anomalies:
            # Each anomaly could indicate syscall hooking
            if anomaly.get('type') == 'syscall_hook':
                hidden_count += 1
                logger.debug(f"syscall anomaly: {anomaly.get('description')}")
        
        # Additional checks for module hiding indicators
        modules = parsed_data.get('kernel_modules', [])
        modules_by_name = {m.get('name'): m for m in modules if m.get('name')}
        
        # Check for modules with suspicious names that might be hidden
        for module_name, module in modules_by_name.items():
            # Check if module appears to be trying to hide
            if any(pattern in module_name.lower() for pattern in ['hide', 'stealth', 'invis']):
                hidden_count += 1
                logger.debug(f"Potentially hiding module: {module_name}")
        
        return hidden_count
    
    # =========================================================================
    # Helper Functions
    # =========================================================================
    
    def _compute_entropy(self, text: str) -> float:
        """Compute Shannon entropy of a string.
        
        Args:
            text: Input string
            
        Returns:
            float: Entropy in bits (0 to ~8 for ASCII)
        """
        if not text or len(text) < 2:
            return 0.0
        
        # Count character frequencies
        freq = Counter(text)
        
        # Calculate entropy: -sum(p * log2(p))
        entropy = 0.0
        length = len(text)
        
        for count in freq.values():
            p = count / length
            entropy -= p * math.log2(p)
        
        return entropy
    
    def _is_suspicious_path(self, path: str) -> bool:
        """Check if a module path is suspicious.
        
        Args:
            path: Module file path
            
        Returns:
            bool: True if path is suspicious
        """
        if not path:
            return False
        
        path_lower = path.lower()
        
        # Check against suspicious patterns
        for pattern in self._compiled_path_patterns:
            if pattern.search(path_lower):
                return True
        
        # Check for unusual locations
        unusual_locations = [
            '/.hidden/', '/.cache/', '/.config/', '/.local/',
            '/var/www/', '/var/lib/', '/opt/evil/', '/usr/lib/debug/',
            '/lib/modules/.*/extra/evil', '/usr/local/src/'
        ]
        
        for location in unusual_locations:
            if re.search(location, path_lower):
                return True
        
        return False
    
    def _is_whitelisted_module(self, name: str) -> bool:
        """Check if a module name is in the whitelist of legitimate modules.
        
        Args:
            name: Module name
            
        Returns:
            bool: True if module is whitelisted
        """
        if not name:
            return False
        
        # Check exact match
        if name in self.KNOWN_LEGITIMATE_MODULES:
            return True
        
        # Check prefix matches (for modules like nvidia_*)
        for known in self.KNOWN_LEGITIMATE_MODULES:
            if name.startswith(known + '_') or name.startswith(known + '-') or known.startswith(name + '_'):
                # Check if it's a variant of a known module
                return True
        
        # Check if it's a known kernel subsystem module
        common_prefixes = ['hid_', 'usb_', 'snd_', 'input_', 'evdev_', 'acpi_', 'pci_', 'scsi_']
        if any(name.startswith(prefix) for prefix in common_prefixes):
            return True
        
        return False
    
    def _is_external_module_name(self, name: str) -> bool:
        """Check if module name suggests it's external/unsigned.
        
        Args:
            name: Module name
            
        Returns:
            bool: True if name suggests external module
        """
        if not name:
            return False
        
        # Check for suspicious patterns
        for pattern in self._compiled_name_patterns:
            if pattern.search(name):
                return True
        
        # Check for random-looking names (high entropy but not too long)
        if len(name) > 8 and self._compute_entropy(name) > 4.5:
            return True
        
        # Check for names with many digits
        digit_ratio = sum(c.isdigit() for c in name) / len(name)
        if digit_ratio > 0.4:
            return True
        
        # Check for names that are mostly uppercase (rare in kernel modules)
        upper_ratio = sum(c.isupper() for c in name) / len(name)
        if upper_ratio > 0.7 and len(name) > 4:
            return True
        
        return False
    
    def _get_used_by_list(self, used_by: Any) -> List[str]:
        """Convert used_by field to list of strings.
        
        Args:
            used_by: Raw used_by field (could be string, list, or None)
            
        Returns:
            List[str]: Normalized list of used_by entries
        """
        if not used_by:
            return []
        
        if isinstance(used_by, str):
            # Split by comma and clean up
            return [item.strip() for item in used_by.split(',') if item.strip()]
        
        if isinstance(used_by, list):
            return [str(item).strip() for item in used_by if item]
        
        return [str(used_by)]
    
    def get_module_summary(self, modules: List[Dict]) -> Dict[str, Any]:
        """Generate a summary of kernel modules.
        
        Args:
            modules: List of kernel module dictionaries
            
        Returns:
            Dict: Summary statistics
        """
        if not modules:
            return {'total': 0, 'whitelisted': 0, 'suspicious': 0}
        
        # Count by category
        whitelisted = sum(1 for m in modules if self._is_whitelisted_module(m.get('name', '')))
        suspicious_names = sum(1 for m in modules if self._is_external_module_name(m.get('name', '')))
        
        # Get top modules by size
        modules_with_size = [(m.get('name', ''), m.get('size', 0)) for m in modules]
        modules_with_size.sort(key=lambda x: x[1], reverse=True)
        
        return {
            'total': len(modules),
            'whitelisted': whitelisted,
            'suspicious_names': suspicious_names,
            'unsigned': self._count_unsigned_modules(modules),
            'largest_modules': modules_with_size[:5],
            'modules_by_path': {
                'tmp': self._analyze_module_paths(modules)[0],
                'home': self._analyze_module_paths(modules)[1],
                'root_home': self._analyze_module_paths(modules)[2]
            }
        }
    
    def is_suspicious_module(self, module: Dict) -> Tuple[bool, List[str]]:
        """Check if a module is suspicious and return reasons.
        
        Args:
            module: Module dictionary
            
        Returns:
            Tuple[bool, List[str]]: (is_suspicious, list of reasons)
        """
        reasons = []
        name = module.get('name', '')
        path = module.get('path', '')
        used_by = module.get('used_by', [])
        
        # Check name
        if self._is_external_module_name(name):
            reasons.append(f"Suspicious module name: {name}")
        
        # Check path
        if path and self._is_suspicious_path(path):
            reasons.append(f"Suspicious path: {path}")
        
        # Check unsigned
        used_by_str = ' '.join(str(u) for u in used_by)
        if any(indicator in used_by_str for indicator in self.UNSIGNED_INDICATORS):
            reasons.append("Unsigned module indicator in used_by")
        
        # Check if not whitelisted
        if not self._is_whitelisted_module(name):
            reasons.append(f"Module not in whitelist: {name}")
        
        return len(reasons) > 0, reasons


# =============================================================================
# Standalone usage example
# =============================================================================

def example_usage():
    """Example of how to use the ModuleFeatureExtractor."""
    import json
    
    # Sample kernel modules for testing
    sample_modules = [
        {
            'name': 'ext4',
            'size': 131072,
            'load_address': '0xffffffffc0000000',
            'used_by': ['-'],
            'path': '/lib/modules/5.4.0/kernel/fs/ext4/ext4.ko'
        },
        {
            'name': 'nvidia',
            'size': 24576000,
            'load_address': '0xffffffffc0200000',
            'used_by': ['nvidia_modeset', 'nvidia_drm'],
            'path': '/usr/lib/nvidia/nvidia.ko'
        },
        {
            'name': 'xK9mP2',  # Suspicious random name
            'size': 4096,
            'load_address': '0xffffffffc2000000',
            'used_by': ['(P)'],  # Unsigned indicator
            'path': '/tmp/evil.ko'  # Suspicious path
        },
        {
            'name': 'bluetooth',
            'size': 532480,
            'load_address': '0xffffffffc0800000',
            'used_by': ['btusb', 'btintel'],
            'path': '/lib/modules/5.4.0/kernel/net/bluetooth/bluetooth.ko'
        }
    ]
    
    # Sample anomalies
    sample_anomalies = {
        'afinfo_anomalies': [
            {
                'type': 'afinfo_hook',
                'description': 'Network hook detected in TCP protocol',
                'severity': 'high'
            }
        ],
        'syscall_anomalies': [
            {
                'type': 'syscall_hook',
                'description': 'Syscall table entry modified for sys_open',
                'severity': 'high'
            }
        ]
    }
    
    sample_parsed_data = {
        'kernel_modules': sample_modules,
        **sample_anomalies
    }
    
    # Initialize extractor
    extractor = ModuleFeatureExtractor()
    
    # Extract features
    features = extractor.extract(sample_parsed_data)
    
    print("Kernel Module Features Extracted:")
    print("-" * 40)
    for name, value in features.items():
        print(f"{name:30}: {value}")
    
    # Check specific modules
    print("\nModule Suspiciousness Check:")
    print("-" * 40)
    for module in sample_modules:
        is_suspicious, reasons = extractor.is_suspicious_module(module)
        status = "⚠️ SUSPICIOUS" if is_suspicious else "✓ LEGITIMATE"
        print(f"\n{module['name']}: {status}")
        if reasons:
            for reason in reasons:
                print(f"  • {reason}")
    
    # Show summary
    summary = extractor.get_module_summary(sample_modules)
    print("\nModule Summary:")
    print("-" * 40)
    for key, value in summary.items():
        if key != 'largest_modules':
            print(f"{key:20}: {value}")


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    example_usage()