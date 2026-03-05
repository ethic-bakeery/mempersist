"""Configuration constants for MemPersist cybersecurity ML project.

This module contains all path definitions and configuration constants
used throughout the MemPersist memory forensics ML system.
"""

from pathlib import Path

# =============================================================================
# Base Directory Configuration
# =============================================================================

# Project root directory - resolves to the parent directory of this config file
BASE_DIR = Path(__file__).parent.absolute()


# =============================================================================
# Data Directory Structure
# =============================================================================

# Main data directory containing all datasets and outputs
DATA_DIR = BASE_DIR / "data"

# Raw memory dump directories
RAW_MEMORY_DIR = DATA_DIR / "raw_memory"                    # Root directory for all .lime files
CLEAN_BASELINE_DIR = RAW_MEMORY_DIR / "clean_baseline"      # 30 clean baseline memory samples
CONTROLLED_INFECTED_DIR = RAW_MEMORY_DIR / "controlled_infected"  # 20 controlled infected samples
PROGRESSIVE_INFECTED_DIR = RAW_MEMORY_DIR / "progressive_infected"  # 30 progressive infected samples

# Volatility plugin output directory - JSON outputs per sample
VOLATILITY_OUTPUT_DIR = DATA_DIR / "volatility_output"      # Organized by sample ID

# Metadata directory - sample labels and ground truth information
METADATA_DIR = DATA_DIR / "metadata"                        # JSON files with sample metadata

# Features directory - extracted features at various stages
FEATURES_DIR = DATA_DIR / "features"                        # Raw, engineered, and final features CSV files

# Processed data directory - train/validation/test splits
PROCESSED_DIR = DATA_DIR / "processed"                      # X_train, X_val, X_test, y_train, etc.

# Trained models directory
MODELS_DIR = BASE_DIR / "models"                             # Saved model files and artifacts


# =============================================================================
# Volatility 3 Plugin Configuration
# =============================================================================

# Complete list of Volatility 3 plugins to run on each memory sample
# These plugins cover process, network, module, filesystem, and kernel forensics
VOLATILITY_PLUGINS = [
    "linux.pslist.PsList",           # Process list - running processes
    "linux.pstree.PsTree",            # Process tree - parent-child relationships
    "linux.psaux.PsAux",              # Process arguments - command line arguments
    "linux.netstat.Netstat",           # Network connections - active network connections
    "linux.sockstat.Sockstat",         # Socket statistics - socket information
    "linux.lsmod.Lsmod",               # Loaded kernel modules
    "linux.bash.Bash",                 # Bash command history
    "linux.enumerate_files.Enumerate_Files",  # File system enumeration
    "linux.mount.Mount",               # Mounted file systems
    "linux.check_afinfo.Check_afinfo", # Network protocol operations verification
    "linux.check_syscall.Check_syscall" # System call table verification
]


# =============================================================================
# Feature Engineering Configuration
# =============================================================================

# Feature categories and their expected feature counts
# These counts help validate feature extraction completeness
FEATURE_CATEGORIES = {
    "process": 18,      # Process-related features (count, anomalies, hidden processes)
    "network": 12,      # Network-related features (connections, ports, IPs)
    "module": 8,        # Kernel module features (loaded modules, suspicious modules)
    "filesystem": 10,   # Filesystem features (open files, mounts, file operations)
    "behavioral": 15    # Behavioral indicators (persistence, execution patterns)
}


# =============================================================================
# Suspicious Artifact Detection
# =============================================================================

# Common paths where malware tends to drop or execute files
# These directories often have lax permissions or are used for temporary storage
SUSPICIOUS_PATHS = [
    "/tmp",             # Temporary directory - common for droppers
    "/dev/shm",         # Shared memory - can execute from memory
    "/var/tmp",         # Persistent temporary files
    "/run"              # Runtime data - sometimes abused by malware
]

# Known backdoor and C2 communication ports
# These ports are commonly used by malware for reverse shells and backdoors
SUSPICIOUS_PORTS = [
    4444,    # Metasploit default reverse shell
    1337,    # Leet speak - common hacker port
    31337,   # Elite - common backdoor port
    8080,    # HTTP proxy - often used for tunneling
    8443,    # Alternative HTTPS - used for covert channels
    9001,    # Tor network port
    6666,    # IRC - often used for botnet C2
    5555     # Android ADB - also used by some malware
]

# RFC 1918 private IP address ranges
# Used to identify internal vs external network communication
RFC1918_RANGES = [
    "10.0.0.0/8",       # Class A private network
    "172.16.0.0/12",    # Class B private network
    "192.168.0.0/16"    # Class C private network
]


# =============================================================================
# Persistence Techniques (MITRE ATT&CK)
# =============================================================================

# Mapping of Linux persistence techniques to MITRE ATT&CK IDs
# These techniques are commonly used by malware to maintain persistence
PERSISTENCE_TECHNIQUES = {
    "cron_jobs": "T1053.003",           # Scheduled tasks/cron jobs
    "systemd_services": "T1543.002",     # Systemd service creation
    "rc_scripts": "T1037",               # RC script modification
    "ld_preload": "T1574.006",           # LD_PRELOAD hijacking
    "profile_d": "T1546.004",            # /etc/profile.d scripts
    "bashrc": "T1546.004",                # .bashrc modifications
    "ssh_keys": "T1098.004",             # SSH authorized_keys
    "webshell": "T1505.003",              # Web shells
    "kernel_modules": "T1547.006",        # Loadable kernel modules
    "xdg_autostart": "T1547.001",         # XDG autostart entries
    "pam_modules": "T1556.003",           # PAM module modifications
    "binaries": "T1036"                   # Masquerading as system binaries
}


# =============================================================================
# Model Names
# =============================================================================

# Names of all ML models used in the project
MODEL_NAMES = [
    "random_forest",      # Random Forest classifier
    "xgboost",            # XGBoost gradient boosting
    "svm",                # Support Vector Machine
    "neural_network",     # Deep Neural Network
    "ensemble"            # Ensemble of all models
]


# =============================================================================
# Data Splitting Configuration
# =============================================================================

# Random seed for reproducibility across all random operations
RANDOM_STATE = 42

# Proportion of data to use for testing (15%)
TEST_SIZE = 0.15

# Proportion of training data to use for validation (15% of total)
# Note: Validation set is taken from the remaining data after test split
VAL_SIZE = 0.15


# =============================================================================
# Feature Selection Thresholds
# =============================================================================

# Correlation threshold for removing highly correlated features
# Features with correlation > 0.95 will be considered for removal
CORRELATION_THRESHOLD = 0.95

# Variance threshold for removing low-variance features
# Features with variance < 0.01 will be removed as they provide little information
VARIANCE_THRESHOLD = 0.01