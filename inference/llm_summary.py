#!/usr/bin/env python3
"""LLM-powered summary generator for MemPersist project.

This module generates AI-powered explanations for persistence detections
using Google's Gemini API, providing technical insights about malware findings.
"""

import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import os
import json

import google.generativeai as genai
from dotenv import load_dotenv
from tenacity import (
    retry, stop_after_attempt, wait_exponential,
    retry_if_exception_type, before_sleep_log
)
import requests.exceptions

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("mempersist.llm_summary")

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
try:
    from config import LLM_CONFIG
except ImportError:
    LLM_CONFIG = {
        "MODEL": "gemini-1.5-flash",
        "TEMPERATURE": 0.3,
        "MAX_TOKENS": 200,
        "TOP_P": 0.8,
        "TOP_K": 40
    }
    logger.warning("Using default LLM config")

# Load environment variables
load_dotenv()

# Feature interpretations for human-readable explanations
FEATURE_INTERPRETATIONS = {
    # Process features
    "total_process_count": "total number of running processes",
    "root_process_count": "processes running with root privileges",
    "user_process_count": "processes running as non-root users",
    "orphaned_process_count": "processes whose parent has terminated",
    "processes_from_tmp": "processes executing from temporary directories",
    "processes_from_home": "processes executing from user home directories",
    "systemd_child_count": "unexpected systemd service children",
    "cron_child_count": "processes spawned by cron",
    "bash_child_count": "processes spawned by bash/shell",
    "max_process_tree_depth": "maximum depth of process tree",
    "processes_with_suspicious_names": "processes with suspicious/random names",
    "processes_with_network": "processes with active network connections",
    "short_lived_process_count": "short-lived processes (less than 5 minutes)",
    "long_running_process_count": "long-running processes (more than 24 hours)",
    "process_cmdline_length_avg": "average command line length",
    "process_cmdline_length_max": "maximum command line length",
    "hidden_process_count": "processes hidden from process listing",
    "process_name_entropy_avg": "average randomness in process names",
    
    # Network features
    "listening_port_count": "open listening ports",
    "established_connection_count": "established network connections",
    "external_connection_count": "connections to external IP addresses",
    "listening_ports_high": "listening ports above 1024 (user space)",
    "suspicious_ports_count": "backdoor/C2 listening ports detected",
    "connection_per_process_ratio": "average connections per process",
    "processes_listening_count": "processes with listening ports",
    "ssh_connection_count": "SSH connections detected",
    "local_connection_count": "connections to localhost (potential C2)",
    "unusual_protocol_count": "non-TCP/UDP network protocols",
    "network_ip_entropy": "randomness in destination IPs (beaconing)",
    "processes_with_network_ratio": "percentage of processes with network activity",
    
    # Module features
    "loaded_module_count": "loaded kernel modules",
    "module_from_tmp": "kernel modules loaded from temporary directories",
    "module_from_home": "kernel modules loaded from home directories",
    "module_from_root_home": "kernel modules loaded from root's home",
    "unsigned_module_count": "unsigned kernel modules",
    "recently_loaded_module_count": "recently loaded kernel modules",
    "module_name_entropy_avg": "randomness in module names",
    "hidden_module_count": "hidden kernel modules",
    
    # Filesystem features
    "tmp_file_count": "files in temporary directories",
    "dev_shm_file_count": "files in /dev/shm (memory-backed)",
    "systemd_unit_file_count": "systemd unit files",
    "cron_file_count": "cron job files",
    "bashrc_modification_indicator": ".bashrc modifications",
    "profile_modification_indicator": ".profile modifications",
    "ssh_key_file_count": "SSH key files accessed",
    "ld_preload_file_exists": "LD_PRELOAD configuration detected",
    "hidden_file_count": "hidden files",
    "recent_file_creation_count": "recent suspicious file creations",
    
    # Behavioral features
    "bash_history_length": "bash history size",
    "bash_history_suspicious_commands": "suspicious commands in bash history",
    "ld_preload_env_detected": "LD_PRELOAD environment variable detected",
    "ld_library_path_modified": "LD_LIBRARY_PATH pointing to suspicious locations",
    "suid_binary_count": "unknown SUID binaries",
    "scheduled_task_exists": "scheduled tasks detected",
    "systemd_user_service_count": "user-level systemd services",
    "systemd_service_recent_start": "recently started systemd services",
    "ssh_agent_forwarding_detected": "SSH agent forwarding detected",
    "environment_variable_count_avg": "average environment variables",
    "unusual_environment_variable_count": "unusual environment variables",
    "shell_history_gaps": "bash history gaps or clearing",
    "recently_modified_binary_count": "recently modified system binaries",
    "rootkit_signature_count": "rootkit indicators",
    "boot_time_anomaly": "boot configuration anomalies"
}


class GeminiSummaryGenerator:
    """Generates AI-powered summaries of malware detections using Gemini."""
    
    # API retry configuration
    MAX_RETRIES = 3
    INITIAL_RETRY_DELAY = 1.0
    MAX_RETRY_DELAY = 10.0
    
    # Rate limiting
    MIN_REQUEST_INTERVAL = 1.0  # seconds between requests
    
    def __init__(self):
        """Initialize the Gemini API client with configuration."""
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            logger.error("GEMINI_API_KEY not found in environment variables")
            logger.warning("LLM summaries will use fallback messages")
            self.api_available = False
            return
        
        try:
            # Configure Gemini
            genai.configure(api_key=self.api_key)
            
            # Set generation config
            self.generation_config = {
                "temperature": LLM_CONFIG.get("TEMPERATURE", 0.3),
                "max_output_tokens": LLM_CONFIG.get("MAX_TOKENS", 200),
                "top_p": LLM_CONFIG.get("TOP_P", 0.8),
                "top_k": LLM_CONFIG.get("TOP_K", 40)
            }
            
            # Initialize model
            model_name = LLM_CONFIG.get("MODEL", "gemini-1.5-flash")
            self.model = genai.GenerativeModel(
                model_name=model_name,
                generation_config=self.generation_config
            )
            
            self.api_available = True
            self.last_request_time = 0
            logger.info(f"GeminiSummaryGenerator initialized with model {model_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Gemini API: {e}")
            self.api_available = False
    
    def _rate_limit(self):
        """Implement rate limiting between API calls."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.MIN_REQUEST_INTERVAL:
            sleep_time = self.MIN_REQUEST_INTERVAL - time_since_last
            logger.debug(f"Rate limiting: sleeping {sleep_time:.2f}s")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((
            Exception  # Catch all exceptions during retry
        )),
        before_sleep=before_sleep_log(logger, logging.DEBUG)
    )
    def _call_gemini_api(self, prompt: str) -> str:
        """Make API call to Gemini with retry logic.
        
        Args:
            prompt: Prompt to send to Gemini
            
        Returns:
            str: Response text
            
        Raises:
            Exception: If API call fails after retries
        """
        if not self.api_available:
            raise Exception("Gemini API not available")
        
        self._rate_limit()
        
        logger.debug(f"Sending prompt to Gemini: {prompt[:100]}...")
        
        try:
            response = self.model.generate_content(prompt)
            
            if not response.text:
                raise Exception("Empty response from Gemini")
            
            logger.debug(f"Received response: {response.text[:100]}...")
            return response.text.strip()
            
        except Exception as e:
            logger.warning(f"Gemini API call failed: {e}")
            raise
    
    def _get_fallback_summary(self, detection: Dict) -> str:
        """Generate a fallback summary when API is unavailable.
        
        Args:
            detection: Detection result dictionary
            
        Returns:
            str: Fallback summary
        """
        technique = detection.get('technique_name', 'unknown technique')
        confidence = detection.get('confidence', 0)
        
        fallbacks = {
            'cron_jobs': f"Cron job persistence detected (confidence: {confidence}%). "
                         f"Attacker likely established persistence via scheduled tasks. "
                         f"Review /etc/cron* and user crontabs immediately.",
            
            'systemd_services': f"Systemd service persistence detected (confidence: {confidence}%). "
                               f"Malicious service installed for automatic execution. "
                               f"Inspect /etc/systemd/system/ and user systemd directories.",
            
            'ld_preload': f"LD_PRELOAD persistence detected (confidence: {confidence}%). "
                         f"Attacker hijacking library calls for stealth. "
                         f"Check /etc/ld.so.preload and environment variables.",
            
            'bashrc': f"Shell initialization file modified (confidence: {confidence}%). "
                     f"Attacker achieving persistence through user shell startup. "
                     f"Review .bashrc, .profile, and other shell configs.",
            
            'kernel_module': f"Kernel module rootkit detected (confidence: {confidence}%). "
                            f"Attacker operating at ring-0 with full system access. "
                            f"Immediate system rebuild recommended."
        }
        
        # Return specific fallback if available
        for key, message in fallbacks.items():
            if key in technique.lower():
                return message
        
        # Generic fallback
        return f"Persistence mechanism detected: {technique} (confidence: {confidence}%). " \
               f"Investigate system for malware persistence indicators."
    
    def format_features_for_prompt(self, features: List[Dict]) -> str:
        """Format top features with interpretations for the prompt.
        
        Args:
            features: List of feature dictionaries with 'name', 'value', and 'severity'
            
        Returns:
            str: Formatted feature list
        """
        if not features:
            return "No specific features triggered this detection."
        
        formatted = []
        for feature in features[:5]:  # Only top 5
            name = feature.get('name', 'unknown')
            value = feature.get('value', 0)
            severity = feature.get('severity', 'MEDIUM')
            
            # Get human-readable interpretation
            interpretation = FEATURE_INTERPRETATIONS.get(
                name, 
                f"abnormal {name.replace('_', ' ')}"
            )
            
            # Format with severity indicator
            if severity == 'HIGH':
                formatted.append(f"- {name}: {value} (HIGH - {interpretation})")
            elif severity == 'MEDIUM':
                formatted.append(f"- {name}: {value} (MEDIUM - {interpretation})")
            else:
                formatted.append(f"- {name}: {value} (LOW - {interpretation})")
        
        return "\n".join(formatted)
    
    def generate_summary(self, detection_result: Dict, top_features: List[Dict]) -> str:
        """Generate a single summary for a detection result.
        
        Args:
            detection_result: Dictionary containing detection details
            top_features: List of top features with their values and severity
            
        Returns:
            str: Generated summary or fallback
        """
        if not self.api_available:
            logger.warning("Gemini API not available, using fallback")
            return self._get_fallback_summary(detection_result)
        
        # Extract detection details
        technique = detection_result.get('technique_name', 'Unknown Technique')
        confidence = detection_result.get('confidence', 0)
        executable = detection_result.get('executable_path', 'unknown')
        
        # Format features
        feature_text = self.format_features_for_prompt(top_features)
        
        # Build prompt exactly as specified
        prompt = f"""You are a cybersecurity analyst reviewing a Linux memory forensics report. Provide a concise 2-3 sentence technical summary of this finding.
Detection: {technique}
Confidence: {confidence}%
Executable: {executable}
Top memory artifacts that triggered this alert:
{feature_text}
Write a technical summary explaining:

Why this is suspicious
What the attacker likely achieved
Recommended immediate action

Keep it under 60 words. Be direct and technical."""
        
        try:
            # Call API with retry
            summary = self._call_gemini_api(prompt)
            return summary
            
        except Exception as e:
            logger.error(f"Failed to generate summary after {self.MAX_RETRIES} attempts: {e}")
            return self._get_fallback_summary(detection_result)
    
    def generate_batch_summary(self, results: List[Tuple[Dict, List[Dict]]]) -> List[str]:
        """Generate summaries for multiple detections.
        
        Args:
            results: List of tuples (detection_result, top_features)
            
        Returns:
            List[str]: List of generated summaries
        """
        summaries = []
        
        for i, (detection_result, top_features) in enumerate(results):
            logger.info(f"Generating summary {i+1}/{len(results)}: {detection_result.get('technique_name', 'unknown')}")
            
            summary = self.generate_summary(detection_result, top_features)
            summaries.append(summary)
            
            # Add delay between requests (rate limiting)
            if i < len(results) - 1:  # Don't sleep after last
                time.sleep(self.MIN_REQUEST_INTERVAL)
        
        return summaries
    
    def test_connection(self) -> bool:
        """Test the API connection with a simple prompt.
        
        Returns:
            bool: True if connection successful
        """
        if not self.api_available:
            return False
        
        try:
            response = self._call_gemini_api(
                "Respond with only the word 'OK' if you can read this."
            )
            return response.strip() == "OK"
        except:
            return False


def extract_top_features(
    detection_result: Dict,
    all_features: Dict[str, float],
    thresholds: Dict[str, float]
) -> List[Dict]:
    """Extract and rank top features that triggered detection.
    
    Args:
        detection_result: Detection result dictionary
        all_features: All feature values
        thresholds: Feature thresholds for severity
        
    Returns:
        List[Dict]: Top features with name, value, severity
    """
    # Get features relevant to this detection
    relevant_features = detection_result.get('relevant_features', [])
    
    # If no relevant features specified, use all features
    if not relevant_features:
        relevant_features = list(all_features.keys())
    
    top_features = []
    for feature in relevant_features:
        if feature in all_features:
            value = all_features[feature]
            threshold = thresholds.get(feature, 0)
            
            # Determine severity
            if value > threshold * 2:
                severity = 'HIGH'
            elif value > threshold:
                severity = 'MEDIUM'
            else:
                severity = 'LOW'
            
            top_features.append({
                'name': feature,
                'value': value,
                'severity': severity,
                'threshold': threshold
            })
    
    # Sort by value (highest first)
    top_features.sort(key=lambda x: x['value'], reverse=True)
    
    return top_features


def main():
    """Test the summary generator with example data."""
    # Example detection result
    example_detection = {
        'technique_name': 'cron_jobs',
        'confidence': 85,
        'executable_path': '/tmp/.hidden/malware',
        'relevant_features': [
            'cron_file_count',
            'bash_history_suspicious_commands',
            'processes_from_tmp',
            'ld_preload_detected'
        ]
    }
    
    example_features = {
        'cron_file_count': 3,
        'bash_history_suspicious_commands': 2,
        'processes_from_tmp': 5,
        'ld_preload_detected': 1,
        'suspicious_ports_count': 0
    }
    
    example_thresholds = {
        'cron_file_count': 1,
        'bash_history_suspicious_commands': 1,
        'processes_from_tmp': 2,
        'ld_preload_detected': 0
    }
    
    # Initialize generator
    generator = GeminiSummaryGenerator()
    
    # Test API connection
    if generator.test_connection():
        print("✅ Gemini API connection successful")
    else:
        print("❌ Gemini API connection failed (using fallback mode)")
    
    # Extract top features
    top_features = extract_top_features(
        example_detection,
        example_features,
        example_thresholds
    )
    
    # Generate summary
    print("\n" + "="*60)
    print("DETECTION SUMMARY")
    print("="*60)
    print(f"Technique: {example_detection['technique_name']}")
    print(f"Confidence: {example_detection['confidence']}%")
    print(f"Executable: {example_detection['executable_path']}")
    
    print("\nTOP FEATURES:")
    for feature in top_features:
        print(f"  • {feature['name']}: {feature['value']} ({feature['severity']})")
    
    print("\nGENERATED SUMMARY:")
    summary = generator.generate_summary(example_detection, top_features)
    print(f"  {summary}")
    
    # Print formatted features for debugging
    print("\nFORMATTED FEATURES FOR PROMPT:")
    formatted = generator.format_features_for_prompt(top_features)
    print(formatted)
    
    # Test batch generation
    print("\n" + "="*60)
    print("BATCH GENERATION TEST")
    print("="*60)
    
    batch_results = [(example_detection, top_features), (example_detection, top_features)]
    summaries = generator.generate_batch_summary(batch_results)
    
    for i, summary in enumerate(summaries):
        print(f"\nDetection {i+1}:\n  {summary}")


if __name__ == "__main__":
    main()