#!/usr/bin/env python3
"""Network feature extraction module for MemPersist project.

This module extracts 12 network-related features from parsed Volatility output
for memory forensics analysis and malware detection.
"""

import math
import logging
import ipaddress
from collections import Counter
from typing import Dict, List, Set, Optional, Any, Tuple
from urllib.parse import urlparse

# Configure logging
logger = logging.getLogger(__name__)


class NetworkFeatureExtractor:
    """Extracts network-related features from parsed Volatility data.
    
    This class computes 12 network-based features used for detecting
    malicious network activity, C2 communications, and anomalies in memory dumps.
    """
    
    # Known suspicious ports commonly used by malware and backdoors
    SUSPICIOUS_PORTS = {
        4444, 1337, 31337, 8080, 8443, 9001, 6666, 5555,
        1234, 2222, 3333, 7777, 9999, 12345, 54321, 4445,
        1338, 31338, 8081, 8444, 9002, 6667, 5556, 12346,
        666, 8888, 10000, 31338, 41414, 54322, 65000
    }
    
    # Private IP ranges (RFC 1918 and loopback)
    PRIVATE_RANGES = [
        ipaddress.ip_network('127.0.0.0/8'),      # Loopback
        ipaddress.ip_network('10.0.0.0/8'),       # Class A private
        ipaddress.ip_network('172.16.0.0/12'),    # Class B private
        ipaddress.ip_network('192.168.0.0/16'),   # Class C private
        ipaddress.ip_network('169.254.0.0/16'),   # Link-local
        ipaddress.ip_network('::1/128'),          # IPv6 loopback
        ipaddress.ip_network('fc00::/7'),         # IPv6 unique local
        ipaddress.ip_network('fe80::/10')         # IPv6 link-local
    ]
    
    def __init__(self):
        """Initialize the network feature extractor."""
        logger.debug("NetworkFeatureExtractor initialized")
    
    def extract(self, parsed_data: Dict[str, Any]) -> Dict[str, float]:
        """Extract all 12 network features from parsed Volatility data.
        
        Args:
            parsed_data: Dictionary containing parsed Volatility data from
                        parse_outputs.py. Expected to have keys:
                        'network_connections', 'processes' (for total_process_count)
        
        Returns:
            Dict[str, float]: Dictionary mapping feature names to computed values.
                             All features are numeric (int or float).
        """
        # Initialize features dictionary with defaults
        features = {
            'listening_port_count': 0,
            'established_connection_count': 0,
            'external_connection_count': 0,
            'listening_ports_high': 0,
            'suspicious_ports_count': 0,
            'connection_per_process_ratio': 0.0,
            'processes_listening_count': 0,
            'ssh_connection_count': 0,
            'local_connection_count': 0,
            'unusual_protocol_count': 0,
            'network_ip_entropy': 0.0,
            'processes_with_network_ratio': 0.0
        }
        
        try:
            # Extract network connections and processes from parsed data
            connections = parsed_data.get('network_connections', [])
            processes = parsed_data.get('processes', [])
            
            if not connections:
                logger.debug("No network connections found in parsed_data")
                return features
            
            # Parse all connections into structured format
            parsed_connections = []
            for conn in connections:
                parsed_conn = self._parse_connection(conn)
                if parsed_conn:
                    parsed_connections.append(parsed_conn)
            
            if not parsed_connections:
                logger.warning("No valid connections after parsing")
                return features
            
            # 1. Count listening ports
            features['listening_port_count'] = self._count_listening_ports(parsed_connections)
            
            # 2. Count established connections
            features['established_connection_count'] = self._count_established_connections(parsed_connections)
            
            # 3. Count external connections
            features['external_connection_count'] = self._count_external_connections(parsed_connections)
            
            # 4. Count high listening ports (>1024)
            features['listening_ports_high'] = self._count_high_listening_ports(parsed_connections)
            
            # 5. Count suspicious ports
            features['suspicious_ports_count'] = self._count_suspicious_ports(parsed_connections)
            
            # 6. Connection per process ratio
            features['connection_per_process_ratio'] = self._compute_connection_per_process_ratio(
                parsed_connections
            )
            
            # 7. Count processes listening
            features['processes_listening_count'] = self._count_processes_listening(parsed_connections)
            
            # 8. Count SSH connections
            features['ssh_connection_count'] = self._count_ssh_connections(parsed_connections)
            
            # 9. Count local connections
            features['local_connection_count'] = self._count_local_connections(parsed_connections)
            
            # 10. Count unusual protocols
            features['unusual_protocol_count'] = self._count_unusual_protocols(parsed_connections)
            
            # 11. Compute IP entropy
            features['network_ip_entropy'] = self._compute_ip_entropy(parsed_connections)
            
            # 12. Compute processes with network ratio
            total_processes = len(processes)
            if total_processes > 0:
                processes_with_network = self._get_unique_processes_with_network(parsed_connections)
                features['processes_with_network_ratio'] = processes_with_network / total_processes
            
            logger.debug(f"Extracted {len([v for v in features.values() if v > 0])} non-zero features")
            
        except Exception as e:
            logger.error(f"Error extracting network features: {e}", exc_info=True)
        
        return features
    
    # =========================================================================
    # Helper Functions
    # =========================================================================
    
    def _parse_connection(self, conn: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Parse a raw network connection into structured format.
        
        Handles both IPv4 "ip:port" and IPv6 "[ip]:port" formats.
        
        Args:
            conn: Raw connection dictionary from netstat parsing
            
        Returns:
            Optional[Dict]: Parsed connection with fields:
                - pid: process ID
                - process_name: name of process
                - local_addr: local IP address
                - local_port: local port number
                - remote_addr: remote IP address
                - remote_port: remote port number
                - state: connection state
                - protocol: transport protocol
                - is_listening: whether connection is in LISTEN state
                - is_established: whether connection is ESTABLISHED
        """
        try:
            # Extract basic fields
            pid = conn.get('pid')
            process_name = conn.get('process_name', 'unknown')
            state = conn.get('state', 'UNKNOWN').upper()
            protocol = conn.get('protocol', 'unknown').lower()
            
            # Parse local address and port
            local_addr_raw = conn.get('local_addr', '0.0.0.0')
            local_port_raw = conn.get('local_port', 0)
            local_addr, local_port = self._parse_ip_port(local_addr_raw, local_port_raw)
            
            # Parse remote address and port
            remote_addr_raw = conn.get('remote_addr', '0.0.0.0')
            remote_port_raw = conn.get('remote_port', 0)
            remote_addr, remote_port = self._parse_ip_port(remote_addr_raw, remote_port_raw)
            
            # Determine connection type flags
            is_listening = state in ('LISTEN', 'LISTENING')
            is_established = state in ('ESTABLISHED', 'ESTAB')
            
            return {
                'pid': pid,
                'process_name': process_name,
                'local_addr': local_addr,
                'local_port': local_port,
                'remote_addr': remote_addr,
                'remote_port': remote_port,
                'state': state,
                'protocol': protocol,
                'is_listening': is_listening,
                'is_established': is_established
            }
            
        except Exception as e:
            logger.debug(f"Error parsing connection {conn}: {e}")
            return None
    
    def _parse_ip_port(self, addr_string: str, default_port: int = 0) -> Tuple[str, int]:
        """Parse IP address and port from various formats.
        
        Handles:
        - IPv4: "192.168.1.1:8080"
        - IPv6: "[2001:db8::1]:8080"
        - IP only: "192.168.1.1"
        - Port only: ":8080"
        
        Args:
            addr_string: Address string to parse
            default_port: Default port if not specified
            
        Returns:
            Tuple[str, int]: (ip_address, port)
        """
        addr_string = str(addr_string).strip()
        
        # Handle empty or invalid input
        if not addr_string or addr_string in ('0.0.0.0', '::', '*'):
            return '0.0.0.0', default_port
        
        # Handle IPv6 with brackets
        if addr_string.startswith('['):
            try:
                # Format: [ipv6]:port
                bracket_end = addr_string.find(']')
                if bracket_end != -1:
                    ip = addr_string[1:bracket_end]
                    port_part = addr_string[bracket_end+1:]
                    if port_part.startswith(':'):
                        port = int(port_part[1:])
                        return ip, port
                    return ip, default_port
            except (ValueError, IndexError) as e:
                logger.debug(f"Error parsing IPv6 address {addr_string}: {e}")
                return addr_string, default_port
        
        # Handle IPv4 with port
        if ':' in addr_string and addr_string.count(':') == 1:
            try:
                ip, port_str = addr_string.rsplit(':', 1)
                port = int(port_str)
                return ip, port
            except (ValueError, IndexError):
                # Not a valid port number, treat as IPv6
                pass
        
        # Handle IPv6 without brackets
        if addr_string.count(':') > 1:
            # IPv6 address without brackets and port
            return addr_string, default_port
        
        # Handle IP only
        return addr_string, default_port
    
    def _is_external_ip(self, ip: str) -> bool:
        """Check if an IP address is external (not private/loopback).
        
        Args:
            ip: IP address string (IPv4 or IPv6)
            
        Returns:
            bool: True if external, False if private/loopback
        """
        if not ip or ip in ('0.0.0.0', '::', '*'):
            return False
        
        try:
            # Parse the IP address
            ip_obj = ipaddress.ip_address(ip)
            
            # Check against all private ranges
            for private_range in self.PRIVATE_RANGES:
                if ip_obj in private_range:
                    return False
            
            # Also check for special addresses
            if ip_obj.is_multicast or ip_obj.is_unspecified:
                return False
            
            return True
            
        except ValueError as e:
            logger.debug(f"Invalid IP address format: {ip} - {e}")
            return False
    
    def _is_suspicious_port(self, port: int) -> bool:
        """Check if a port number is in the suspicious ports list.
        
        Args:
            port: Port number to check
            
        Returns:
            bool: True if suspicious, False otherwise
        """
        return port in self.SUSPICIOUS_PORTS
    
    def _count_listening_ports(self, connections: List[Dict]) -> int:
        """Count connections in LISTEN state.
        
        Args:
            connections: List of parsed connections
            
        Returns:
            int: Number of listening ports
        """
        return sum(1 for conn in connections if conn.get('is_listening', False))
    
    def _count_established_connections(self, connections: List[Dict]) -> int:
        """Count connections in ESTABLISHED state.
        
        Args:
            connections: List of parsed connections
            
        Returns:
            int: Number of established connections
        """
        return sum(1 for conn in connections if conn.get('is_established', False))
    
    def _count_external_connections(self, connections: List[Dict]) -> int:
        """Count connections to external IPs.
        
        Args:
            connections: List of parsed connections
            
        Returns:
            int: Number of connections to external IPs
        """
        count = 0
        for conn in connections:
            remote_addr = conn.get('remote_addr', '')
            if self._is_external_ip(remote_addr):
                count += 1
                logger.debug(f"External connection: {remote_addr}:{conn.get('remote_port')}")
        
        return count
    
    def _count_high_listening_ports(self, connections: List[Dict]) -> int:
        """Count listening ports above 1024.
        
        Args:
            connections: List of parsed connections
            
        Returns:
            int: Number of high listening ports
        """
        count = 0
        for conn in connections:
            if conn.get('is_listening', False) and conn.get('local_port', 0) > 1024:
                count += 1
                logger.debug(f"High listening port: {conn.get('local_port')}")
        
        return count
    
    def _count_suspicious_ports(self, connections: List[Dict]) -> int:
        """Count connections using suspicious ports.
        
        Args:
            connections: List of parsed connections
            
        Returns:
            int: Number of connections on suspicious ports
        """
        count = 0
        for conn in connections:
            local_port = conn.get('local_port', 0)
            remote_port = conn.get('remote_port', 0)
            
            if self._is_suspicious_port(local_port) or self._is_suspicious_port(remote_port):
                count += 1
                logger.debug(f"Suspicious port: local={local_port}, remote={remote_port}")
        
        return count
    
    def _compute_connection_per_process_ratio(self, connections: List[Dict]) -> float:
        """Compute average number of connections per process.
        
        Args:
            connections: List of parsed connections
            
        Returns:
            float: Ratio of total connections to unique processes
        """
        total_connections = len(connections)
        unique_pids = self._get_unique_processes_with_network(connections)
        
        if unique_pids == 0:
            return 0.0
        
        return total_connections / unique_pids
    
    def _count_processes_listening(self, connections: List[Dict]) -> int:
        """Count unique processes with at least one listening port.
        
        Args:
            connections: List of parsed connections
            
        Returns:
            int: Number of processes with listening ports
        """
        listening_pids = set()
        
        for conn in connections:
            if conn.get('is_listening', False) and conn.get('pid') is not None:
                listening_pids.add(conn['pid'])
        
        return len(listening_pids)
    
    def _count_ssh_connections(self, connections: List[Dict]) -> int:
        """Count connections involving SSH port (22).
        
        Args:
            connections: List of parsed connections
            
        Returns:
            int: Number of SSH connections
        """
        count = 0
        for conn in connections:
            local_port = conn.get('local_port', 0)
            remote_port = conn.get('remote_port', 0)
            
            if local_port == 22 or remote_port == 22:
                count += 1
        
        return count
    
    def _count_local_connections(self, connections: List[Dict]) -> int:
        """Count connections to localhost (127.0.0.1 or ::1).
        
        Args:
            connections: List of parsed connections
            
        Returns:
            int: Number of local connections
        """
        count = 0
        for conn in connections:
            remote_addr = conn.get('remote_addr', '')
            
            if remote_addr in ('127.0.0.1', '::1', 'localhost'):
                count += 1
                logger.debug(f"Local connection to {remote_addr}")
        
        return count
    
    def _count_unusual_protocols(self, connections: List[Dict]) -> int:
        """Count connections not using TCP or UDP.
        
        Args:
            connections: List of parsed connections
            
        Returns:
            int: Number of unusual protocol connections
        """
        count = 0
        for conn in connections:
            protocol = conn.get('protocol', '').lower()
            
            if protocol not in ('tcp', 'udp', 'tcp6', 'udp6'):
                count += 1
                logger.debug(f"Unusual protocol: {protocol}")
        
        return count
    
    def _compute_ip_entropy(self, connections: List[Dict]) -> float:
        """Compute Shannon entropy of remote IP addresses.
        
        Low entropy indicates repetitive beaconing to the same IP.
        High entropy indicates many different IPs (normal browsing).
        
        Args:
            connections: List of parsed connections
            
        Returns:
            float: IP address entropy in bits
        """
        # Extract remote IPs (excluding empty/local)
        remote_ips = []
        for conn in connections:
            remote_addr = conn.get('remote_addr', '')
            
            # Skip empty, localhost, and private IPs for entropy calculation
            if remote_addr and remote_addr not in ('0.0.0.0', '::', '*'):
                remote_ips.append(remote_addr)
        
        if not remote_ips:
            return 0.0
        
        # Count frequency of each IP
        ip_frequencies = Counter(remote_ips)
        
        # Calculate entropy: -sum(p * log2(p))
        entropy = 0.0
        total = len(remote_ips)
        
        for count in ip_frequencies.values():
            p = count / total
            entropy -= p * math.log2(p)
        
        logger.debug(f"IP entropy: {entropy:.4f} from {len(ip_frequencies)} unique IPs")
        return entropy
    
    def _get_unique_processes_with_network(self, connections: List[Dict]) -> int:
        """Get number of unique processes with network connections.
        
        Args:
            connections: List of parsed connections
            
        Returns:
            int: Number of unique process IDs
        """
        pids = set()
        
        for conn in connections:
            pid = conn.get('pid')
            if pid is not None:
                pids.add(pid)
        
        return len(pids)
    
    # =========================================================================
    # Public Helper Methods (for use by other modules)
    # =========================================================================
    
    def is_external_ip(self, ip: str) -> bool:
        """Public method to check if an IP is external.
        
        Args:
            ip: IP address to check
            
        Returns:
            bool: True if external
        """
        return self._is_external_ip(ip)
    
    def is_suspicious_port(self, port: int) -> bool:
        """Public method to check if a port is suspicious.
        
        Args:
            port: Port number to check
            
        Returns:
            bool: True if suspicious
        """
        return self._is_suspicious_port(port)
    
    def get_connection_summary(self, connections: List[Dict]) -> Dict[str, Any]:
        """Generate a summary of network connections.
        
        Args:
            connections: List of parsed connections
            
        Returns:
            Dict: Summary statistics
        """
        return {
            'total_connections': len(connections),
            'unique_remote_ips': len({c['remote_addr'] for c in connections if c['remote_addr']}),
            'unique_local_ports': len({c['local_port'] for c in connections}),
            'unique_processes': self._get_unique_processes_with_network(connections),
            'listening_count': self._count_listening_ports(connections),
            'established_count': self._count_established_connections(connections)
        }


# =============================================================================
# Standalone usage example
# =============================================================================

def example_usage():
    """Example of how to use the NetworkFeatureExtractor."""
    import json
    
    # Sample network connections for testing
    sample_connections = [
        {
            'pid': 1234,
            'process_name': 'sshd',
            'local_addr': '0.0.0.0:22',
            'remote_addr': '0.0.0.0:0',
            'state': 'LISTEN',
            'protocol': 'tcp'
        },
        {
            'pid': 1234,
            'process_name': 'sshd',
            'local_addr': '192.168.1.100:22',
            'remote_addr': '10.0.0.5:54321',
            'state': 'ESTABLISHED',
            'protocol': 'tcp'
        },
        {
            'pid': 5678,
            'process_name': 'nc',
            'local_addr': '192.168.1.100:4444',
            'remote_addr': '8.8.8.8:80',
            'state': 'ESTABLISHED',
            'protocol': 'tcp'
        },
        {
            'pid': 9012,
            'process_name': 'bash',
            'local_addr': '127.0.0.1:12345',
            'remote_addr': '127.0.0.1:54321',
            'state': 'ESTABLISHED',
            'protocol': 'tcp'
        }
    ]
    
    sample_parsed_data = {
        'network_connections': sample_connections,
        'processes': [{'pid': 1}, {'pid': 2}, {'pid': 3}, {'pid': 4}]  # 4 processes total
    }
    
    # Initialize extractor
    extractor = NetworkFeatureExtractor()
    
    # Extract features
    features = extractor.extract(sample_parsed_data)
    
    print("Network Features Extracted:")
    print("-" * 40)
    for name, value in features.items():
        print(f"{name:30}: {value}")
    
    # Show connection summary
    parsed_conns = []
    for conn in sample_connections:
        parsed = extractor._parse_connection(conn)
        if parsed:
            parsed_conns.append(parsed)
    
    summary = extractor.get_connection_summary(parsed_conns)
    print("\nConnection Summary:")
    print("-" * 40)
    for key, value in summary.items():
        print(f"{key:20}: {value}")


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    example_usage()