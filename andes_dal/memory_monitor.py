"""
Memory monitoring utilities for tracking resource usage during data operations.

Provides tools to monitor memory consumption, track memory changes during
operations, and report memory statistics.
"""

import functools
import gc
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import psutil


@dataclass
class MemorySnapshot:
    """A snapshot of memory usage at a point in time.
    
    Attributes:
        timestamp: When the snapshot was taken.
        rss_bytes: Resident Set Size - actual memory used by the process.
        vms_bytes: Virtual Memory Size - total virtual memory.
        percent: Percentage of system memory used by this process.
        available_system_bytes: Available system memory.
        total_system_bytes: Total system memory.
    """
    timestamp: datetime
    rss_bytes: int
    vms_bytes: int
    percent: float
    available_system_bytes: int
    total_system_bytes: int

    @property
    def rss_mb(self) -> float:
        """Get RSS in megabytes."""
        return self.rss_bytes / (1024 * 1024)

    @property
    def vms_mb(self) -> float:
        """Get VMS in megabytes."""
        return self.vms_bytes / (1024 * 1024)

    @property
    def available_system_mb(self) -> float:
        """Get available system memory in megabytes."""
        return self.available_system_bytes / (1024 * 1024)

    def to_dict(self) -> Dict[str, Any]:
        """Convert snapshot to dictionary."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "rss_bytes": self.rss_bytes,
            "rss_mb": self.rss_mb,
            "vms_bytes": self.vms_bytes,
            "vms_mb": self.vms_mb,
            "percent": self.percent,
            "available_system_bytes": self.available_system_bytes,
            "available_system_mb": self.available_system_mb,
            "total_system_bytes": self.total_system_bytes,
        }


@dataclass
class MemoryReport:
    """A report of memory usage during an operation.
    
    Attributes:
        operation_name: Name of the monitored operation.
        start_snapshot: Memory state at operation start.
        end_snapshot: Memory state at operation end.
        peak_rss_bytes: Peak RSS during the operation.
        intermediate_snapshots: Snapshots taken during the operation.
    """
    operation_name: str
    start_snapshot: MemorySnapshot
    end_snapshot: MemorySnapshot
    peak_rss_bytes: int
    intermediate_snapshots: List[MemorySnapshot] = field(default_factory=list)

    @property
    def memory_delta_bytes(self) -> int:
        """Memory change during operation (end - start)."""
        return self.end_snapshot.rss_bytes - self.start_snapshot.rss_bytes

    @property
    def memory_delta_mb(self) -> float:
        """Memory change during operation in megabytes."""
        return self.memory_delta_bytes / (1024 * 1024)

    @property
    def peak_rss_mb(self) -> float:
        """Peak RSS in megabytes."""
        return self.peak_rss_bytes / (1024 * 1024)

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to dictionary."""
        return {
            "operation_name": self.operation_name,
            "start_snapshot": self.start_snapshot.to_dict(),
            "end_snapshot": self.end_snapshot.to_dict(),
            "memory_delta_bytes": self.memory_delta_bytes,
            "memory_delta_mb": self.memory_delta_mb,
            "peak_rss_bytes": self.peak_rss_bytes,
            "peak_rss_mb": self.peak_rss_mb,
            "intermediate_snapshot_count": len(self.intermediate_snapshots),
        }

    def summary(self) -> str:
        """Generate a human-readable summary of the memory report."""
        return (
            f"Memory Report: {self.operation_name}\n"
            f"  Start RSS: {self.start_snapshot.rss_mb:.2f} MB\n"
            f"  End RSS: {self.end_snapshot.rss_mb:.2f} MB\n"
            f"  Delta: {self.memory_delta_mb:+.2f} MB\n"
            f"  Peak RSS: {self.peak_rss_mb:.2f} MB\n"
            f"  System Memory Used: {self.end_snapshot.percent:.1f}%"
        )


class MemoryMonitor:
    """Monitor and track memory usage during data operations.
    
    Provides methods to take memory snapshots, track memory usage over time,
    and generate reports on memory consumption patterns.
    """

    def __init__(self):
        """Initialize the memory monitor."""
        self._process = psutil.Process(os.getpid())
        self._snapshots: List[MemorySnapshot] = []
        self._reports: List[MemoryReport] = []

    def take_snapshot(self) -> MemorySnapshot:
        """Take a snapshot of current memory usage.
        
        Returns:
            MemorySnapshot with current memory state.
        """
        mem_info = self._process.memory_info()
        sys_mem = psutil.virtual_memory()
        
        snapshot = MemorySnapshot(
            timestamp=datetime.now(),
            rss_bytes=mem_info.rss,
            vms_bytes=mem_info.vms,
            percent=self._process.memory_percent(),
            available_system_bytes=sys_mem.available,
            total_system_bytes=sys_mem.total,
        )
        self._snapshots.append(snapshot)
        return snapshot

    def get_current_rss_bytes(self) -> int:
        """Get current RSS in bytes without creating a snapshot."""
        return self._process.memory_info().rss

    def get_current_rss_mb(self) -> float:
        """Get current RSS in megabytes without creating a snapshot."""
        return self.get_current_rss_bytes() / (1024 * 1024)

    def get_available_memory_bytes(self) -> int:
        """Get available system memory in bytes."""
        return psutil.virtual_memory().available

    def get_available_memory_mb(self) -> float:
        """Get available system memory in megabytes."""
        return self.get_available_memory_bytes() / (1024 * 1024)

    def get_memory_percent(self) -> float:
        """Get percentage of system memory used by this process."""
        return self._process.memory_percent()

    @contextmanager
    def track_operation(self, operation_name: str):
        """Context manager to track memory usage during an operation.
        
        Args:
            operation_name: Name to identify the operation in reports.
            
        Yields:
            MemoryMonitor instance for intermediate snapshots.
            
        Example:
            >>> monitor = MemoryMonitor()
            >>> with monitor.track_operation("load_data") as m:
            ...     data = load_large_file()
            ...     m.take_snapshot()  # Intermediate snapshot
            >>> print(monitor.last_report.summary())
        """
        gc.collect()  # Clean up before measuring
        start_snapshot = self.take_snapshot()
        peak_rss = start_snapshot.rss_bytes
        intermediate_snapshots: List[MemorySnapshot] = []
        
        class _TrackedMonitor:
            def __init__(inner_self, parent: MemoryMonitor):
                inner_self._parent = parent
                
            def take_snapshot(inner_self) -> MemorySnapshot:
                snapshot = inner_self._parent.take_snapshot()
                intermediate_snapshots.append(snapshot)
                nonlocal peak_rss
                peak_rss = max(peak_rss, snapshot.rss_bytes)
                return snapshot
                
            def get_current_rss_mb(inner_self) -> float:
                current = inner_self._parent.get_current_rss_bytes()
                nonlocal peak_rss
                peak_rss = max(peak_rss, current)
                return current / (1024 * 1024)
        
        try:
            yield _TrackedMonitor(self)
        finally:
            gc.collect()  # Clean up before final measurement
            end_snapshot = self.take_snapshot()
            peak_rss = max(peak_rss, end_snapshot.rss_bytes)
            
            report = MemoryReport(
                operation_name=operation_name,
                start_snapshot=start_snapshot,
                end_snapshot=end_snapshot,
                peak_rss_bytes=peak_rss,
                intermediate_snapshots=intermediate_snapshots,
            )
            self._reports.append(report)

    @property
    def last_report(self) -> Optional[MemoryReport]:
        """Get the most recent memory report."""
        return self._reports[-1] if self._reports else None

    @property
    def all_reports(self) -> List[MemoryReport]:
        """Get all memory reports."""
        return list(self._reports)

    @property
    def all_snapshots(self) -> List[MemorySnapshot]:
        """Get all memory snapshots."""
        return list(self._snapshots)

    def clear_history(self):
        """Clear all stored snapshots and reports."""
        self._snapshots.clear()
        self._reports.clear()

    def estimate_dataframe_memory(self, df) -> int:
        """Estimate memory usage of a pandas DataFrame.
        
        Args:
            df: pandas DataFrame to measure.
            
        Returns:
            Estimated memory usage in bytes.
        """
        return df.memory_usage(deep=True).sum()

    def format_bytes(self, bytes_value: int) -> str:
        """Format bytes as human-readable string.
        
        Args:
            bytes_value: Number of bytes.
            
        Returns:
            Human-readable string (e.g., "1.5 GB", "256 MB").
        """
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if abs(bytes_value) < 1024:
                return f"{bytes_value:.2f} {unit}"
            bytes_value /= 1024
        return f"{bytes_value:.2f} PB"


def memory_tracked(operation_name: Optional[str] = None):
    """Decorator to track memory usage of a function.
    
    Args:
        operation_name: Optional name for the operation. If not provided,
            uses the function name.
            
    Returns:
        Decorator function.
        
    Example:
        >>> @memory_tracked("data_processing")
        ... def process_data(file_path):
        ...     return pd.read_csv(file_path)
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            name = operation_name or func.__name__
            monitor = MemoryMonitor()
            with monitor.track_operation(name):
                result = func(*args, **kwargs)
            # Attach the report to the result if possible
            if hasattr(result, "_memory_report"):
                result._memory_report = monitor.last_report
            # Also make the report accessible via the wrapper
            wrapper.last_memory_report = monitor.last_report
            return result
        wrapper.last_memory_report = None
        return wrapper
    return decorator
