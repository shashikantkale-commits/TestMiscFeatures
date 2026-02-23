"""
ANDES Chatbot Data Access Layer

A memory-efficient data access layer providing lazy loading, chunked reading,
and column pruning capabilities for CSV and Parquet files.
"""

from .base import DataLoader, DataLoaderConfig, SchemaInfo, FileMetadata
from .csv_loader import CSVLoader
from .parquet_loader import ParquetLoader
from .memory_monitor import MemoryMonitor, MemorySnapshot, MemoryReport, memory_tracked
from .unified_interface import UnifiedDataLoader, FileFormat, load_file

__version__ = "1.0.0"
__all__ = [
    # Base classes
    "DataLoader",
    "DataLoaderConfig",
    "SchemaInfo",
    "FileMetadata",
    # Loaders
    "CSVLoader",
    "ParquetLoader",
    # Memory monitoring
    "MemoryMonitor",
    "MemorySnapshot",
    "MemoryReport",
    "memory_tracked",
    # Unified interface
    "UnifiedDataLoader",
    "FileFormat",
    "load_file",
]
