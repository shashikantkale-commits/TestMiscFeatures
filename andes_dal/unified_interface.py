"""
Unified interface for data access across file formats.

Provides a consistent API for loading data from CSV and Parquet files,
automatically detecting file types and applying appropriate loaders.
"""

import os
from enum import Enum
from typing import Any, Dict, Generator, List, Optional, Type, Union

import pandas as pd

from .base import DataLoader, DataLoaderConfig, FileMetadata, SchemaInfo
from .csv_loader import CSVLoader
from .memory_monitor import MemoryMonitor, MemoryReport
from .parquet_loader import ParquetLoader


class FileFormat(Enum):
    """Supported file formats."""
    CSV = "csv"
    PARQUET = "parquet"


class UnifiedDataLoader:
    """Unified interface for data access across multiple file formats.
    
    Provides consistent access patterns for CSV and Parquet files,
    automatically selecting the appropriate loader based on file extension.
    Includes integrated memory monitoring capabilities.
    
    Example:
        >>> loader = UnifiedDataLoader("/path/to/data.parquet")
        >>> df = loader.load(columns=["col1", "col2"])
        >>> print(loader.get_schema())
    """

    LOADERS: Dict[FileFormat, Type[DataLoader]] = {
        FileFormat.CSV: CSVLoader,
        FileFormat.PARQUET: ParquetLoader,
    }

    EXTENSION_MAP: Dict[str, FileFormat] = {
        ".csv": FileFormat.CSV,
        ".parquet": FileFormat.PARQUET,
    }

    def __init__(
        self,
        file_path: str,
        enable_memory_monitoring: bool = False,
        **loader_kwargs,
    ):
        """Initialize the unified data loader.
        
        Args:
            file_path: Path to the data file.
            enable_memory_monitoring: If True, track memory usage during operations.
            **loader_kwargs: Additional arguments passed to the underlying loader.
            
        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file format is not supported.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        self.file_path = file_path
        self.format = self._detect_format(file_path)
        self.enable_memory_monitoring = enable_memory_monitoring
        self._memory_monitor = MemoryMonitor() if enable_memory_monitoring else None
        self._loader: DataLoader = self._create_loader(loader_kwargs)

    def _detect_format(self, file_path: str) -> FileFormat:
        """Detect the file format based on extension.
        
        Args:
            file_path: Path to the file.
            
        Returns:
            FileFormat enum value.
            
        Raises:
            ValueError: If format is not supported.
        """
        _, ext = os.path.splitext(file_path.lower())
        
        if ext not in self.EXTENSION_MAP:
            raise ValueError(
                f"Unsupported file format: {ext}. "
                f"Supported formats: {list(self.EXTENSION_MAP.keys())}"
            )
        
        return self.EXTENSION_MAP[ext]

    def _create_loader(self, kwargs: Dict[str, Any]) -> DataLoader:
        """Create the appropriate loader for the file format.
        
        Args:
            kwargs: Arguments to pass to the loader constructor.
            
        Returns:
            DataLoader instance.
        """
        loader_class = self.LOADERS[self.format]
        return loader_class(self.file_path, **kwargs)

    def load(
        self,
        config: Optional[DataLoaderConfig] = None,
        columns: Optional[List[str]] = None,
        chunk_size: Optional[int] = None,
        lazy_load: bool = False,
    ) -> Union[pd.DataFrame, Generator[pd.DataFrame, None, None]]:
        """Load data from the file.
        
        This is the primary method for loading data. It supports multiple
        loading strategies through parameters or configuration.
        
        Args:
            config: Full configuration object. If provided, other args are ignored.
            columns: List of columns to load (column pruning).
            chunk_size: If set, load data in chunks of this size.
            lazy_load: If True, return a generator for lazy loading.
            
        Returns:
            DataFrame if loading full data.
            Generator of DataFrames if using chunked or lazy loading.
        """
        if config is None:
            config = DataLoaderConfig(
                columns=columns,
                chunk_size=chunk_size,
                lazy_load=lazy_load,
            )

        if self._memory_monitor:
            with self._memory_monitor.track_operation("load"):
                result = self._loader.load(config)
            return result
        
        return self._loader.load(config)

    def load_chunked(
        self,
        chunk_size: int,
        columns: Optional[List[str]] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """Load data in chunks for memory-efficient processing.
        
        Args:
            chunk_size: Number of rows per chunk.
            columns: Optional list of columns to load.
            
        Yields:
            DataFrame chunks.
        """
        if self._memory_monitor:
            with self._memory_monitor.track_operation("load_chunked"):
                for chunk in self._loader.load_chunked(chunk_size, columns):
                    yield chunk
        else:
            yield from self._loader.load_chunked(chunk_size, columns)

    def load_lazy(
        self,
        columns: Optional[List[str]] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """Lazily load data, yielding chunks as needed.
        
        Args:
            columns: Optional list of columns to load.
            
        Yields:
            DataFrame chunks.
        """
        if self._memory_monitor:
            with self._memory_monitor.track_operation("load_lazy"):
                for chunk in self._loader.load_lazy(columns):
                    yield chunk
        else:
            yield from self._loader.load_lazy(columns)

    def get_schema(self) -> SchemaInfo:
        """Get schema information for the file.
        
        Returns:
            SchemaInfo with column names, types, and nullability.
        """
        return self._loader.get_schema()

    def get_metadata(self) -> FileMetadata:
        """Get metadata information about the file.
        
        Returns:
            FileMetadata with comprehensive file information.
        """
        return self._loader.get_metadata()

    def get_columns(self) -> List[str]:
        """Get the list of column names in the file.
        
        Returns:
            List of column names.
        """
        return self._loader.get_columns()

    def get_row_count(self) -> Optional[int]:
        """Get the number of rows in the file.
        
        Returns:
            Row count if available.
        """
        return self._loader.get_row_count()

    def preview(self, n_rows: int = 5, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Get a preview of the data.
        
        Args:
            n_rows: Number of rows to preview.
            columns: Optional list of columns to include.
            
        Returns:
            DataFrame with the first n rows.
        """
        return self._loader.preview(n_rows, columns)

    def estimate_memory_usage(self, columns: Optional[List[str]] = None) -> int:
        """Estimate memory usage for loading the full file.
        
        Args:
            columns: Optional list of columns to estimate for.
            
        Returns:
            Estimated memory usage in bytes.
        """
        return self._loader.estimate_memory_usage(columns)

    def get_memory_report(self) -> Optional[MemoryReport]:
        """Get the last memory report if monitoring is enabled.
        
        Returns:
            MemoryReport from the last operation, or None if monitoring is disabled.
        """
        if self._memory_monitor:
            return self._memory_monitor.last_report
        return None

    def get_all_memory_reports(self) -> List[MemoryReport]:
        """Get all memory reports if monitoring is enabled.
        
        Returns:
            List of MemoryReport from all monitored operations.
        """
        if self._memory_monitor:
            return self._memory_monitor.all_reports
        return []

    def get_current_memory_usage(self) -> Dict[str, Any]:
        """Get current memory usage information.
        
        Returns:
            Dictionary with current memory metrics.
        """
        if self._memory_monitor is None:
            self._memory_monitor = MemoryMonitor()
        
        snapshot = self._memory_monitor.take_snapshot()
        return {
            "rss_mb": snapshot.rss_mb,
            "vms_mb": snapshot.vms_mb,
            "percent": snapshot.percent,
            "available_system_mb": snapshot.available_system_mb,
        }

    @classmethod
    def from_path(
        cls,
        file_path: str,
        enable_memory_monitoring: bool = False,
        **kwargs,
    ) -> "UnifiedDataLoader":
        """Create a UnifiedDataLoader from a file path.
        
        Factory method for creating loaders with format auto-detection.
        
        Args:
            file_path: Path to the data file.
            enable_memory_monitoring: If True, track memory usage.
            **kwargs: Additional loader arguments.
            
        Returns:
            UnifiedDataLoader instance.
        """
        return cls(file_path, enable_memory_monitoring=enable_memory_monitoring, **kwargs)

    @classmethod
    def supported_formats(cls) -> List[str]:
        """Get list of supported file formats.
        
        Returns:
            List of supported file extensions.
        """
        return list(cls.EXTENSION_MAP.keys())

    def __repr__(self) -> str:
        """String representation of the loader."""
        return (
            f"UnifiedDataLoader("
            f"file_path='{self.file_path}', "
            f"format={self.format.value}, "
            f"memory_monitoring={self.enable_memory_monitoring})"
        )


def load_file(
    file_path: str,
    columns: Optional[List[str]] = None,
    chunk_size: Optional[int] = None,
    lazy_load: bool = False,
    enable_memory_monitoring: bool = False,
    **kwargs,
) -> Union[pd.DataFrame, Generator[pd.DataFrame, None, None]]:
    """Convenience function to load data from a file.
    
    Creates a UnifiedDataLoader and loads data in one step.
    
    Args:
        file_path: Path to the data file.
        columns: List of columns to load.
        chunk_size: If set, load data in chunks.
        lazy_load: If True, return a generator.
        enable_memory_monitoring: If True, track memory usage.
        **kwargs: Additional loader arguments.
        
    Returns:
        DataFrame or Generator of DataFrames.
        
    Example:
        >>> df = load_file("data.csv", columns=["id", "name"])
        >>> for chunk in load_file("large.parquet", chunk_size=10000):
        ...     process(chunk)
    """
    loader = UnifiedDataLoader(
        file_path,
        enable_memory_monitoring=enable_memory_monitoring,
        **kwargs,
    )
    return loader.load(
        columns=columns,
        chunk_size=chunk_size,
        lazy_load=lazy_load,
    )
