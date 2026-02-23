"""
Base classes and interfaces for the Data Access Layer.

Provides abstract base classes that define the contract for data loaders,
ensuring consistent behavior across different file formats.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, Iterator, List, Optional, Union

import pandas as pd


@dataclass
class DataLoaderConfig:
    """Configuration for data loading operations.
    
    Attributes:
        chunk_size: Number of rows to read per chunk for chunked reading.
        columns: List of column names to load (column pruning). None loads all columns.
        lazy_load: If True, returns a generator instead of loading data into memory.
        dtype: Dictionary of column names to data types for type optimization.
        low_memory: If True, use memory-efficient parsing techniques.
    """
    chunk_size: Optional[int] = None
    columns: Optional[List[str]] = None
    lazy_load: bool = False
    dtype: Optional[Dict[str, Any]] = None
    low_memory: bool = True


@dataclass
class SchemaInfo:
    """Schema information for a data file.
    
    Attributes:
        column_names: List of column names in the file.
        column_types: Dictionary mapping column names to their data types.
        nullable: Dictionary mapping column names to their nullability.
    """
    column_names: List[str]
    column_types: Dict[str, str]
    nullable: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert schema info to dictionary representation."""
        return {
            "column_names": self.column_names,
            "column_types": self.column_types,
            "nullable": self.nullable,
        }


@dataclass
class FileMetadata:
    """Metadata information for a data file.
    
    Attributes:
        file_path: Path to the file.
        file_size_bytes: Size of the file in bytes.
        row_count: Number of rows in the file (if available).
        column_count: Number of columns in the file.
        format: File format (csv, parquet, etc.).
        compression: Compression type if applicable.
        additional_info: Any format-specific additional metadata.
    """
    file_path: str
    file_size_bytes: int
    row_count: Optional[int]
    column_count: int
    format: str
    compression: Optional[str] = None
    additional_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary representation."""
        return {
            "file_path": self.file_path,
            "file_size_bytes": self.file_size_bytes,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "format": self.format,
            "compression": self.compression,
            "additional_info": self.additional_info,
        }


class DataLoader(ABC):
    """Abstract base class for data loaders.
    
    Defines the interface that all data loaders must implement to ensure
    consistent behavior across different file formats.
    """

    def __init__(self, file_path: str):
        """Initialize the data loader.
        
        Args:
            file_path: Path to the data file.
        """
        self.file_path = file_path

    @abstractmethod
    def load(
        self,
        config: Optional[DataLoaderConfig] = None,
    ) -> Union[pd.DataFrame, Generator[pd.DataFrame, None, None]]:
        """Load data from the file.
        
        Args:
            config: Configuration for loading operation. If None, uses defaults.
            
        Returns:
            DataFrame if not using lazy loading or chunked reading.
            Generator yielding DataFrames if using lazy loading or chunked reading.
        """
        pass

    @abstractmethod
    def load_chunked(
        self,
        chunk_size: int,
        columns: Optional[List[str]] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """Load data in chunks for memory-efficient processing.
        
        Args:
            chunk_size: Number of rows per chunk.
            columns: Optional list of columns to load (column pruning).
            
        Yields:
            DataFrame chunks of the specified size.
        """
        pass

    @abstractmethod
    def load_lazy(
        self,
        columns: Optional[List[str]] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """Lazily load data, yielding chunks as needed.
        
        This method is optimized for memory efficiency, yielding data
        without loading the entire file into memory.
        
        Args:
            columns: Optional list of columns to load (column pruning).
            
        Yields:
            DataFrame chunks.
        """
        pass

    @abstractmethod
    def get_schema(self) -> SchemaInfo:
        """Get the schema information of the file.
        
        Returns:
            SchemaInfo containing column names, types, and nullability.
        """
        pass

    @abstractmethod
    def get_metadata(self) -> FileMetadata:
        """Get metadata information about the file.
        
        Returns:
            FileMetadata containing file information.
        """
        pass

    @abstractmethod
    def get_columns(self) -> List[str]:
        """Get the list of column names in the file.
        
        Returns:
            List of column names.
        """
        pass

    @abstractmethod
    def get_row_count(self) -> Optional[int]:
        """Get the number of rows in the file.
        
        Returns:
            Row count if available, None otherwise.
        """
        pass

    def validate_columns(self, columns: List[str]) -> List[str]:
        """Validate that specified columns exist in the file.
        
        Args:
            columns: List of column names to validate.
            
        Returns:
            List of valid column names.
            
        Raises:
            ValueError: If any column does not exist in the file.
        """
        available_columns = set(self.get_columns())
        invalid_columns = set(columns) - available_columns
        if invalid_columns:
            raise ValueError(
                f"Columns not found in file: {invalid_columns}. "
                f"Available columns: {available_columns}"
            )
        return columns
