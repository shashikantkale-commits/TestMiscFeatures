"""
Memory-efficient CSV data loader.

Provides lazy loading, chunked reading, and column pruning capabilities
for CSV files to minimize memory footprint during data operations.
"""

import csv
import os
from typing import Any, Dict, Generator, List, Optional, Union

import pandas as pd

from .base import DataLoader, DataLoaderConfig, FileMetadata, SchemaInfo


class CSVLoader(DataLoader):
    """Memory-efficient CSV file loader.
    
    Implements lazy loading, chunked reading, and column pruning for CSV files.
    Uses pandas with optimized settings for memory efficiency.
    
    Attributes:
        file_path: Path to the CSV file.
        encoding: File encoding (default: utf-8).
        delimiter: Column delimiter (default: ,).
    """

    DEFAULT_CHUNK_SIZE = 10000

    def __init__(
        self,
        file_path: str,
        encoding: str = "utf-8",
        delimiter: str = ",",
    ):
        """Initialize the CSV loader.
        
        Args:
            file_path: Path to the CSV file.
            encoding: File encoding.
            delimiter: Column delimiter character.
            
        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a CSV file.
        """
        super().__init__(file_path)
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        
        if not file_path.lower().endswith(".csv"):
            raise ValueError(f"Expected CSV file, got: {file_path}")
        
        self.encoding = encoding
        self.delimiter = delimiter
        self._schema_cache: Optional[SchemaInfo] = None
        self._columns_cache: Optional[List[str]] = None

    def load(
        self,
        config: Optional[DataLoaderConfig] = None,
    ) -> Union[pd.DataFrame, Generator[pd.DataFrame, None, None]]:
        """Load CSV data with the specified configuration.
        
        Args:
            config: Loading configuration. Defaults to standard loading if None.
            
        Returns:
            DataFrame if not using lazy/chunked loading.
            Generator of DataFrames if using lazy loading or chunk_size is set.
        """
        if config is None:
            config = DataLoaderConfig()

        if config.columns:
            self.validate_columns(config.columns)

        if config.lazy_load:
            return self.load_lazy(columns=config.columns)

        if config.chunk_size:
            return self.load_chunked(
                chunk_size=config.chunk_size,
                columns=config.columns,
            )

        return pd.read_csv(
            self.file_path,
            encoding=self.encoding,
            delimiter=self.delimiter,
            usecols=config.columns,
            dtype=config.dtype,
            low_memory=config.low_memory,
        )

    def load_chunked(
        self,
        chunk_size: int,
        columns: Optional[List[str]] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """Load CSV data in chunks for memory-efficient processing.
        
        Args:
            chunk_size: Number of rows per chunk.
            columns: Optional list of columns to load (column pruning).
            
        Yields:
            DataFrame chunks of the specified size.
        """
        if columns:
            self.validate_columns(columns)

        reader = pd.read_csv(
            self.file_path,
            encoding=self.encoding,
            delimiter=self.delimiter,
            usecols=columns,
            chunksize=chunk_size,
            low_memory=True,
        )

        for chunk in reader:
            yield chunk

    def load_lazy(
        self,
        columns: Optional[List[str]] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """Lazily load CSV data, yielding chunks as needed.
        
        Uses an optimized chunk size based on file size for memory efficiency.
        
        Args:
            columns: Optional list of columns to load (column pruning).
            
        Yields:
            DataFrame chunks optimized for memory usage.
        """
        if columns:
            self.validate_columns(columns)

        file_size = os.path.getsize(self.file_path)
        
        if file_size < 1024 * 1024:  # < 1 MB
            chunk_size = 1000
        elif file_size < 100 * 1024 * 1024:  # < 100 MB
            chunk_size = 10000
        else:  # >= 100 MB
            chunk_size = 50000

        return self.load_chunked(chunk_size=chunk_size, columns=columns)

    def get_schema(self) -> SchemaInfo:
        """Get schema information for the CSV file.
        
        Reads a small sample of the file to infer column types.
        Results are cached for efficiency.
        
        Returns:
            SchemaInfo containing column names, types, and nullability.
        """
        if self._schema_cache is not None:
            return self._schema_cache

        sample = pd.read_csv(
            self.file_path,
            encoding=self.encoding,
            delimiter=self.delimiter,
            nrows=1000,
            low_memory=True,
        )

        column_names = list(sample.columns)
        column_types = {col: str(sample[col].dtype) for col in column_names}
        nullable = {col: sample[col].isna().any() for col in column_names}

        self._schema_cache = SchemaInfo(
            column_names=column_names,
            column_types=column_types,
            nullable=nullable,
        )
        return self._schema_cache

    def get_metadata(self) -> FileMetadata:
        """Get metadata information about the CSV file.
        
        Returns:
            FileMetadata containing file information.
        """
        file_size = os.path.getsize(self.file_path)
        schema = self.get_schema()
        row_count = self.get_row_count()

        return FileMetadata(
            file_path=self.file_path,
            file_size_bytes=file_size,
            row_count=row_count,
            column_count=len(schema.column_names),
            format="csv",
            compression=self._detect_compression(),
            additional_info={
                "encoding": self.encoding,
                "delimiter": self.delimiter,
            },
        )

    def get_columns(self) -> List[str]:
        """Get the list of column names in the CSV file.
        
        Returns:
            List of column names.
        """
        if self._columns_cache is not None:
            return self._columns_cache

        with open(self.file_path, "r", encoding=self.encoding) as f:
            reader = csv.reader(f, delimiter=self.delimiter)
            header = next(reader)

        self._columns_cache = header
        return self._columns_cache

    def get_row_count(self) -> Optional[int]:
        """Get the number of rows in the CSV file.
        
        Counts rows efficiently without loading the entire file.
        
        Returns:
            Number of data rows (excluding header).
        """
        count = 0
        with open(self.file_path, "r", encoding=self.encoding) as f:
            for _ in f:
                count += 1
        return count - 1 if count > 0 else 0

    def _detect_compression(self) -> Optional[str]:
        """Detect if the file uses compression based on extension.
        
        Returns:
            Compression type or None if uncompressed.
        """
        lower_path = self.file_path.lower()
        if lower_path.endswith(".gz"):
            return "gzip"
        elif lower_path.endswith(".bz2"):
            return "bz2"
        elif lower_path.endswith(".xz"):
            return "xz"
        return None

    def preview(self, n_rows: int = 5, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Get a preview of the CSV data.
        
        Args:
            n_rows: Number of rows to preview.
            columns: Optional list of columns to include.
            
        Returns:
            DataFrame with the first n rows.
        """
        if columns:
            self.validate_columns(columns)

        return pd.read_csv(
            self.file_path,
            encoding=self.encoding,
            delimiter=self.delimiter,
            usecols=columns,
            nrows=n_rows,
            low_memory=True,
        )

    def estimate_memory_usage(self, columns: Optional[List[str]] = None) -> int:
        """Estimate memory usage for loading the full file.
        
        Args:
            columns: Optional list of columns to estimate for.
            
        Returns:
            Estimated memory usage in bytes.
        """
        sample = pd.read_csv(
            self.file_path,
            encoding=self.encoding,
            delimiter=self.delimiter,
            usecols=columns,
            nrows=1000,
            low_memory=True,
        )

        sample_memory = sample.memory_usage(deep=True).sum()
        row_count = self.get_row_count() or 0
        sample_rows = len(sample)

        if sample_rows == 0:
            return 0

        return int((sample_memory / sample_rows) * row_count)
