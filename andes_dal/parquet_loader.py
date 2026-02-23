"""
Memory-efficient Parquet data loader.

Provides lazy loading, chunked reading, and column pruning capabilities
for Parquet files leveraging the columnar storage format for optimal
memory efficiency.
"""

import os
from typing import Any, Dict, Generator, List, Optional, Union

import pandas as pd
import pyarrow.parquet as pq

from .base import DataLoader, DataLoaderConfig, FileMetadata, SchemaInfo


class ParquetLoader(DataLoader):
    """Memory-efficient Parquet file loader.
    
    Implements lazy loading, chunked reading, and column pruning for Parquet files.
    Leverages PyArrow for efficient columnar data access.
    
    Attributes:
        file_path: Path to the Parquet file.
    """

    DEFAULT_BATCH_SIZE = 65536  # Default PyArrow batch size

    def __init__(self, file_path: str):
        """Initialize the Parquet loader.
        
        Args:
            file_path: Path to the Parquet file.
            
        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a Parquet file.
        """
        super().__init__(file_path)
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Parquet file not found: {file_path}")
        
        if not file_path.lower().endswith(".parquet"):
            raise ValueError(f"Expected Parquet file, got: {file_path}")
        
        self._parquet_file: Optional[pq.ParquetFile] = None
        self._schema_cache: Optional[SchemaInfo] = None
        self._metadata_cache: Optional[pq.FileMetaData] = None

    @property
    def parquet_file(self) -> pq.ParquetFile:
        """Get the ParquetFile object, lazily initialized."""
        if self._parquet_file is None:
            self._parquet_file = pq.ParquetFile(self.file_path)
        return self._parquet_file

    @property
    def parquet_metadata(self) -> pq.FileMetaData:
        """Get the Parquet file metadata."""
        if self._metadata_cache is None:
            self._metadata_cache = self.parquet_file.metadata
        return self._metadata_cache

    def load(
        self,
        config: Optional[DataLoaderConfig] = None,
    ) -> Union[pd.DataFrame, Generator[pd.DataFrame, None, None]]:
        """Load Parquet data with the specified configuration.
        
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

        return pq.read_table(
            self.file_path,
            columns=config.columns,
        ).to_pandas()

    def load_chunked(
        self,
        chunk_size: int,
        columns: Optional[List[str]] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """Load Parquet data in chunks for memory-efficient processing.
        
        Uses row groups and batching to efficiently read data in chunks.
        
        Args:
            chunk_size: Approximate number of rows per chunk.
            columns: Optional list of columns to load (column pruning).
            
        Yields:
            DataFrame chunks of approximately the specified size.
        """
        if columns:
            self.validate_columns(columns)

        buffer = pd.DataFrame()
        
        for batch in self.parquet_file.iter_batches(
            batch_size=chunk_size,
            columns=columns,
        ):
            batch_df = batch.to_pandas()
            buffer = pd.concat([buffer, batch_df], ignore_index=True)
            
            while len(buffer) >= chunk_size:
                yield buffer.iloc[:chunk_size]
                buffer = buffer.iloc[chunk_size:].reset_index(drop=True)
        
        if len(buffer) > 0:
            yield buffer

    def load_lazy(
        self,
        columns: Optional[List[str]] = None,
    ) -> Generator[pd.DataFrame, None, None]:
        """Lazily load Parquet data by row groups.
        
        Parquet files are organized into row groups which are natural units
        for lazy loading. This method yields one DataFrame per row group.
        
        Args:
            columns: Optional list of columns to load (column pruning).
            
        Yields:
            DataFrame for each row group in the file.
        """
        if columns:
            self.validate_columns(columns)

        for batch in self.parquet_file.iter_batches(
            batch_size=self.DEFAULT_BATCH_SIZE,
            columns=columns,
        ):
            yield batch.to_pandas()

    def load_row_groups(
        self,
        row_groups: List[int],
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Load specific row groups from the Parquet file.
        
        Useful for parallel processing or selective data access.
        
        Args:
            row_groups: List of row group indices to load.
            columns: Optional list of columns to load.
            
        Returns:
            DataFrame containing data from specified row groups.
        """
        if columns:
            self.validate_columns(columns)

        tables = []
        for rg in row_groups:
            if rg < 0 or rg >= self.parquet_metadata.num_row_groups:
                raise ValueError(
                    f"Row group {rg} out of range. "
                    f"File has {self.parquet_metadata.num_row_groups} row groups."
                )
            table = self.parquet_file.read_row_group(rg, columns=columns)
            tables.append(table)

        import pyarrow as pa
        combined = pa.concat_tables(tables)
        return combined.to_pandas()

    def get_schema(self) -> SchemaInfo:
        """Get schema information for the Parquet file.
        
        Parquet stores schema information in metadata, so this is efficient.
        
        Returns:
            SchemaInfo containing column names, types, and nullability.
        """
        if self._schema_cache is not None:
            return self._schema_cache

        schema = self.parquet_file.schema_arrow
        
        column_names = [field.name for field in schema]
        column_types = {field.name: str(field.type) for field in schema}
        nullable = {field.name: field.nullable for field in schema}

        self._schema_cache = SchemaInfo(
            column_names=column_names,
            column_types=column_types,
            nullable=nullable,
        )
        return self._schema_cache

    def get_metadata(self) -> FileMetadata:
        """Get metadata information about the Parquet file.
        
        Returns:
            FileMetadata containing comprehensive file information.
        """
        file_size = os.path.getsize(self.file_path)
        schema = self.get_schema()
        metadata = self.parquet_metadata

        row_group_info = []
        for i in range(metadata.num_row_groups):
            rg = metadata.row_group(i)
            row_group_info.append({
                "index": i,
                "num_rows": rg.num_rows,
                "total_byte_size": rg.total_byte_size,
            })

        return FileMetadata(
            file_path=self.file_path,
            file_size_bytes=file_size,
            row_count=metadata.num_rows,
            column_count=len(schema.column_names),
            format="parquet",
            compression=self._get_compression(),
            additional_info={
                "num_row_groups": metadata.num_row_groups,
                "row_groups": row_group_info,
                "created_by": metadata.created_by if metadata.created_by else None,
                "format_version": str(metadata.format_version) if hasattr(metadata, 'format_version') else None,
            },
        )

    def get_columns(self) -> List[str]:
        """Get the list of column names in the Parquet file.
        
        Returns:
            List of column names.
        """
        return [field.name for field in self.parquet_file.schema_arrow]

    def get_row_count(self) -> Optional[int]:
        """Get the number of rows in the Parquet file.
        
        Parquet stores row count in metadata, so this is very efficient.
        
        Returns:
            Total number of rows in the file.
        """
        return self.parquet_metadata.num_rows

    def get_row_group_count(self) -> int:
        """Get the number of row groups in the file.
        
        Returns:
            Number of row groups.
        """
        return self.parquet_metadata.num_row_groups

    def get_row_group_info(self, row_group_index: int) -> Dict[str, Any]:
        """Get information about a specific row group.
        
        Args:
            row_group_index: Index of the row group.
            
        Returns:
            Dictionary with row group information.
        """
        if row_group_index < 0 or row_group_index >= self.parquet_metadata.num_row_groups:
            raise ValueError(
                f"Row group {row_group_index} out of range. "
                f"File has {self.parquet_metadata.num_row_groups} row groups."
            )
        
        rg = self.parquet_metadata.row_group(row_group_index)
        
        column_info = []
        for i in range(rg.num_columns):
            col = rg.column(i)
            column_info.append({
                "name": col.path_in_schema,
                "compression": str(col.compression) if col.compression else None,
                "total_compressed_size": col.total_compressed_size,
                "total_uncompressed_size": col.total_uncompressed_size,
            })

        return {
            "index": row_group_index,
            "num_rows": rg.num_rows,
            "total_byte_size": rg.total_byte_size,
            "columns": column_info,
        }

    def _get_compression(self) -> Optional[str]:
        """Get the compression codec used in the file.
        
        Returns:
            Compression codec name or None if not compressed.
        """
        if self.parquet_metadata.num_row_groups == 0:
            return None
        
        rg = self.parquet_metadata.row_group(0)
        if rg.num_columns == 0:
            return None
        
        compression = rg.column(0).compression
        return str(compression) if compression else None

    def preview(self, n_rows: int = 5, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Get a preview of the Parquet data.
        
        Args:
            n_rows: Number of rows to preview.
            columns: Optional list of columns to include.
            
        Returns:
            DataFrame with the first n rows.
        """
        if columns:
            self.validate_columns(columns)

        table = pq.read_table(
            self.file_path,
            columns=columns,
        )
        return table.slice(0, n_rows).to_pandas()

    def estimate_memory_usage(self, columns: Optional[List[str]] = None) -> int:
        """Estimate memory usage for loading the full file.
        
        Uses uncompressed sizes from metadata for estimation.
        
        Args:
            columns: Optional list of columns to estimate for.
            
        Returns:
            Estimated memory usage in bytes.
        """
        if columns:
            self.validate_columns(columns)
            column_set = set(columns)
        else:
            column_set = None

        total_size = 0
        for i in range(self.parquet_metadata.num_row_groups):
            rg = self.parquet_metadata.row_group(i)
            for j in range(rg.num_columns):
                col = rg.column(j)
                if column_set is None or col.path_in_schema in column_set:
                    total_size += col.total_uncompressed_size

        return total_size
