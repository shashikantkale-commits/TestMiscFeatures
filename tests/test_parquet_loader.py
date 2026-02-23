"""Tests for the Parquet data loader."""

import os
import tempfile
import unittest

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from andes_dal.base import DataLoaderConfig, FileMetadata, SchemaInfo
from andes_dal.parquet_loader import ParquetLoader


class TestParquetLoader(unittest.TestCase):
    """Tests for ParquetLoader class."""

    @classmethod
    def setUpClass(cls):
        """Create temporary Parquet files for testing."""
        cls.temp_dir = tempfile.mkdtemp()
        
        # Create a simple Parquet file
        cls.simple_parquet = os.path.join(cls.temp_dir, "simple.parquet")
        df = pd.DataFrame({
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
            "value": [10.5, 20.3, 30.1, 40.7, 50.2],
            "active": [True, False, True, True, False],
        })
        df.to_parquet(cls.simple_parquet, engine="pyarrow")
        
        # Create a larger Parquet file with multiple row groups
        cls.large_parquet = os.path.join(cls.temp_dir, "large.parquet")
        large_df = pd.DataFrame({
            "id": range(10000),
            "value": [i * 0.5 for i in range(10000)],
            "category": [f"cat_{i % 10}" for i in range(10000)],
        })
        table = pa.Table.from_pandas(large_df)
        pq.write_table(table, cls.large_parquet, row_group_size=1000)
        
        # Create a compressed Parquet file
        cls.compressed_parquet = os.path.join(cls.temp_dir, "compressed.parquet")
        compressed_df = pd.DataFrame({
            "id": range(100),
            "data": ["text" * 100 for _ in range(100)],
        })
        compressed_df.to_parquet(cls.compressed_parquet, engine="pyarrow", compression="snappy")

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_init_valid_file(self):
        """Test initialization with valid Parquet file."""
        loader = ParquetLoader(self.simple_parquet)
        self.assertEqual(loader.file_path, self.simple_parquet)

    def test_init_file_not_found(self):
        """Test initialization with non-existent file."""
        with self.assertRaises(FileNotFoundError):
            ParquetLoader("/nonexistent/path.parquet")

    def test_init_invalid_extension(self):
        """Test initialization with non-Parquet file."""
        invalid_file = os.path.join(self.temp_dir, "test.txt")
        with open(invalid_file, "w") as f:
            f.write("test")
        
        with self.assertRaises(ValueError):
            ParquetLoader(invalid_file)

    def test_load_default(self):
        """Test loading without configuration."""
        loader = ParquetLoader(self.simple_parquet)
        df = loader.load()
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 5)
        self.assertEqual(set(df.columns), {"id", "name", "value", "active"})

    def test_load_with_columns(self):
        """Test loading with column selection."""
        loader = ParquetLoader(self.simple_parquet)
        config = DataLoaderConfig(columns=["id", "name"])
        df = loader.load(config)
        
        self.assertEqual(set(df.columns), {"id", "name"})

    def test_load_with_invalid_columns(self):
        """Test loading with invalid column names."""
        loader = ParquetLoader(self.simple_parquet)
        config = DataLoaderConfig(columns=["id", "nonexistent"])
        
        with self.assertRaises(ValueError):
            loader.load(config)

    def test_load_chunked(self):
        """Test chunked loading."""
        loader = ParquetLoader(self.large_parquet)
        chunks = list(loader.load_chunked(chunk_size=1000))
        
        total_rows = sum(len(chunk) for chunk in chunks)
        self.assertEqual(total_rows, 10000)
        
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 1000)

    def test_load_chunked_with_columns(self):
        """Test chunked loading with column selection."""
        loader = ParquetLoader(self.large_parquet)
        chunks = list(loader.load_chunked(chunk_size=1000, columns=["id"]))
        
        for chunk in chunks:
            self.assertEqual(list(chunk.columns), ["id"])

    def test_load_lazy(self):
        """Test lazy loading."""
        loader = ParquetLoader(self.large_parquet)
        chunks = list(loader.load_lazy())
        
        total_rows = sum(len(chunk) for chunk in chunks)
        self.assertEqual(total_rows, 10000)

    def test_load_lazy_with_columns(self):
        """Test lazy loading with column selection."""
        loader = ParquetLoader(self.large_parquet)
        chunks = list(loader.load_lazy(columns=["id", "value"]))
        
        for chunk in chunks:
            self.assertEqual(set(chunk.columns), {"id", "value"})

    def test_load_row_groups(self):
        """Test loading specific row groups."""
        loader = ParquetLoader(self.large_parquet)
        df = loader.load_row_groups([0, 1])
        
        self.assertEqual(len(df), 2000)  # Two row groups of 1000 rows each

    def test_load_row_groups_invalid_index(self):
        """Test loading with invalid row group index."""
        loader = ParquetLoader(self.large_parquet)
        
        with self.assertRaises(ValueError):
            loader.load_row_groups([999])

    def test_get_schema(self):
        """Test schema retrieval."""
        loader = ParquetLoader(self.simple_parquet)
        schema = loader.get_schema()
        
        self.assertIsInstance(schema, SchemaInfo)
        self.assertEqual(set(schema.column_names), {"id", "name", "value", "active"})
        self.assertIn("id", schema.column_types)
        self.assertIn("name", schema.column_types)

    def test_get_schema_caching(self):
        """Test that schema is cached."""
        loader = ParquetLoader(self.simple_parquet)
        schema1 = loader.get_schema()
        schema2 = loader.get_schema()
        
        self.assertIs(schema1, schema2)

    def test_get_metadata(self):
        """Test metadata retrieval."""
        loader = ParquetLoader(self.simple_parquet)
        metadata = loader.get_metadata()
        
        self.assertIsInstance(metadata, FileMetadata)
        self.assertEqual(metadata.file_path, self.simple_parquet)
        self.assertEqual(metadata.format, "parquet")
        self.assertEqual(metadata.column_count, 4)
        self.assertEqual(metadata.row_count, 5)

    def test_get_metadata_row_groups(self):
        """Test metadata includes row group information."""
        loader = ParquetLoader(self.large_parquet)
        metadata = loader.get_metadata()
        
        self.assertIn("num_row_groups", metadata.additional_info)
        self.assertEqual(metadata.additional_info["num_row_groups"], 10)

    def test_get_columns(self):
        """Test column names retrieval."""
        loader = ParquetLoader(self.simple_parquet)
        columns = loader.get_columns()
        
        self.assertEqual(set(columns), {"id", "name", "value", "active"})

    def test_get_row_count(self):
        """Test row count retrieval."""
        loader = ParquetLoader(self.simple_parquet)
        count = loader.get_row_count()
        
        self.assertEqual(count, 5)

    def test_get_row_group_count(self):
        """Test row group count retrieval."""
        loader = ParquetLoader(self.large_parquet)
        count = loader.get_row_group_count()
        
        self.assertEqual(count, 10)

    def test_get_row_group_info(self):
        """Test row group info retrieval."""
        loader = ParquetLoader(self.large_parquet)
        info = loader.get_row_group_info(0)
        
        self.assertEqual(info["index"], 0)
        self.assertEqual(info["num_rows"], 1000)
        self.assertIn("columns", info)

    def test_get_row_group_info_invalid_index(self):
        """Test row group info with invalid index."""
        loader = ParquetLoader(self.large_parquet)
        
        with self.assertRaises(ValueError):
            loader.get_row_group_info(999)

    def test_preview(self):
        """Test data preview."""
        loader = ParquetLoader(self.large_parquet)
        preview = loader.preview(n_rows=3)
        
        self.assertEqual(len(preview), 3)

    def test_preview_with_columns(self):
        """Test data preview with column selection."""
        loader = ParquetLoader(self.large_parquet)
        preview = loader.preview(n_rows=3, columns=["id"])
        
        self.assertEqual(len(preview), 3)
        self.assertEqual(list(preview.columns), ["id"])

    def test_estimate_memory_usage(self):
        """Test memory usage estimation."""
        loader = ParquetLoader(self.large_parquet)
        estimate = loader.estimate_memory_usage()
        
        self.assertGreater(estimate, 0)

    def test_estimate_memory_usage_with_columns(self):
        """Test memory estimation with column selection."""
        loader = ParquetLoader(self.large_parquet)
        full_estimate = loader.estimate_memory_usage()
        partial_estimate = loader.estimate_memory_usage(columns=["id"])
        
        self.assertLess(partial_estimate, full_estimate)

    def test_compression_detection(self):
        """Test compression codec detection."""
        loader = ParquetLoader(self.compressed_parquet)
        metadata = loader.get_metadata()
        
        self.assertIsNotNone(metadata.compression)

    def test_config_lazy_load(self):
        """Test lazy loading through config."""
        loader = ParquetLoader(self.large_parquet)
        config = DataLoaderConfig(lazy_load=True)
        result = loader.load(config)
        
        # Should return a generator
        self.assertTrue(hasattr(result, "__iter__"))
        self.assertTrue(hasattr(result, "__next__"))

    def test_config_chunk_size(self):
        """Test chunked loading through config."""
        loader = ParquetLoader(self.large_parquet)
        config = DataLoaderConfig(chunk_size=500)
        result = loader.load(config)
        
        # Should return a generator
        self.assertTrue(hasattr(result, "__iter__"))


if __name__ == "__main__":
    unittest.main()
