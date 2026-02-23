"""Tests for the unified data loader interface."""

import os
import tempfile
import unittest

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from andes_dal.base import DataLoaderConfig, FileMetadata, SchemaInfo
from andes_dal.unified_interface import FileFormat, UnifiedDataLoader, load_file


class TestUnifiedDataLoader(unittest.TestCase):
    """Tests for UnifiedDataLoader class."""

    @classmethod
    def setUpClass(cls):
        """Create temporary test files."""
        cls.temp_dir = tempfile.mkdtemp()
        
        # Create a CSV file
        cls.csv_file = os.path.join(cls.temp_dir, "test.csv")
        csv_df = pd.DataFrame({
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
            "value": [10.5, 20.3, 30.1, 40.7, 50.2],
        })
        csv_df.to_csv(cls.csv_file, index=False)
        
        # Create a Parquet file
        cls.parquet_file = os.path.join(cls.temp_dir, "test.parquet")
        parquet_df = pd.DataFrame({
            "id": range(1000),
            "value": [i * 0.5 for i in range(1000)],
            "category": [f"cat_{i % 10}" for i in range(1000)],
        })
        table = pa.Table.from_pandas(parquet_df)
        pq.write_table(table, cls.parquet_file, row_group_size=100)

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_init_csv(self):
        """Test initialization with CSV file."""
        loader = UnifiedDataLoader(self.csv_file)
        self.assertEqual(loader.format, FileFormat.CSV)

    def test_init_parquet(self):
        """Test initialization with Parquet file."""
        loader = UnifiedDataLoader(self.parquet_file)
        self.assertEqual(loader.format, FileFormat.PARQUET)

    def test_init_file_not_found(self):
        """Test initialization with non-existent file."""
        with self.assertRaises(FileNotFoundError):
            UnifiedDataLoader("/nonexistent/file.csv")

    def test_init_unsupported_format(self):
        """Test initialization with unsupported format."""
        unsupported = os.path.join(self.temp_dir, "test.json")
        with open(unsupported, "w") as f:
            f.write("{}")
        
        with self.assertRaises(ValueError):
            UnifiedDataLoader(unsupported)

    def test_load_csv(self):
        """Test loading CSV data."""
        loader = UnifiedDataLoader(self.csv_file)
        df = loader.load()
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 5)

    def test_load_parquet(self):
        """Test loading Parquet data."""
        loader = UnifiedDataLoader(self.parquet_file)
        df = loader.load()
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 1000)

    def test_load_with_columns(self):
        """Test loading with column selection."""
        loader = UnifiedDataLoader(self.csv_file)
        df = loader.load(columns=["id", "name"])
        
        self.assertEqual(set(df.columns), {"id", "name"})

    def test_load_chunked(self):
        """Test chunked loading."""
        loader = UnifiedDataLoader(self.parquet_file)
        chunks = list(loader.load_chunked(chunk_size=100))
        
        total_rows = sum(len(chunk) for chunk in chunks)
        self.assertEqual(total_rows, 1000)

    def test_load_lazy(self):
        """Test lazy loading."""
        loader = UnifiedDataLoader(self.parquet_file)
        chunks = list(loader.load_lazy())
        
        total_rows = sum(len(chunk) for chunk in chunks)
        self.assertEqual(total_rows, 1000)

    def test_get_schema_csv(self):
        """Test schema retrieval for CSV."""
        loader = UnifiedDataLoader(self.csv_file)
        schema = loader.get_schema()
        
        self.assertIsInstance(schema, SchemaInfo)
        self.assertEqual(set(schema.column_names), {"id", "name", "value"})

    def test_get_schema_parquet(self):
        """Test schema retrieval for Parquet."""
        loader = UnifiedDataLoader(self.parquet_file)
        schema = loader.get_schema()
        
        self.assertIsInstance(schema, SchemaInfo)
        self.assertEqual(set(schema.column_names), {"id", "value", "category"})

    def test_get_metadata_csv(self):
        """Test metadata retrieval for CSV."""
        loader = UnifiedDataLoader(self.csv_file)
        metadata = loader.get_metadata()
        
        self.assertIsInstance(metadata, FileMetadata)
        self.assertEqual(metadata.format, "csv")

    def test_get_metadata_parquet(self):
        """Test metadata retrieval for Parquet."""
        loader = UnifiedDataLoader(self.parquet_file)
        metadata = loader.get_metadata()
        
        self.assertIsInstance(metadata, FileMetadata)
        self.assertEqual(metadata.format, "parquet")

    def test_get_columns(self):
        """Test column names retrieval."""
        loader = UnifiedDataLoader(self.csv_file)
        columns = loader.get_columns()
        
        self.assertEqual(set(columns), {"id", "name", "value"})

    def test_get_row_count(self):
        """Test row count retrieval."""
        loader = UnifiedDataLoader(self.csv_file)
        count = loader.get_row_count()
        
        self.assertEqual(count, 5)

    def test_preview(self):
        """Test data preview."""
        loader = UnifiedDataLoader(self.parquet_file)
        preview = loader.preview(n_rows=3)
        
        self.assertEqual(len(preview), 3)

    def test_estimate_memory_usage(self):
        """Test memory usage estimation."""
        loader = UnifiedDataLoader(self.parquet_file)
        estimate = loader.estimate_memory_usage()
        
        self.assertGreater(estimate, 0)

    def test_memory_monitoring_enabled(self):
        """Test with memory monitoring enabled."""
        loader = UnifiedDataLoader(self.csv_file, enable_memory_monitoring=True)
        df = loader.load()
        
        report = loader.get_memory_report()
        self.assertIsNotNone(report)

    def test_memory_monitoring_disabled(self):
        """Test with memory monitoring disabled."""
        loader = UnifiedDataLoader(self.csv_file, enable_memory_monitoring=False)
        df = loader.load()
        
        report = loader.get_memory_report()
        self.assertIsNone(report)

    def test_get_current_memory_usage(self):
        """Test getting current memory usage."""
        loader = UnifiedDataLoader(self.csv_file)
        usage = loader.get_current_memory_usage()
        
        self.assertIn("rss_mb", usage)
        self.assertIn("vms_mb", usage)
        self.assertIn("percent", usage)
        self.assertIn("available_system_mb", usage)

    def test_from_path(self):
        """Test factory method."""
        loader = UnifiedDataLoader.from_path(self.csv_file)
        
        self.assertIsInstance(loader, UnifiedDataLoader)
        self.assertEqual(loader.format, FileFormat.CSV)

    def test_supported_formats(self):
        """Test getting supported formats."""
        formats = UnifiedDataLoader.supported_formats()
        
        self.assertIn(".csv", formats)
        self.assertIn(".parquet", formats)

    def test_repr(self):
        """Test string representation."""
        loader = UnifiedDataLoader(self.csv_file)
        repr_str = repr(loader)
        
        self.assertIn("UnifiedDataLoader", repr_str)
        self.assertIn("csv", repr_str)


class TestLoadFileFunction(unittest.TestCase):
    """Tests for the load_file convenience function."""

    @classmethod
    def setUpClass(cls):
        """Create temporary test files."""
        cls.temp_dir = tempfile.mkdtemp()
        
        cls.csv_file = os.path.join(cls.temp_dir, "test.csv")
        df = pd.DataFrame({
            "id": [1, 2, 3],
            "name": ["A", "B", "C"],
        })
        df.to_csv(cls.csv_file, index=False)

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_load_file_basic(self):
        """Test basic file loading."""
        df = load_file(self.csv_file)
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 3)

    def test_load_file_with_columns(self):
        """Test file loading with column selection."""
        df = load_file(self.csv_file, columns=["id"])
        
        self.assertEqual(list(df.columns), ["id"])

    def test_load_file_chunked(self):
        """Test chunked file loading."""
        chunks = load_file(self.csv_file, chunk_size=1)
        
        # Should return a generator
        self.assertTrue(hasattr(chunks, "__iter__"))

    def test_load_file_lazy(self):
        """Test lazy file loading."""
        chunks = load_file(self.csv_file, lazy_load=True)
        
        # Should return a generator
        self.assertTrue(hasattr(chunks, "__iter__"))


class TestFileFormat(unittest.TestCase):
    """Tests for FileFormat enum."""

    def test_enum_values(self):
        """Test enum values."""
        self.assertEqual(FileFormat.CSV.value, "csv")
        self.assertEqual(FileFormat.PARQUET.value, "parquet")


if __name__ == "__main__":
    unittest.main()
