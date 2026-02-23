"""Tests for the CSV data loader."""

import os
import tempfile
import unittest

import pandas as pd

from andes_dal.base import DataLoaderConfig, FileMetadata, SchemaInfo
from andes_dal.csv_loader import CSVLoader


class TestCSVLoader(unittest.TestCase):
    """Tests for CSVLoader class."""

    @classmethod
    def setUpClass(cls):
        """Create temporary CSV files for testing."""
        cls.temp_dir = tempfile.mkdtemp()
        
        # Create a simple CSV file
        cls.simple_csv = os.path.join(cls.temp_dir, "simple.csv")
        df = pd.DataFrame({
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
            "value": [10.5, 20.3, 30.1, 40.7, 50.2],
            "active": [True, False, True, True, False],
        })
        df.to_csv(cls.simple_csv, index=False)
        
        # Create a larger CSV for chunked testing
        cls.large_csv = os.path.join(cls.temp_dir, "large.csv")
        large_df = pd.DataFrame({
            "id": range(1000),
            "value": [i * 0.5 for i in range(1000)],
            "category": [f"cat_{i % 10}" for i in range(1000)],
        })
        large_df.to_csv(cls.large_csv, index=False)
        
        # Create a CSV with null values
        cls.nullable_csv = os.path.join(cls.temp_dir, "nullable.csv")
        nullable_df = pd.DataFrame({
            "id": [1, 2, 3],
            "name": ["Alice", None, "Charlie"],
            "value": [10.5, 20.3, None],
        })
        nullable_df.to_csv(cls.nullable_csv, index=False)

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_init_valid_file(self):
        """Test initialization with valid CSV file."""
        loader = CSVLoader(self.simple_csv)
        self.assertEqual(loader.file_path, self.simple_csv)

    def test_init_file_not_found(self):
        """Test initialization with non-existent file."""
        with self.assertRaises(FileNotFoundError):
            CSVLoader("/nonexistent/path.csv")

    def test_init_invalid_extension(self):
        """Test initialization with non-CSV file."""
        invalid_file = os.path.join(self.temp_dir, "test.txt")
        with open(invalid_file, "w") as f:
            f.write("test")
        
        with self.assertRaises(ValueError):
            CSVLoader(invalid_file)

    def test_load_default(self):
        """Test loading without configuration."""
        loader = CSVLoader(self.simple_csv)
        df = loader.load()
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 5)
        self.assertEqual(list(df.columns), ["id", "name", "value", "active"])

    def test_load_with_columns(self):
        """Test loading with column selection."""
        loader = CSVLoader(self.simple_csv)
        config = DataLoaderConfig(columns=["id", "name"])
        df = loader.load(config)
        
        self.assertEqual(list(df.columns), ["id", "name"])

    def test_load_with_invalid_columns(self):
        """Test loading with invalid column names."""
        loader = CSVLoader(self.simple_csv)
        config = DataLoaderConfig(columns=["id", "nonexistent"])
        
        with self.assertRaises(ValueError):
            loader.load(config)

    def test_load_chunked(self):
        """Test chunked loading."""
        loader = CSVLoader(self.large_csv)
        chunks = list(loader.load_chunked(chunk_size=100))
        
        self.assertEqual(len(chunks), 10)
        for chunk in chunks:
            self.assertEqual(len(chunk), 100)

    def test_load_chunked_with_columns(self):
        """Test chunked loading with column selection."""
        loader = CSVLoader(self.large_csv)
        chunks = list(loader.load_chunked(chunk_size=100, columns=["id"]))
        
        for chunk in chunks:
            self.assertEqual(list(chunk.columns), ["id"])

    def test_load_lazy(self):
        """Test lazy loading."""
        loader = CSVLoader(self.large_csv)
        chunks = list(loader.load_lazy())
        
        total_rows = sum(len(chunk) for chunk in chunks)
        self.assertEqual(total_rows, 1000)

    def test_load_lazy_with_columns(self):
        """Test lazy loading with column selection."""
        loader = CSVLoader(self.large_csv)
        chunks = list(loader.load_lazy(columns=["id", "value"]))
        
        for chunk in chunks:
            self.assertEqual(set(chunk.columns), {"id", "value"})

    def test_get_schema(self):
        """Test schema retrieval."""
        loader = CSVLoader(self.simple_csv)
        schema = loader.get_schema()
        
        self.assertIsInstance(schema, SchemaInfo)
        self.assertEqual(schema.column_names, ["id", "name", "value", "active"])
        self.assertIn("id", schema.column_types)
        self.assertIn("name", schema.column_types)

    def test_get_schema_caching(self):
        """Test that schema is cached."""
        loader = CSVLoader(self.simple_csv)
        schema1 = loader.get_schema()
        schema2 = loader.get_schema()
        
        self.assertIs(schema1, schema2)

    def test_get_metadata(self):
        """Test metadata retrieval."""
        loader = CSVLoader(self.simple_csv)
        metadata = loader.get_metadata()
        
        self.assertIsInstance(metadata, FileMetadata)
        self.assertEqual(metadata.file_path, self.simple_csv)
        self.assertEqual(metadata.format, "csv")
        self.assertEqual(metadata.column_count, 4)
        self.assertEqual(metadata.row_count, 5)

    def test_get_columns(self):
        """Test column names retrieval."""
        loader = CSVLoader(self.simple_csv)
        columns = loader.get_columns()
        
        self.assertEqual(columns, ["id", "name", "value", "active"])

    def test_get_row_count(self):
        """Test row count retrieval."""
        loader = CSVLoader(self.simple_csv)
        count = loader.get_row_count()
        
        self.assertEqual(count, 5)

    def test_preview(self):
        """Test data preview."""
        loader = CSVLoader(self.large_csv)
        preview = loader.preview(n_rows=3)
        
        self.assertEqual(len(preview), 3)

    def test_preview_with_columns(self):
        """Test data preview with column selection."""
        loader = CSVLoader(self.large_csv)
        preview = loader.preview(n_rows=3, columns=["id"])
        
        self.assertEqual(len(preview), 3)
        self.assertEqual(list(preview.columns), ["id"])

    def test_estimate_memory_usage(self):
        """Test memory usage estimation."""
        loader = CSVLoader(self.large_csv)
        estimate = loader.estimate_memory_usage()
        
        self.assertGreater(estimate, 0)

    def test_estimate_memory_usage_with_columns(self):
        """Test memory estimation with column selection."""
        loader = CSVLoader(self.large_csv)
        full_estimate = loader.estimate_memory_usage()
        partial_estimate = loader.estimate_memory_usage(columns=["id"])
        
        self.assertLess(partial_estimate, full_estimate)

    def test_nullable_schema(self):
        """Test schema with nullable columns."""
        loader = CSVLoader(self.nullable_csv)
        schema = loader.get_schema()
        
        self.assertTrue(schema.nullable["name"])
        self.assertTrue(schema.nullable["value"])

    def test_config_lazy_load(self):
        """Test lazy loading through config."""
        loader = CSVLoader(self.large_csv)
        config = DataLoaderConfig(lazy_load=True)
        result = loader.load(config)
        
        # Should return a generator
        self.assertTrue(hasattr(result, "__iter__"))
        self.assertTrue(hasattr(result, "__next__"))

    def test_config_chunk_size(self):
        """Test chunked loading through config."""
        loader = CSVLoader(self.large_csv)
        config = DataLoaderConfig(chunk_size=200)
        result = loader.load(config)
        
        # Should return a generator
        self.assertTrue(hasattr(result, "__iter__"))


if __name__ == "__main__":
    unittest.main()
