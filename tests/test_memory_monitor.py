"""Tests for the memory monitoring utilities."""

import gc
import unittest
from unittest.mock import MagicMock, patch

from andes_dal.memory_monitor import (
    MemoryMonitor,
    MemoryReport,
    MemorySnapshot,
    memory_tracked,
)


class TestMemorySnapshot(unittest.TestCase):
    """Tests for MemorySnapshot dataclass."""

    def test_rss_mb_conversion(self):
        """Test RSS bytes to MB conversion."""
        from datetime import datetime
        snapshot = MemorySnapshot(
            timestamp=datetime.now(),
            rss_bytes=104857600,  # 100 MB
            vms_bytes=209715200,  # 200 MB
            percent=5.0,
            available_system_bytes=8589934592,  # 8 GB
            total_system_bytes=17179869184,  # 16 GB
        )
        self.assertAlmostEqual(snapshot.rss_mb, 100.0, places=1)
        self.assertAlmostEqual(snapshot.vms_mb, 200.0, places=1)

    def test_to_dict(self):
        """Test conversion to dictionary."""
        from datetime import datetime
        timestamp = datetime.now()
        snapshot = MemorySnapshot(
            timestamp=timestamp,
            rss_bytes=100,
            vms_bytes=200,
            percent=5.0,
            available_system_bytes=8000,
            total_system_bytes=16000,
        )
        result = snapshot.to_dict()
        
        self.assertEqual(result["rss_bytes"], 100)
        self.assertEqual(result["vms_bytes"], 200)
        self.assertEqual(result["percent"], 5.0)
        self.assertEqual(result["timestamp"], timestamp.isoformat())


class TestMemoryReport(unittest.TestCase):
    """Tests for MemoryReport dataclass."""

    def setUp(self):
        """Set up test fixtures."""
        from datetime import datetime
        self.start_snapshot = MemorySnapshot(
            timestamp=datetime.now(),
            rss_bytes=100000000,  # 100 MB
            vms_bytes=200000000,
            percent=5.0,
            available_system_bytes=8000000000,
            total_system_bytes=16000000000,
        )
        self.end_snapshot = MemorySnapshot(
            timestamp=datetime.now(),
            rss_bytes=150000000,  # 150 MB
            vms_bytes=250000000,
            percent=7.5,
            available_system_bytes=7950000000,
            total_system_bytes=16000000000,
        )

    def test_memory_delta(self):
        """Test memory delta calculation."""
        report = MemoryReport(
            operation_name="test_op",
            start_snapshot=self.start_snapshot,
            end_snapshot=self.end_snapshot,
            peak_rss_bytes=160000000,
        )
        self.assertEqual(report.memory_delta_bytes, 50000000)
        self.assertAlmostEqual(report.memory_delta_mb, 47.68, places=1)

    def test_summary(self):
        """Test summary generation."""
        report = MemoryReport(
            operation_name="test_op",
            start_snapshot=self.start_snapshot,
            end_snapshot=self.end_snapshot,
            peak_rss_bytes=160000000,
        )
        summary = report.summary()
        
        self.assertIn("test_op", summary)
        self.assertIn("Delta:", summary)
        self.assertIn("Peak RSS:", summary)


class TestMemoryMonitor(unittest.TestCase):
    """Tests for MemoryMonitor class."""

    def test_take_snapshot(self):
        """Test taking a memory snapshot."""
        monitor = MemoryMonitor()
        snapshot = monitor.take_snapshot()
        
        self.assertIsInstance(snapshot, MemorySnapshot)
        self.assertGreater(snapshot.rss_bytes, 0)
        self.assertGreater(snapshot.total_system_bytes, 0)

    def test_get_current_rss(self):
        """Test getting current RSS values."""
        monitor = MemoryMonitor()
        rss_bytes = monitor.get_current_rss_bytes()
        rss_mb = monitor.get_current_rss_mb()
        
        self.assertGreater(rss_bytes, 0)
        self.assertAlmostEqual(rss_mb, rss_bytes / (1024 * 1024), places=2)

    def test_get_available_memory(self):
        """Test getting available memory."""
        monitor = MemoryMonitor()
        available_bytes = monitor.get_available_memory_bytes()
        available_mb = monitor.get_available_memory_mb()
        
        self.assertGreater(available_bytes, 0)
        self.assertAlmostEqual(available_mb, available_bytes / (1024 * 1024), places=2)

    def test_track_operation(self):
        """Test tracking an operation."""
        monitor = MemoryMonitor()
        
        with monitor.track_operation("test_operation"):
            # Allocate some memory
            data = [i for i in range(100000)]
        
        report = monitor.last_report
        self.assertIsNotNone(report)
        self.assertEqual(report.operation_name, "test_operation")
        self.assertIsNotNone(report.start_snapshot)
        self.assertIsNotNone(report.end_snapshot)

    def test_track_operation_with_intermediate_snapshots(self):
        """Test tracking with intermediate snapshots."""
        monitor = MemoryMonitor()
        
        with monitor.track_operation("test_operation") as m:
            data1 = [i for i in range(50000)]
            m.take_snapshot()
            data2 = [i for i in range(50000)]
            m.take_snapshot()
        
        report = monitor.last_report
        self.assertEqual(len(report.intermediate_snapshots), 2)

    def test_all_reports(self):
        """Test getting all reports."""
        monitor = MemoryMonitor()
        
        with monitor.track_operation("op1"):
            pass
        with monitor.track_operation("op2"):
            pass
        
        reports = monitor.all_reports
        self.assertEqual(len(reports), 2)
        self.assertEqual(reports[0].operation_name, "op1")
        self.assertEqual(reports[1].operation_name, "op2")

    def test_clear_history(self):
        """Test clearing history."""
        monitor = MemoryMonitor()
        monitor.take_snapshot()
        
        with monitor.track_operation("test"):
            pass
        
        monitor.clear_history()
        
        self.assertEqual(len(monitor.all_snapshots), 0)
        self.assertEqual(len(monitor.all_reports), 0)

    def test_format_bytes(self):
        """Test byte formatting."""
        monitor = MemoryMonitor()
        
        self.assertIn("B", monitor.format_bytes(100))
        self.assertIn("KB", monitor.format_bytes(1024))
        self.assertIn("MB", monitor.format_bytes(1024 * 1024))
        self.assertIn("GB", monitor.format_bytes(1024 * 1024 * 1024))


class TestMemoryTrackedDecorator(unittest.TestCase):
    """Tests for the memory_tracked decorator."""

    def test_decorator_basic(self):
        """Test basic decorator functionality."""
        @memory_tracked("test_func")
        def sample_func():
            return [i for i in range(10000)]
        
        result = sample_func()
        self.assertEqual(len(result), 10000)
        self.assertIsNotNone(sample_func.last_memory_report)
        self.assertEqual(sample_func.last_memory_report.operation_name, "test_func")

    def test_decorator_without_name(self):
        """Test decorator using function name."""
        @memory_tracked()
        def my_function():
            return 42
        
        result = my_function()
        self.assertEqual(result, 42)
        self.assertEqual(my_function.last_memory_report.operation_name, "my_function")

    def test_decorator_preserves_function_metadata(self):
        """Test that decorator preserves function metadata."""
        @memory_tracked("test")
        def documented_func():
            """This is a docstring."""
            pass
        
        self.assertEqual(documented_func.__name__, "documented_func")
        self.assertEqual(documented_func.__doc__, "This is a docstring.")


if __name__ == "__main__":
    unittest.main()
