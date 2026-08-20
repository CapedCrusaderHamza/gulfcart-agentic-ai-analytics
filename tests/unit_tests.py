import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
import tempfile
import shutil

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.generate_data import generate_analytics_data
from engine.variance_engine import VarianceEngine
from agent.parser import AgentParser, ParsedData
from agent.hitl_gate import HITLGate, ApprovalStatus, AutoApprovalPolicy
from audit.audit_logger import AuditLogger, AuditEvent, AuditLevel
from audit.audit_verifier import AuditVerifier, VerificationStatus


class TestDataGeneration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.original_dir = Path.cwd()
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
        
    def test_generate_data(self):
        df = generate_analytics_data()
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreater(len(df), 0)
        self.assertIn('transaction_id', df.columns)
        self.assertIn('total_price', df.columns)
        
    def test_data_columns(self):
        df = generate_analytics_data()
        
        expected_columns = [
            'transaction_id', 'timestamp', 'customer_id', 'product_category',
            'quantity', 'unit_price', 'discount', 'payment_method', 'region',
            'customer_rating', 'return_flag', 'total_price', 'net_price'
        ]
        
        for col in expected_columns:
            self.assertIn(col, df.columns)


class TestVarianceEngine(unittest.TestCase):
    def setUp(self):
        self.engine = VarianceEngine(seed=42)
        self.temp_dir = tempfile.mkdtemp()
        
        # Create test data
        np.random.seed(42)
        self.test_data = pd.DataFrame({
            'id': range(100),
            'value': np.random.randn(100) * 10 + 50,
            'category': np.random.choice(['A', 'B', 'C'], 100)
        })
        
        self.test_file = Path(self.temp_dir) / 'test_data.parquet'
        self.test_data.to_parquet(self.test_file, index=False)
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
        
    def test_load_data(self):
        df = self.engine.load_data(str(self.test_file))
        
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 100)
        
    def test_calculate_numerical_variance(self):
        self.engine.load_data(str(self.test_file))
        results = self.engine.calculate_numerical_variance(['value'])
        
        self.assertIn('value', results)
        self.assertIn('variance', results['value'])
        self.assertIn('std_dev', results['value'])
        self.assertIn('mean', results['value'])
        
    def test_calculate_categorical_variance(self):
        self.engine.load_data(str(self.test_file))
        results = self.engine.calculate_categorical_variance(['category'])
        
        self.assertIn('category', results)
        self.assertIn('unique_values', results['category'])
        self.assertIn('entropy', results['category'])
        
    def test_detect_outliers_iqr(self):
        self.engine.load_data(str(self.test_file))
        outliers = self.engine.detect_outliers('value', method='iqr')
        
        self.assertIn('outlier_count', outliers)
        self.assertIn('outlier_percentage', outliers)
        self.assertIn('method', outliers)
        self.assertEqual(outliers['method'], 'iqr')
        
    def test_detect_outliers_zscore(self):
        self.engine.load_data(str(self.test_file))
        outliers = self.engine.detect_outliers('value', method='zscore')
        
        self.assertIn('outlier_count', outliers)
        self.assertEqual(outliers['method'], 'zscore')
        
    def test_run_full_analysis(self):
        self.engine.load_data(str(self.test_file))
        results = self.engine.run_full_analysis()
        
        self.assertIn('analysis_timestamp', results)
        self.assertIn('numerical_analysis', results)
        self.assertIn('categorical_analysis', results)
        self.assertIn('data_shape', results)


class TestAgentParser(unittest.TestCase):
    def setUp(self):
        self.parser = AgentParser()
        
    def test_normalize_numeric_string(self):
        test_cases = [
            ("1,234.56", 1234.56),
            ("1.234,56", 1234.56),  # European format
            ("100", 100.0),
            ("-50.5", -50.5),
            ("invalid", None)
        ]
        
        for input_str, expected in test_cases:
            if expected is None:
                result = self.parser.normalize_numeric_string(input_str)
                self.assertIsNone(result)
            else:
                result = self.parser.normalize_numeric_string(input_str)
                self.assertAlmostEqual(result, expected, places=2)
                
    def test_extract_numbers(self):
        text = "The price is $1,234.56 and quantity is 500"
        numbers = self.parser.extract_numbers(text)
        
        self.assertGreater(len(numbers), 0)
        self.assertEqual(numbers[0]['original'], '1,234.56')
        self.assertEqual(numbers[0]['normalized'], 1234.56)
        
    def test_extract_entities(self):
        text = "Contact us at test@example.com or call 555-123-4567"
        entities = self.parser.extract_entities(text)
        
        self.assertIn('email', entities)
        self.assertIn('phone', entities)
        
    def test_categorize_text(self):
        text = "The total revenue increased by 15% this quarter"
        categories = self.parser.categorize_text(text)
        
        self.assertIn('financial', categories)
        
    def test_parse(self):
        text = "Price: $100.50 with 10% discount"
        parsed = self.parser.parse(text)
        
        self.assertIsInstance(parsed, ParsedData)
        self.assertEqual(parsed.original_input, text)
        self.assertGreater(len(parsed.normalized_numbers), 0)
        self.assertGreater(parsed.confidence_score, 0)
        
    def test_batch_parse(self):
        texts = ["Price: $100", "Quantity: 50", "Total: $5000"]
        results = self.parser.batch_parse(texts)
        
        self.assertEqual(len(results), 3)
        for result in results:
            self.assertIsInstance(result, ParsedData)


class TestHITLGate(unittest.TestCase):
    def setUp(self):
        self.gate = HITLGate(timeout_seconds=60, max_retries=2)
        
    def test_create_request(self):
        request_id = self.gate.create_request(
            action_type="test_action",
            action_data={"param": "value"},
            requestor="test_user"
        )
        
        self.assertIsInstance(request_id, str)
        self.assertTrue(request_id.startswith("REQ-"))
        
    def test_get_request(self):
        request_id = self.gate.create_request(
            action_type="test_action",
            action_data={"param": "value"}
        )
        
        request = self.gate.get_request(request_id)
        self.assertIsNotNone(request)
        self.assertEqual(request['action_type'], "test_action")
        
    def test_approve_request(self):
        request_id = self.gate.create_request(
            action_type="test_action",
            action_data={"param": "value"}
        )
        
        approved = self.gate.approve_request(
            request_id=request_id,
            approver="admin",
            notes="Test approval"
        )
        
        self.assertTrue(approved)
        
    def test_reject_request(self):
        request_id = self.gate.create_request(
            action_type="test_action",
            action_data={"param": "value"}
        )
        
        rejected = self.gate.reject_request(
            request_id=request_id,
            approver="admin",
            reason="Test rejection"
        )
        
        self.assertTrue(rejected)
        
    def test_get_pending_requests(self):
        self.gate.create_request(
            action_type="test_action1",
            action_data={"param": "value1"}
        )
        self.gate.create_request(
            action_type="test_action2",
            action_data={"param": "value2"}
        )
        
        pending = self.gate.get_pending_requests()
        self.assertEqual(len(pending), 2)
        
    def test_auto_approval_policy(self):
        policy = AutoApprovalPolicy(self.gate)
        
        def read_only_rule(request):
            return request['action_type'] == 'data_query'
        
        policy.add_rule(read_only_rule)
        
        result = policy.process_with_auto_approval(
            action_type="data_query",
            action_data={"query": "SELECT *"},
            requestor="bot"
        )
        
        self.assertTrue(result['auto_approved'])


class TestAuditLogger(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.log_file = Path(self.temp_dir) / 'test_audit.log'
        self.logger = AuditLogger(
            log_file_path=str(self.log_file),
            enable_console_output=False
        )
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
        
    def test_log_event(self):
        event = AuditEvent(
            event_type="test_event",
            actor="test_user",
            action="test_action"
        )
        
        event_id = self.logger.log_event(event)
        
        self.assertIsInstance(event_id, str)
        self.assertEqual(len(event_id), 16)  # SHA256 truncated
        
    def test_log(self):
        event_id = self.logger.log(
            event_type="test_event",
            actor="test_user",
            action="test_action"
        )
        
        self.assertIsInstance(event_id, str)
        
    def test_log_data_access(self):
        event_id = self.logger.log_data_access(
            actor="user123",
            table_name="test_table",
            access_type="read",
            record_count=10
        )
        
        self.assertIsInstance(event_id, str)
        
    def test_log_data_modification(self):
        event_id = self.logger.log_data_modification(
            actor="admin",
            table_name="test_table",
            operation="update",
            affected_records=5
        )
        
        self.assertIsInstance(event_id, str)
        
    def test_log_security_event(self):
        event_id = self.logger.log_security_event(
            actor="security_system",
            event_type="failed_login",
            details={"ip": "192.168.1.1"}
        )
        
        self.assertIsInstance(event_id, str)
        
    def test_get_events(self):
        self.logger.log(
            event_type="test_event",
            actor="user1",
            action="action1"
        )
        self.logger.log(
            event_type="test_event",
            actor="user2",
            action="action2"
        )
        
        events = self.logger.get_events(limit=10)
        self.assertEqual(len(events), 2)
        
    def test_get_statistics(self):
        self.logger.log(
            event_type="test_event",
            actor="user1",
            action="action1"
        )
        
        stats = self.logger.get_statistics()
        
        self.assertIn('total_events', stats)
        self.assertEqual(stats['total_events'], 1)
        
    def test_export_events(self):
        self.logger.log(
            event_type="test_event",
            actor="user1",
            action="action1"
        )
        
        export_file = Path(self.temp_dir) / 'export.json'
        self.logger.export_events(str(export_file), format='json')
        
        self.assertTrue(export_file.exists())


class TestAuditVerifier(unittest.TestCase):
    def setUp(self):
        self.verifier = AuditVerifier()
        
    def test_verify_audit_trail(self):
        sample_events = [
            {
                'event_id': 'evt001',
                'event_type': 'data_access',
                'actor': 'user1',
                'action': 'read',
                'timestamp': '2024-01-15T10:00:00',
                'level': 'INFO',
                'details': {}
            }
        ]
        
        results = self.verifier.verify_audit_trail(sample_events)
        
        self.assertIn('verification_timestamp', results)
        self.assertIn('summary', results)
        self.assertIn('results', results)
        
    def test_verify_data_integrity(self):
        test_data = pd.DataFrame({
            'id': [1, 2, 3],
            'name': ['Alice', 'Bob', 'Charlie'],
            'value': [100, 200, 300]
        })
        
        results = self.verifier.verify_data_integrity(test_data)
        
        self.assertIn('data_shape', results)
        self.assertIn('checks', results)
        self.assertEqual(results['data_shape'], (3, 3))
        
    def test_verify_event_chain(self):
        sample_events = [
            {'event_type': 'step1', 'action': 'action1', 'timestamp': '2024-01-15T10:00:00'},
            {'event_type': 'step2', 'action': 'action2', 'timestamp': '2024-01-15T10:05:00'}
        ]
        
        expected_sequence = [('step1', 'action1'), ('step2', 'action2')]
        results = self.verifier.verify_event_chain(sample_events, expected_sequence)
        
        self.assertIn('status', results)
        self.assertEqual(results['status'], 'passed')
        
    def test_get_compliance_score(self):
        sample_events = [
            {
                'event_id': 'evt001',
                'event_type': 'data_access',
                'actor': 'user1',
                'action': 'read',
                'timestamp': '2024-01-15T10:00:00',
                'level': 'INFO',
                'details': {}
            }
        ]
        
        self.verifier.verify_audit_trail(sample_events)
        score = self.verifier.get_compliance_score()
        
        self.assertGreater(score, 0)
        self.assertLessEqual(score, 100)


if __name__ == '__main__':
    unittest.main()
