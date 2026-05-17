"""
Integration tests for adder.py and chargpt.py entry point error handling.
Tests that invalid configuration arguments produce proper exit codes and error messages.
"""

import os
import subprocess
import sys
import unittest

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

PROJECTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'projects')


def run_entry_point(script_name, args):
    script_path = os.path.join(PROJECTS_DIR, script_name, script_name + '.py')
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.copy()
    env['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    env['PYTHONPATH'] = root_dir
    result = subprocess.run(
        [sys.executable, script_path] + args,
        capture_output=True,
        text=True,
        env=env,
        timeout=30
    )
    return result


class TestAdderEntryPoint(unittest.TestCase):

    def test_invalid_field_exit_code(self):
        result = run_entry_point('adder', ['--trainer.invalid_field=42'])
        self.assertEqual(result.returncode, 1,
            f"Expected exit code 1 for invalid field, got {result.returncode}.\n"
            f"Stdout: {result.stdout}\nStderr: {result.stderr}")

    def test_invalid_field_error_message(self):
        result = run_entry_point('adder', ['--trainer.invalid_field=42'])
        output = result.stdout + result.stderr
        self.assertIn('Invalid configuration argument', output)
        self.assertIn('does not exist', output)
        self.assertIn('trainer.invalid_field', output)
        self.assertIn('Usage:', output)
        self.assertIn('adder.py', output)
        self.assertIn('Example:', output)

    def test_invalid_format_exit_code(self):
        result = run_entry_point('adder', ['--trainer.batch_size'])
        self.assertEqual(result.returncode, 1,
            f"Expected exit code 1 for invalid format, got {result.returncode}.\n"
            f"Stdout: {result.stdout}\nStderr: {result.stderr}")

    def test_invalid_format_error_message(self):
        result = run_entry_point('adder', ['--trainer.batch_size'])
        output = result.stdout + result.stderr
        self.assertIn('Invalid configuration argument', output)
        self.assertIn('not in the expected format', output)
        self.assertIn('Usage:', output)


class TestChargptEntryPoint(unittest.TestCase):

    def test_invalid_field_exit_code(self):
        result = run_entry_point('chargpt', ['--model.invalid_field=42'])
        self.assertEqual(result.returncode, 1,
            f"Expected exit code 1 for invalid field, got {result.returncode}.\n"
            f"Stdout: {result.stdout}\nStderr: {result.stderr}")

    def test_invalid_field_error_message(self):
        result = run_entry_point('chargpt', ['--model.invalid_field=42'])
        output = result.stdout + result.stderr
        self.assertIn('Invalid configuration argument', output)
        self.assertIn('does not exist', output)
        self.assertIn('model.invalid_field', output)
        self.assertIn('Usage:', output)
        self.assertIn('chargpt.py', output)
        self.assertIn('Example:', output)

    def test_invalid_format_exit_code(self):
        result = run_entry_point('chargpt', ['--trainer.batch_size'])
        self.assertEqual(result.returncode, 1,
            f"Expected exit code 1 for invalid format, got {result.returncode}.\n"
            f"Stdout: {result.stdout}\nStderr: {result.stderr}")

    def test_invalid_format_error_message(self):
        result = run_entry_point('chargpt', ['--trainer.batch_size'])
        output = result.stdout + result.stderr
        self.assertIn('Invalid configuration argument', output)
        self.assertIn('not in the expected format', output)
        self.assertIn('Usage:', output)

    def test_nonexistent_nested_field_error(self):
        result = run_entry_point('chargpt', ['--nonexistent.section=value'])
        output = result.stdout + result.stderr
        self.assertIn('Invalid configuration argument', output)
        self.assertIn('does not exist', output)
        self.assertIn('nonexistent', output)


if __name__ == '__main__':
    unittest.main()
