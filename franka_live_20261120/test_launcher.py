import contextlib
import io
import unittest
from unittest.mock import patch
import run_realtime


class LauncherTests(unittest.TestCase):
    def test_default_never_starts_processes_or_network(self):
        with patch('run_realtime.subprocess.Popen') as proc,patch('run_realtime.socket.socket') as sock:
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(run_realtime.main([]),0)
            proc.assert_not_called();sock.assert_not_called()

    def test_execute_without_onsite_confirmation_still_no_network(self):
        with patch('run_realtime.subprocess.Popen') as proc,patch('run_realtime.socket.socket') as sock:
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):run_realtime.main(['--execute'])
            proc.assert_not_called();sock.assert_not_called()

    def test_range_validation_precedes_execution(self):
        with patch('run_realtime.subprocess.Popen') as proc:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):run_realtime.main(['--max-increment-deg','180'])
            proc.assert_not_called()
