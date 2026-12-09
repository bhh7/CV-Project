"""Regression checks for lazy dispatch and historical CLI compatibility."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from part2 import __main__ as cli

class Part2EntrypointTests(unittest.TestCase):
    def test_package_help_needs_no_gpu_backend(self):
        with patch.object(cli.importlib, 'import_module') as load:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as result:
                cli.main(['--help'])
            self.assertEqual(result.exception.code, 0)
            load.assert_not_called()

    def test_dispatch_forwards_arguments_and_restores_argv(self):
        previous = sys.argv
        def run():
            self.assertEqual(sys.argv[1:], ['--repo', '/backend', '--refine_steps', '300'])
            return 17
        with patch.object(cli.importlib, 'import_module', return_value=types.SimpleNamespace(main=run)) as load:
            self.assertEqual(cli.main(['refine', '--repo', '/backend', '--refine_steps', '300']), 17)
            load.assert_called_once_with('part2.refinement')
        self.assertIs(sys.argv, previous)

    def test_historical_launchers_work_outside_repository(self):
        names = ['launch_i3dgs_refinement.py', 'native_launch_part2_quality_20261125.py',
                 'native_launch_part2_quality_compact_20261125.py']
        with tempfile.TemporaryDirectory() as directory:
            for name in names:
                result = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts' / name), '--help'],
                                        cwd=directory, capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--repo', result.stdout)

if __name__ == '__main__':
    unittest.main()
