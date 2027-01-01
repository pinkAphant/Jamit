"""Offline checks for the private dataset submission path."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kaggle_pilot as pilot


class ResumeTests(unittest.TestCase):
    def test_logs_pin_submitted_version(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(pilot, 'JOB', Path(folder)), \
                patch.object(pilot,'cli',return_value='traceback') as cli:
            (Path(folder)/'submitted').write_text('Kernel version 1 successfully pushed.')
            pilot.save_log()
            cli.assert_called_once_with('kernels','logs',pilot.KERNEL+'/1')
            self.assertEqual((Path(folder)/'pilot-v1.log').read_text(),'traceback')

    def test_no_retry_during_active_job(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(pilot, 'JOB', Path(folder)), \
                patch.object(pilot,'cli',return_value='KernelWorkerStatus.RUNNING') as cli, \
                patch.dict(pilot.os.environ, KAGGLE_CONFIG_DIR=folder):
            (Path(folder)/'credentials.json').write_text('{"username":"pifreak"}')
            for name in ['uploaded','submitted']:
                (Path(folder)/name).touch()
            with self.assertRaisesRegex(SystemExit,'not confirmed failed'):
                pilot.run(retry=True)
            cli.assert_called_once_with('kernels','status',pilot.KERNEL)

    def test_failed_run_requests_t4_and_preserves_upload(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(pilot, 'JOB', Path(folder)), \
                patch.object(pilot,'cli') as cli, \
                patch.dict(pilot.os.environ, KAGGLE_CONFIG_DIR=folder):
            (Path(folder)/'credentials.json').write_text('{"username":"pifreak"}')
            (Path(folder)/'uploaded').touch()
            (Path(folder)/'submitted').write_text('Kernel version 1 successfully pushed.')
            cli.side_effect = ['KernelWorkerStatus.ERROR','name,total_bytes\ncatalog.bin,52970745',
                               'Kernel version 2 successfully pushed.',SystemExit('offline')]
            with self.assertRaisesRegex(SystemExit,'offline'):
                pilot.run(retry=True)
            self.assertEqual(cli.call_args_list[2].args,
                             ('kernels','push','-p',pilot.CODE,'--timeout','7200','--accelerator','NvidiaTeslaT4'))
            self.assertIn('version 2', (Path(folder)/'submitted').read_text())

    def test_uploaded_dataset_submits_only_once(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(pilot, 'JOB', Path(folder)), \
                patch.object(pilot, 'cli') as cli, patch.object(pilot, 'os') as os_mock:
            os_mock.environ = {'KAGGLE_CONFIG_DIR': folder}
            (Path(folder)/'credentials.json').write_text('{"username":"pifreak"}')
            (Path(folder)/'uploaded').touch()
            cli.side_effect = ['name,total_bytes\ncatalog.bin,52970745',
                               'Kernel version 1 successfully pushed.',
                               SystemExit('offline'), SystemExit('offline')]
            for _ in range(2):
                with self.assertRaisesRegex(SystemExit, 'offline'):
                    pilot.run()
            self.assertEqual([c.args[:2] for c in cli.call_args_list],
                             [('datasets','files'),('kernels','push'),
                              ('kernels','status'),('kernels','status')])

    @patch.object(pilot.time, 'sleep')
    @patch.object(pilot, 'cli')
    def test_private_listing(self, cli, sleep):
        cli.side_effect = [SystemExit('403 Client Error') for _ in range(3)] + ['ref,title\n'+pilot.DS+',CAD']
        pilot.wait_for_input()
        self.assertIn('--mine', cli.call_args.args)

    @patch.object(pilot.time, 'sleep')
    @patch.object(pilot, 'cli')
    def test_unconfirmed_input_stops(self, cli, sleep):
        cli.side_effect = [SystemExit('403 Client Error') for _ in range(3)] + ['ref,title\nother/model,CAD']
        with self.assertRaisesRegex(SystemExit, '403'):
            pilot.wait_for_input()


if __name__ == '__main__':
    unittest.main()
