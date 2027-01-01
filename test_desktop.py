"""Offscreen controls and real KHR3 builds; normal tests need no model weights or API key."""
import os
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from khr3 import read_glb

from desktop import Jamit
from fireworks import FireworksModel
from local_model import ROOT, LocalModel


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = Jamit()
        self.addCleanup(self.window.close)
        self.addCleanup(self.window.close_models)

    def finish(self, timeout=30):
        window = self.window
        self.assertTrue(window.building)
        self.assertFalse(window.generate.isEnabled())
        deadline = time.monotonic() + timeout
        while window.building and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertFalse(window.building)
        self.assertTrue(window.generate.isEnabled())

    def test_enter_generate_edit_export_and_failure(self):
        window = self.window
        cube = 'cad = document("Cube", body("Base", box(1, 1, 1)))'
        with patch.object(window.model, 'generate') as generate:
            generate.return_value = dict(source=cube, tokens=24, truncated=False)
            window.prompt.setText('Cube')
            QTest.keyClick(window.prompt, Qt.Key.Key_Return)
            self.finish()
            generate.assert_called_once_with('Cube')
            self.assertEqual(window.editor.toPlainText(), cube)
            self.assertIn('Cube', window.native.toPlainText())
            self.assertIn('parts', window.report.toPlainText())
            window.pile.setChecked(True)
            edited = cube.replace('box(1', 'box(2')
            window.editor.setPlainText(edited)
            window.compile.click()
            self.finish()
            self.assertEqual(len(window.viewer.creations), 2)
            self.assertAlmostEqual(float(window.latest.high[0] - window.latest.low[0]), 2)
            window.pile.setChecked(False)
            self.assertEqual(len(window.viewer.creations), 1)
            self.assertTrue(window.latest.extras['jamit']['edited'])
            good = window.latest
            generate.return_value = dict(source='import os', tokens=2, truncated=False)
            window.prompt.setText('Bad')
            window.generate.click()
            self.finish()
            generate.assert_called_with('Bad')
            self.assertIs(window.latest, good)
            self.assertEqual(window.editor.toPlainText(), edited)
            self.assertTrue(window.alert.isVisible())
            self.assertEqual(window.alert.windowTitle(), 'Generate failed')
            self.assertIn('unsupported statement Import', window.alert.text())
            window.alert.close()
            with patch.object(window, 'save_file') as save:
                window.export.trigger()
                self.assertEqual(read_glb(save.call_args.args[1])['document'], good.document)

    def test_overlapping_parts_warn_but_joint_preview_remains_available(self):
        window = self.window
        window.editor.setPlainText('''cad = document("Hinge",
    body("Post", box(.1, 1, .02)),
    body("Panel", box(.5, 1, .02, at=[.25, 0, 0]), motion="dynamic",
         joint={"kind":"revolute", "parent":"Post", "rangeDeg":[0,90]}))''')
        window.compile.click()
        self.finish()
        self.assertIn('Overlapping parts', window.windowTitle())
        joint, = window.latest.joints.values()
        for target in (joint.opened, joint.closed):
            window.joints.trigger()
            for _ in range(100):
                window.viewer.animate()
            self.assertAlmostEqual(joint.value, target)

    def test_switch_picks_the_backend_and_locks_while_generating(self):
        window = self.window
        self.assertFalse(hasattr(window, 'message'))
        self.assertIsInstance(window.model, LocalModel)
        window.switch.buttons['fireworks'].click()
        self.assertIsInstance(window.model, FireworksModel)
        with patch.dict(os.environ, {'FIREWORKS_API_KEY': ''}):
            window.prompt.setText('Cube')
            window.generate.click()
            self.assertEqual(window.generate.text(), 'Generating…')
            self.assertFalse(window.switch.isEnabled())
            self.finish()
        self.assertEqual(window.generate.text(), 'Generate')
        self.assertTrue(window.switch.isEnabled())
        self.assertIn('FIREWORKS_API_KEY', window.alert.text())
        window.alert.close()
        window.switch.buttons['local'].click()
        self.assertIsInstance(window.model, LocalModel)

    @unittest.skipIf((ROOT / '.venv-model/bin/python').is_file(), 'model environment is set up')
    def test_local_without_model_environment_shows_the_error(self):
        window = self.window
        window.prompt.setText('Cube')
        window.generate.click()
        self.finish()
        self.assertIsNone(window.latest)
        self.assertIn('.venv-model', window.alert.text())

    def test_new_generation_does_not_replace_drafts(self):
        window = self.window
        source = 'cad = document("Cube", body("Base", box(1, 1, 1)))'
        with patch.object(window.model, 'generate', return_value=dict(source=source, tokens=20, truncated=False)):
            for before, during in [('draft', 'draft'), ('', 'edited while building')]:
                window.editor.setPlainText(before)
                window.submit('cube')
                window.editor.setPlainText(during)
                self.finish()
                self.assertEqual(window.editor.toPlainText(), during)
                self.assertEqual(window.returned[0], source)

    @unittest.skipUnless(os.getenv('JAMIT_TEST_MPS') == '1', 'requires local weights and Apple MPS')
    def test_real_generation(self):
        window = self.window
        window.prompt.setText('Teakwood Finer Table')
        QTest.keyClick(window.prompt, Qt.Key.Key_Return)
        self.finish(timeout=3600)
        table = window.latest
        self.assertIsNotNone(table, window.alert.text())
        worker = window.model.process
        self.assertGreaterEqual(len(table.meshes), 5)
        self.assertAlmostEqual(float(table.low[1]), 0, places=4)
        meta = table.extras['jamit']
        self.assertEqual(window.editor.toPlainText(), meta['source'])
        kinds = [finding['kind'] for finding in meta['assembly']['findings']]
        self.assertGreaterEqual(kinds.count('face_contact'), 4)
        self.assertNotIn('penetration', kinds)
        self.assertEqual(table.document, read_glb(table.data)['document'])
        window.prompt.setText('A blue cube 0.4 m on each side on the floor')
        window.generate.click()
        self.finish(timeout=3600)
        self.assertIs(window.model.process, worker)
        self.assertIsNot(window.latest, table, window.alert.text())
        self.assertEqual(len(window.latest.meshes), 1)
        for size in window.latest.high - window.latest.low:
            self.assertAlmostEqual(float(size), .4, places=4)

    @unittest.skipUnless(os.getenv('JAMIT_TEST_FIREWORKS') == '1', 'requires FIREWORKS_API_KEY and network')
    def test_real_fireworks_generation(self):
        window = self.window
        window.switch.buttons['fireworks'].click()
        window.prompt.setText('A blue cube 0.4 m on each side on the floor')
        window.generate.click()
        self.finish(timeout=900)
        cube = window.latest
        self.assertIsNotNone(cube, window.alert.text())
        self.assertEqual(cube.extras['jamit']['model'], FireworksModel.name)
        self.assertEqual(cube.document, read_glb(cube.data)['document'])
