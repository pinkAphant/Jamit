"""Offscreen controls and real KHR3 builds; normal tests don't need model weights."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from khr3 import read_glb

from cad_build import build_source
from desktop import Jamit
from local_model import LocalModel, check_files


class Setup(unittest.TestCase):
    def test_missing_weights(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(RuntimeError, 'Cache Qwen'):
                check_files(Path(path), None)

    def test_missing_adapter_cannot_fall_back_to_base(self):
        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, JAMIT_ADAPTER=path):
            root = Path(path)
            for name in ('config.json', 'tokenizer.json', 'chat_template.jinja', 'model.safetensors'):
                (root / name).touch()
            model = LocalModel()
            with patch('local_model.snapshot', return_value=root):
                with self.assertRaisesRegex(RuntimeError, 'Missing local adapter'):
                    model.generate('desk')
            self.assertIsNone(model.process)


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = Jamit()
        self.addCleanup(self.window.close)
        self.addCleanup(self.window.model.close)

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
            self.assertIn('Build failed', window.message.text())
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
        self.assertIn('Overlapping parts', window.message.text())
        joint, = window.latest.joints.values()
        for target in (joint.opened, joint.closed):
            window.joints.trigger()
            for _ in range(100):
                window.viewer.animate()
            self.assertAlmostEqual(joint.value, target)

    def test_backend_switch_routes_generate(self):
        window = self.window
        cube = 'cad = document("Cube", body("Base", box(1, 1, 1)))'
        self.assertEqual(window.backend.currentData(), 'local')
        self.assertTrue(window.fireworks_model.isHidden())
        with patch.object(window.model, 'generate', return_value=dict(source=cube, tokens=20, truncated=False)) as local:
            window.prompt.setText('Cube')
            window.generate.click()
            self.finish()
            local.assert_called_once_with('Cube')
        window.backend.setCurrentIndex(window.backend.findData('fireworks'))
        self.assertFalse(window.fireworks_model.isHidden())
        hosted = cube.replace('Cube', 'Hosted')
        with patch('desktop.generate', return_value=build_source(hosted, model='fireworks')) as remote:
            window.prompt.setText('Hosted cube')
            QTest.keyClick(window.prompt, Qt.Key.Key_Return)
            self.finish()
            remote.assert_called_once_with('Hosted cube', window.fireworks_model.text())
        self.assertEqual(window.latest.document['name'], 'Hosted')
        window.backend.setCurrentIndex(window.backend.findData('local'))
        self.assertTrue(window.fireworks_model.isHidden())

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
        self.finish(timeout=270)
        table = window.latest
        self.assertIsNotNone(table, window.message.toolTip())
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
        self.finish(timeout=270)
        self.assertIs(window.model.process, worker)
        self.assertIsNot(window.latest, table, window.message.toolTip())
        self.assertEqual(len(window.latest.meshes), 1)
        for size in window.latest.high - window.latest.low:
            self.assertAlmostEqual(float(size), .4, places=4)
