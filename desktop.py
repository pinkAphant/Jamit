"""Jamit's native desktop controls and background CAD jobs."""
from functools import partial
import json
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QKeySequence, QSurfaceFormat
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFileDialog,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QGraphicsDropShadowEffect, QPlainTextEdit, QPushButton, QTabWidget, QVBoxLayout,
)

from app import build
from cad_build import build_source
from desktop_scene import Scene
from fireworks_api import DEFAULT_MODEL, generate
from local_model import LocalModel
from viewport import Viewport


class Job(QRunnable):
    class Signals(QObject):
        done = Signal(object, object)

    def __init__(self, call):
        super().__init__()
        self.call = call
        self.signals = self.Signals()

    def run(self):
        try:
            result = self.call()
        except Exception as error:
            self.signals.done.emit(None, error)
        else:
            self.signals.done.emit(result, None)


class Jamit(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Jamit')
        self.resize(1240, 760)
        self.source_model = None
        self.latest = None
        self.returned = None
        self.model = LocalModel()
        self.accepted_source = ''
        self.building = False
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)

        self.viewer = Viewport()
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText('Python source')
        self.native, self.report = QPlainTextEdit(), QPlainTextEdit()
        self.native.setReadOnly(True)
        self.report.setReadOnly(True)
        self.tabs = QTabWidget()
        for label, pane in [('Python', self.editor), ('Native CAD', self.native), ('Assembly', self.report)]:
            pane.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
            pane.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            self.tabs.addTab(pane, label)
        self.origin = QLabel()
        self.load_returned = self.button('Load returned Python', self.restore_source)
        self.load_returned.hide()
        self.compile = self.button('Build Python', self.compile_source)
        self.work = QDialog(self)
        self.work.setWindowTitle('Python & CAD')
        self.work.resize(800, 600)
        layout = QVBoxLayout(self.work)
        layout.addWidget(self.origin)
        layout.addWidget(self.tabs)
        layout.addLayout(self.row(self.compile, self.button('Save tab', self.save_tab), self.load_returned))

        self.setCentralWidget(self.viewer)
        self.prompt = QLineEdit(self.viewer)
        self.prompt.setMaxLength(800)
        self.prompt.setAccessibleName('Prompt')
        self.prompt.setPlaceholderText('Describe an object to make offline')
        self.prompt.returnPressed.connect(self.submit)
        self.generate = QPushButton('Generate', self.viewer)
        self.generate.clicked.connect(self.submit)
        self.generate.setStyleSheet("""
            QPushButton { background: #6742dc; color: white; border-radius: 22px;
                          font-weight: 600; font-size: 15px; }
            QPushButton:hover { background: #5633c5; }
            QPushButton:disabled { background: #a69acb; }
        """)
        self.backend = QComboBox(self.viewer)
        self.backend.addItem('Local', 'local')
        self.backend.addItem('Fireworks', 'fireworks')
        self.backend.setAccessibleName('Generate with')
        self.backend.currentIndexChanged.connect(self.backend_changed)
        self.backend.setStyleSheet("""
            QComboBox { background: white; color: #252335; padding: 0 12px;
                        border: 1px solid #ded9eb; border-radius: 22px; }
        """)
        self.fireworks_model = QLineEdit(self.viewer)
        self.fireworks_model.setText(DEFAULT_MODEL)
        self.fireworks_model.setAccessibleName('Fireworks model')
        self.fireworks_model.setPlaceholderText('Fireworks model ID')
        self.fireworks_model.hide()
        font_id = QFontDatabase.addApplicationFont(str(Path(__file__).with_name('fonts') / 'DM-Sans.ttf'))
        families = QFontDatabase.applicationFontFamilies(font_id)
        self.prompt.setFont(QFont(families[0] if families else self.font().family(), 17))
        self.prompt.setStyleSheet("""
            QLineEdit { background: white; color: #252335; padding: 0 22px;
                        border: 1px solid #ded9eb; border-radius: 22px;
                        selection-background-color: #7046fa; placeholder-text-color: #736d84; }
            QLineEdit:focus { border: 2px solid #896df5; padding: 0 21px; }
        """)
        shadow = QGraphicsDropShadowEffect(self.prompt)
        shadow.setBlurRadius(32)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(56, 34, 107, 36))
        self.prompt.setGraphicsEffect(shadow)
        self.message = QLabel(self.viewer)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setStyleSheet('color: #342b50; background: #fffefa; border-radius: 10px; padding: 6px')
        self.notify(self.model.label)
        file_menu = self.menuBar().addMenu('File')
        self.export = file_menu.addAction('Export GLB…', self.export_glb)
        self.export.setShortcut(QKeySequence('Ctrl+E'))
        self.export.setEnabled(False)
        tools = self.menuBar().addMenu('Tools')
        tools.addAction('Python & CAD…', self.open_workbench).setShortcut(QKeySequence('Ctrl+K'))
        view = self.menuBar().addMenu('View')
        view.addAction('Zoom in', partial(self.viewer.zoom_by, 1.2)).setShortcut(QKeySequence.StandardKey.ZoomIn)
        view.addAction('Zoom out', partial(self.viewer.zoom_by, 1 / 1.2)).setShortcut(QKeySequence.StandardKey.ZoomOut)
        view.addAction('Reset view', self.viewer.reset).setShortcut(QKeySequence('Ctrl+0'))
        self.joints = view.addAction('Toggle joints', self.viewer.toggle_joints)
        self.joints.setEnabled(False)
        self.pile = view.addAction('Pile mode')
        self.pile.setCheckable(True)
        self.pile.toggled.connect(self.set_pile)
        self.prompt.setFocus()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.place_controls()

    def place_controls(self):
        width = min(760, self.viewer.width() - 48)
        left = (self.viewer.width() - width) // 2
        top = self.viewer.height() - 94
        self.backend.setGeometry(left, top - 66, 132, 44)
        if self.hosted():
            self.fireworks_model.setGeometry(left + 140, top - 66, width - 140, 44)
            self.message.setGeometry(left, top - 122, width, 48)
        else:
            self.message.setGeometry(left + 140, top - 66, width - 140, 44)
        self.prompt.setGeometry(left, top, width - 132, 58)
        self.generate.setGeometry(left + width - 120, top, 120, 58)

    def notify(self, text):
        self.message.setText(text if len(text) <= 145 else text[:142] + '…')
        self.message.setToolTip(text)
        self.message.setVisible(bool(text))

    def open_workbench(self):
        self.work.show()
        self.work.raise_()
        self.work.activateWindow()

    def set_pile(self, enabled):
        self.viewer.set_pile(enabled)
        self.joints.setEnabled(any(item.scene.joints for item in self.viewer.creations))

    @staticmethod
    def button(label, action):
        button = QPushButton(label)
        button.clicked.connect(action)
        return button

    @staticmethod
    def row(*widgets):
        row = QHBoxLayout()
        for widget in widgets:
            row.addWidget(widget, 1 if isinstance(widget, QLineEdit) else 0)
        return row

    def run_job(self, call, done):
        job = Job(call)
        job.signals.done.connect(done, Qt.ConnectionType.QueuedConnection)
        self.pool.start(job)

    def hosted(self):
        return self.backend.currentData() == 'fireworks'

    def backend_changed(self):
        hosted = self.hosted()
        self.fireworks_model.setVisible(hosted)
        self.prompt.setPlaceholderText(
            'Describe an object · Fireworks (paid)' if hosted else 'Describe an object to make offline'
        )
        self.notify('Fireworks · paid · 16000 tokens' if hosted else self.model.label)
        self.place_controls()

    def submit(self, prompt=None):
        prompt = prompt if isinstance(prompt, str) else self.prompt.text().strip()
        if prompt:
            if self.hosted():
                model = self.fireworks_model.text().strip() or DEFAULT_MODEL
                self.start_build(partial(generate, prompt, model), generating=True)
            else:
                self.start_build(partial(build, prompt, self.model), generating=True)

    def compile_source(self):
        source = self.editor.toPlainText()
        if source.strip():
            self.start_build(partial(build_source, source, model=self.source_model, edited=True))

    def start_build(self, call, generating=False):
        if self.building:
            return
        self.building = True
        self.submitted_editor = self.editor.toPlainText()
        self.preserve_draft = generating and self.submitted_editor != self.accepted_source
        self.prompt.setReadOnly(True)
        self.compile.setEnabled(False)
        self.generate.setEnabled(False)
        self.backend.setEnabled(False)
        self.fireworks_model.setReadOnly(True)
        if generating:
            self.notify('Generating with Fireworks…' if self.hosted() else f'Generating locally… {self.model.label}')
        else:
            self.notify('Building Python…')
        self.work.setWindowTitle('Building…')
        self.run_job(lambda: Scene(call()), self.build_ready)

    def build_ready(self, scene, error):
        self.building = False
        self.prompt.setReadOnly(False)
        self.compile.setEnabled(True)
        self.generate.setEnabled(True)
        self.backend.setEnabled(True)
        self.fireworks_model.setReadOnly(False)
        self.work.setWindowTitle('Python & CAD')
        changed = self.preserve_draft or self.editor.toPlainText() != self.submitted_editor
        if error:
            source = getattr(error, 'source', None)
            if source:
                self.receive_source(source, error.model, changed or bool(self.submitted_editor))
            self.notify(f'Build failed: {error}')
            self.work.setWindowTitle(f'Build failed: {str(error)[:90]}')
            return
        self.latest = scene
        self.viewer.add(scene)
        self.export.setEnabled(True)
        meta = scene.extras.get('jamit', {})
        self.receive_source(meta.get('source', ''), meta.get('model'), changed)
        self.native.setPlainText(json.dumps(scene.document, indent=2))
        assembly = meta['assembly']
        self.report.setPlainText(json.dumps(assembly, indent=2))
        self.joints.setEnabled(any(item.scene.joints for item in self.viewer.creations))
        ready = 'Fireworks · paid · 16000 tokens' if self.hosted() else self.model.label
        status = 'Draft preserved · Load returned Python in Tools → Python & CAD' if changed else ready
        if any(item['kind'] in ('penetration', 'sampled_penetration') for item in assembly['findings']):
            status += ' · Overlapping parts: check Assembly'
        elif not assembly['complete']:
            status += ' · Assembly check incomplete'
        self.notify(status)
        self.setWindowTitle(scene.document['name'] + ' — Jamit')

    def receive_source(self, source, model, preserve):
        if preserve:
            self.returned = (source, model)
            self.load_returned.show()
        else:
            self.returned = None
            self.load_returned.hide()
            self.editor.setPlainText(source)
            self.accepted_source = source
            self.source_model = model
            self.origin.setText(model or 'Local CAD')

    def restore_source(self):
        if self.returned and QMessageBox.question(
            self, 'Replace draft?', 'Replace the current editor contents with the returned Python?'
        ) == QMessageBox.StandardButton.Yes:
            self.receive_source(*self.returned, False)
            self.tabs.setCurrentWidget(self.editor)

    def save_file(self, name, data):
        parent = self.work if self.work.isActiveWindow() else self
        path, _ = QFileDialog.getSaveFileName(parent, 'Save', name)
        if path:
            try:
                Path(path).write_bytes(data)
            except OSError as error:
                QMessageBox.warning(self, 'Save failed', str(error))

    def save_tab(self):
        name = ('design.py', 'design.json', 'assembly.json')[self.tabs.currentIndex()]
        self.save_file(name, self.tabs.currentWidget().toPlainText().encode())

    def export_glb(self):
        if self.latest:
            name = self.latest.document['name'].replace('/', '_').replace('\\', '_')
            self.save_file(name + '.glb', self.latest.data)


def main():
    format = QSurfaceFormat()
    format.setVersion(4, 1)
    format.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    format.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(format)
    app = QApplication(sys.argv)
    app.setApplicationName('Jamit')
    window = Jamit()
    app.aboutToQuit.connect(window.model.close)
    window.show()
    return app.exec()
