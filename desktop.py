"""Jamit's native desktop controls and background CAD jobs."""
from functools import partial
import json
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Qt
from PySide6.QtGui import QFontDatabase, QSurfaceFormat
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from app import build
from cad_build import build_source
from desktop_scene import Scene
from fireworks_api import catalog, generate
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
        self.settings = {}
        self.building = False
        self.pool = QThreadPool(self)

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
        work = QWidget()
        layout = QVBoxLayout(work)
        layout.addWidget(self.origin)
        layout.addWidget(self.tabs)
        layout.addLayout(self.row(self.compile, self.button('Save tab', self.save_tab), self.load_returned))

        self.models = QComboBox()
        self.models.setEditable(True)
        self.models.addItem('Local library', '')
        self.models.addItem('Shibugaki CAD', 'accounts/admin-uydt6cyfnk6s/models/shibugaki-cad-0ee48e90')
        self.models.addItem('GLM 5.3 Flash', 'accounts/fireworks/models/glm-5p3-flash')
        self.models.addItem('DeepSeek V4.1 Flash', 'accounts/fireworks/models/deepseek-v4p1-flash')
        self.models.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.models.lineEdit().setPlaceholderText('Search or enter a model ID')
        self.models.setMinimumWidth(290)
        self.catalog_button = self.button('Load Fireworks models', self.fetch_catalog)
        self.prompt = QLineEdit()
        self.prompt.setMaxLength(800)
        self.prompt.setPlaceholderText('Search local CAD')
        self.prompt.returnPressed.connect(self.submit)
        self.make = self.button('Make', self.submit)
        self.models.currentTextChanged.connect(self.model_changed)
        self.export = self.button('Export GLB', self.export_glb)
        self.export.setEnabled(False)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.viewer)
        split.addWidget(work)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([760, 440])
        main = QWidget()
        layout = QVBoxLayout(main)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        header = self.row(QLabel('Model'), self.models, self.catalog_button,
                          self.button('Settings', self.configure))
        header.addStretch(1)
        header.addWidget(self.export)
        layout.addLayout(header)
        layout.addWidget(split, 1)
        pile = QCheckBox('Pile mode')
        pile.toggled.connect(self.viewer.set_pile)
        viewport_controls = self.row(self.button('Reset view', self.viewer.reset),
                                     self.button('Toggle joints', self.viewer.toggle_joints), pile)
        viewport_controls.addStretch(1)
        viewport_controls.addWidget(QLabel('Drag to orbit · Scroll to zoom'))
        layout.addLayout(viewport_controls)
        layout.addLayout(self.row(self.prompt, self.make))
        self.setCentralWidget(main)
        self.prompt.setFocus()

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

    def model(self):
        text = self.models.currentText().strip()
        if self.models.currentIndex() >= 0 and text == self.models.itemText(self.models.currentIndex()):
            return self.models.currentData()
        return text

    def model_changed(self):
        remote = bool(self.model())
        self.make.setText('Generate (paid)' if remote else 'Make')
        self.prompt.setPlaceholderText('Describe the CAD to generate' if remote else 'Search local CAD')

    def run_job(self, call, done):
        job = Job(call)
        job.signals.done.connect(done, Qt.ConnectionType.QueuedConnection)
        self.pool.start(job)

    def fetch_catalog(self):
        self.catalog_button.setEnabled(False)
        self.run_job(catalog, self.catalog_ready)

    def catalog_ready(self, rows, error):
        self.catalog_button.setEnabled(True)
        if error:
            QMessageBox.warning(self, 'Fireworks catalog', str(error))
            return
        labels = json.loads(Path(__file__).with_name('models.json').read_text())
        for row in rows:
            model = row['id']
            if self.models.findData(model) < 0:
                label = labels.get(model.rsplit('/', 1)[-1], model)
                self.models.addItem(label if row['chat'] else label + ' (chat unverified)', model)

    def configure(self):
        model = self.model()
        if not model:
            self.statusBar().showMessage('Select a Fireworks model to set its generation options.')
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('Fireworks settings')
        form = QFormLayout(dialog)
        saved = self.settings.get(model, {})
        tokens = QLineEdit(str(saved.get('max_tokens', '')))
        effort = QLineEdit(saved.get('reasoning_effort', ''))
        tokens.setPlaceholderText('Provider default')
        effort.setPlaceholderText('Provider default')
        form.addRow('Model', QLabel(model))
        form.addRow('Max tokens', tokens)
        form.addRow('Reasoning effort', effort)
        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        controls.accepted.connect(dialog.accept)
        controls.rejected.connect(dialog.reject)
        form.addRow(controls)
        if dialog.exec():
            settings = {}
            budget = tokens.text().strip()
            if budget:
                if not budget.isdecimal() or len(budget) > 9 or int(budget) < 1:
                    QMessageBox.warning(self, 'Token budget', 'Enter a positive whole number.')
                    return
                settings['max_tokens'] = int(budget)
            if effort.text().strip():
                settings['reasoning_effort'] = effort.text().strip()
            self.settings[model] = settings

    def submit(self, prompt=None):
        prompt = prompt if isinstance(prompt, str) else self.prompt.text().strip()
        if prompt:
            model = self.model()
            call = partial(generate, prompt, model, **self.settings.get(model, {})) if model else partial(build, prompt)
            self.start_build(call)

    def compile_source(self):
        source = self.editor.toPlainText()
        if source.strip():
            self.start_build(partial(build_source, source, model=self.source_model, edited=True))

    def start_build(self, call):
        if self.building:
            return
        self.building = True
        self.submitted_editor = self.editor.toPlainText()
        self.make.setEnabled(False)
        self.compile.setEnabled(False)
        self.statusBar().showMessage('Building…')
        self.run_job(lambda: Scene(call()), self.build_ready)

    def build_ready(self, scene, error):
        self.building = False
        self.make.setEnabled(True)
        self.compile.setEnabled(True)
        changed = self.editor.toPlainText() != self.submitted_editor
        if error:
            source = getattr(error, 'source', None)
            if source:
                self.receive_source(source, getattr(error, 'model', None), changed)
            self.statusBar().showMessage(str(error))
            return
        self.latest = scene
        self.viewer.add(scene)
        self.export.setEnabled(True)
        meta = scene.extras.get('jamit', {})
        self.receive_source(meta.get('source', ''), meta.get('model'), changed)
        self.native.setPlainText(json.dumps(scene.document, indent=2))
        self.report.setPlainText(json.dumps(meta.get('assembly'), indent=2))
        message = scene.document['name']
        if changed:
            message += ' · Draft preserved'
        self.statusBar().showMessage(message)

    def receive_source(self, source, model, preserve):
        if preserve:
            self.returned = (source, model)
            self.load_returned.show()
        else:
            self.returned = None
            self.load_returned.hide()
            self.editor.setPlainText(source)
            self.source_model = model
            self.origin.setText(model or 'Local CAD')

    def restore_source(self):
        if self.returned and QMessageBox.question(
            self, 'Replace draft?', 'Replace the current editor contents with the returned Python?'
        ) == QMessageBox.StandardButton.Yes:
            self.receive_source(*self.returned, False)
            self.tabs.setCurrentWidget(self.editor)

    def save_file(self, name, data):
        path, _ = QFileDialog.getSaveFileName(self, 'Save', name)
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
    window.show()
    return app.exec()
