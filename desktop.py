"""Jamit's native desktop controls and background CAD jobs."""
from functools import partial
import json
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QKeySequence, QSurfaceFormat
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QGraphicsDropShadowEffect, QPlainTextEdit, QPushButton, QTabWidget, QVBoxLayout, QWidget,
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


class ModelPicker(QComboBox):
    opened = Signal()
    settings_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.lineEdit().setPlaceholderText('Search or enter a model ID')
        self.setMinimumWidth(290)
        self.addItem('Local library', '')
        self.addItem('Settings…', None)
        self.view().pressed.connect(self.remember_selection)
        self.activated.connect(self.select_item)
        self.previous = (0, 'Local library')

    def remember_selection(self, *_):
        if self.currentIndex() != 1:
            self.previous = self.currentIndex(), self.currentText()

    def showPopup(self):
        self.remember_selection()
        self.opened.emit()
        super().showPopup()

    def select_item(self, index):
        if index == 1:
            index, text = self.previous
            self.setCurrentIndex(index)
            self.setEditText(text)
            QTimer.singleShot(0, self.settings_requested.emit)
        else:
            self.remember_selection()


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
        self.work = QDialog(self)
        self.work.setWindowTitle('Python & CAD')
        self.work.resize(800, 600)
        layout = QVBoxLayout(self.work)
        layout.addWidget(self.origin)
        layout.addWidget(self.tabs)
        layout.addLayout(self.row(self.compile, self.button('Save tab', self.save_tab), self.load_returned))

        self.model_dialog = QDialog(self)
        self.model_dialog.setWindowTitle('Model')
        self.models = ModelPicker()
        QVBoxLayout(self.model_dialog).addWidget(self.models)
        self.model_dialog.resize(460, 64)
        self.catalog_loaded = False
        self.catalog_loading = False
        self.models.opened.connect(self.fetch_catalog)
        self.models.settings_requested.connect(self.configure)
        self.models.addItem('Shibugaki CAD', 'accounts/admin-uydt6cyfnk6s/models/shibugaki-cad-0ee48e90')
        self.models.addItem('GLM 5.3 Flash', 'accounts/fireworks/models/glm-5p3-flash')
        self.models.addItem('DeepSeek V4.1 Flash', 'accounts/fireworks/models/deepseek-v4p1-flash')
        self.setCentralWidget(self.viewer)
        self.prompt = QLineEdit(self.viewer)
        self.prompt.setMaxLength(800)
        self.prompt.setAccessibleName('Prompt')
        self.prompt.returnPressed.connect(self.submit)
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
        self.message.hide()
        self.models.currentTextChanged.connect(self.model_changed)
        self.model_changed()
        file_menu = self.menuBar().addMenu('File')
        self.export = file_menu.addAction('Export GLB…', self.export_glb)
        self.export.setShortcut(QKeySequence('Ctrl+E'))
        self.export.setEnabled(False)
        tools = self.menuBar().addMenu('Tools')
        tools.addAction('Model…', self.choose_model).setShortcut(QKeySequence('Ctrl+Shift+M'))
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
        width = min(640, self.viewer.width() - 48)
        left = (self.viewer.width() - width) // 2
        top = self.viewer.height() - 94
        self.prompt.setGeometry(left, top, width, 58)
        self.message.setGeometry(left, top - 66, width, 56)

    def notify(self, text):
        self.message.setText(text)
        self.message.setToolTip(text)
        self.message.setVisible(bool(text))

    def choose_model(self):
        self.fetch_catalog()
        self.model_dialog.show()
        self.model_dialog.raise_()
        self.models.setFocus()
        self.model_dialog.activateWindow()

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

    def model(self):
        text = self.models.currentText().strip()
        if self.models.currentIndex() >= 0 and text == self.models.itemText(self.models.currentIndex()):
            return self.models.currentData()
        return text

    def model_changed(self):
        model = self.model()
        self.prompt.setPlaceholderText(
            f'Describe an object · {self.models.currentText()} (paid)' if model else 'What do you want to make?'
        )
        self.prompt.setToolTip(model or 'Local library')

    def run_job(self, call, done):
        job = Job(call)
        job.signals.done.connect(done, Qt.ConnectionType.QueuedConnection)
        self.pool.start(job)

    def fetch_catalog(self):
        if self.catalog_loaded or self.catalog_loading:
            return
        self.catalog_loading = True
        self.run_job(catalog, self.catalog_ready)

    def catalog_ready(self, rows, error):
        self.catalog_loading = False
        if error:
            self.notify(str(error))
            return
        self.catalog_loaded = True
        labels = json.loads(Path(__file__).with_name('models.json').read_text())
        for row in rows:
            model = row['id']
            if self.models.findData(model) < 0:
                label = labels.get(model.rsplit('/', 1)[-1], model)
                if self.models.findText(label) >= 0:
                    label = model
                self.models.addItem(label if row['chat'] else label + ' (chat unverified)', model)
        if self.models.view().isVisible():
            self.models.view().doItemsLayout()

    def configure(self):
        model = self.model()
        if not model:
            self.notify('Select a Fireworks model to set its generation options.')
            return
        dialog = QDialog(self.model_dialog)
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
        self.prompt.setReadOnly(True)
        self.compile.setEnabled(False)
        self.notify('Building…')
        self.work.setWindowTitle('Building…')
        self.run_job(lambda: Scene(call()), self.build_ready)

    def build_ready(self, scene, error):
        self.building = False
        self.prompt.setReadOnly(False)
        self.compile.setEnabled(True)
        self.work.setWindowTitle('Python & CAD')
        changed = self.editor.toPlainText() != self.submitted_editor
        if error:
            source = getattr(error, 'source', None)
            if source:
                self.receive_source(source, getattr(error, 'model', None), changed)
            self.notify(str(error))
            if self.work.isVisible():
                QMessageBox.warning(self.work, 'Build Python', str(error))
            return
        self.latest = scene
        self.viewer.add(scene)
        self.export.setEnabled(True)
        meta = scene.extras.get('jamit', {})
        self.receive_source(meta.get('source', ''), meta.get('model'), changed)
        self.native.setPlainText(json.dumps(scene.document, indent=2))
        self.report.setPlainText(json.dumps(meta.get('assembly'), indent=2))
        self.joints.setEnabled(any(item.scene.joints for item in self.viewer.creations))
        self.notify('Draft preserved' if changed else '')
        self.setWindowTitle(scene.document['name'] + ' — Jamit')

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
    window.show()
    return app.exec()
