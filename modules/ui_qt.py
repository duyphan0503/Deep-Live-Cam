import sys
import os
import json
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QFileDialog)
from PyQt6.QtCore import QSettings

# Giả lập import từ globals
import modules.globals

class DeepLiveCamUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Deep-Live-Cam Qt6 Version")
        self.setGeometry(100, 100, 1000, 700)
        
        # Khởi tạo lưu trữ settings
        self.settings = QSettings("DeepLiveCam", "App")
        
        self.init_ui()
        self.load_last_state()
        
    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        
        left_panel = QVBoxLayout()
        right_panel = QVBoxLayout()
        
        self.source_label = QLabel("Source Image: None")
        self.btn_select_source = QPushButton("Select Source Image")
        self.btn_select_source.clicked.connect(self.select_source_path)
        
        left_panel.addWidget(self.source_label)
        left_panel.addWidget(self.btn_select_source)
        left_panel.addStretch()
        
        main_layout.addLayout(left_panel, 1)
        main_layout.addLayout(right_panel, 2)
        
    def load_last_state(self):
        # Tính năng lưu ảnh lần cuối mở
        last_source = self.settings.value("last_source_path", "", type=str)
        if last_source and os.path.exists(last_source):
            modules.globals.source_path = last_source
            self.source_label.setText(f"Source Image: {os.path.basename(last_source)}")
            
    def select_source_path(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.png *.jpg *.jpeg *.webp)"
        )
        if file_path:
            modules.globals.source_path = file_path
            self.source_label.setText(f"Source Image: {os.path.basename(file_path)}")
            # Lưu đường dẫn cho lần sau
            self.settings.setValue("last_source_path", file_path)

def run():
    app = QApplication(sys.argv)
    window = DeepLiveCamUI()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    run()
