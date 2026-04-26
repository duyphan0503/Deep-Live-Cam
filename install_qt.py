import sys
try:
    from PyQt6.QtWidgets import QApplication, QMainWindow
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "PyQt6"])

