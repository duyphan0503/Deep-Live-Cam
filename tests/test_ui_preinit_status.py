import unittest


class UIPreInitStatusTests(unittest.TestCase):
    def test_update_status_does_not_crash_before_ui_init(self):
        from modules import ui

        try:
            ui.update_status("ffmpeg is not installed.")
        except Exception as exc:
            self.fail(f"update_status crashed before UI init: {exc}")


if __name__ == "__main__":
    unittest.main()
