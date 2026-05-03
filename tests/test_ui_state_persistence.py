import json
import os
import tempfile
import unittest


class UIStatePersistenceTests(unittest.TestCase):
    def test_load_switch_states_sets_globals_last_paths(self):
        from modules import ui
        import modules.globals as g

        with tempfile.TemporaryDirectory() as tmp_dir:
            source_path = os.path.join(tmp_dir, "source.jpg")
            target_path = os.path.join(tmp_dir, "target.mp4")
            open(source_path, "w", encoding="utf-8").close()
            open(target_path, "w", encoding="utf-8").close()

            payload = {
                "last_source_path": source_path,
                "last_target_path": target_path,
            }
            with open("switch_states.json", "w", encoding="utf-8") as f:
                json.dump(payload, f)

            try:
                ui.load_switch_states()
                self.assertEqual(g.source_path, source_path)
                self.assertEqual(g.target_path, target_path)
            finally:
                if os.path.exists("switch_states.json"):
                    os.remove("switch_states.json")

    def test_load_state_returns_last_paths_when_file_exists(self):
        from modules import ui

        with tempfile.TemporaryDirectory() as tmp_dir:
            state_path = os.path.join(tmp_dir, "switch_states.json")
            payload = {
                "last_source_path": "/tmp/source.jpg",
                "last_target_path": "/tmp/target.mp4",
            }
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)

            last_source, last_target = ui.load_last_paths(state_path)

            self.assertEqual(last_source, "/tmp/source.jpg")
            self.assertEqual(last_target, "/tmp/target.mp4")

    def test_save_state_persists_last_paths(self):
        from modules import ui

        with tempfile.TemporaryDirectory() as tmp_dir:
            state_path = os.path.join(tmp_dir, "switch_states.json")

            ui.save_last_paths(state_path, "/tmp/source.jpg", "/tmp/target.mp4")

            with open(state_path, "r", encoding="utf-8") as f:
                payload = json.load(f)

            self.assertEqual(payload.get("last_source_path"), "/tmp/source.jpg")
            self.assertEqual(payload.get("last_target_path"), "/tmp/target.mp4")


if __name__ == "__main__":
    unittest.main()
