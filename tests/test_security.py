import tempfile
import unittest
from pathlib import Path

from attendance_system.security import PasswordStore


class PasswordStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.store = PasswordStore(Path(self.temporary_directory.name) / "password.json")

    def test_round_trip_and_rejects_wrong_password(self):
        self.store.set("correct horse battery staple")
        self.assertTrue(self.store.check("correct horse battery staple"))
        self.assertFalse(self.store.check("incorrect"))

    def test_corrupt_password_file_is_rejected(self):
        self.store.path.write_text("not json", encoding="utf-8")
        self.assertFalse(self.store.check("password"))


if __name__ == "__main__":
    unittest.main()
