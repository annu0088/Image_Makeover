import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from PIL import Image
from pymongo.errors import DuplicateKeyError

from database import (
    create_account,
    create_session,
    delete_session,
    get_account,
    get_image_history,
    get_session_username,
    migrate_local_account,
    save_image_history,
    save_result_history,
    verify_password,
)


class MemoryCursor:
    def __init__(self, documents):
        self.documents = documents

    def sort(self, field, direction):
        self.documents.sort(key=lambda item: item[field], reverse=direction < 0)
        return self

    def limit(self, count):
        self.documents = self.documents[:count]
        return self

    def __iter__(self):
        return iter(self.documents)


class MemoryCollection:
    def __init__(self):
        self.documents = {}

    def create_index(self, *args, **kwargs):
        return None

    def find_one(self, query, projection=None):
        document = self.documents.get(query["_id"])
        if document is None or projection is None:
            return document
        return {key: document[key] for key, value in projection.items() if value and key in document}

    def insert_one(self, document):
        if document["_id"] in self.documents:
            raise DuplicateKeyError("duplicate key")
        self.documents[document["_id"]] = document

    def update_one(self, query, update, upsert=False):
        identifier = query["_id"]
        if identifier not in self.documents and upsert:
            self.documents[identifier] = {
                "_id": identifier,
                **update["$setOnInsert"],
            }

    def delete_one(self, query):
        self.documents.pop(query["_id"], None)

    def find(self, query):
        return MemoryCursor(
            [
                document.copy()
                for document in self.documents.values()
                if all(document.get(key) == value for key, value in query.items())
            ]
        )


class MemoryDatabase:
    def __init__(self):
        self.users = MemoryCollection()
        self.sessions = MemoryCollection()
        self.image_history = MemoryCollection()


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.database = MemoryDatabase()

    def test_account_password_and_session_lifecycle(self):
        self.assertTrue(create_account(self.database, "artist", "long-password-123"))
        self.assertFalse(create_account(self.database, "other", "another-password-123"))

        account = get_account(self.database)
        self.assertNotIn("password", account)
        self.assertTrue(verify_password(account, "artist", "long-password-123"))
        self.assertFalse(verify_password(account, "artist", "wrong-password"))

        token = create_session(self.database, "artist")
        self.assertNotIn(token, self.database.sessions.documents)
        self.assertEqual(get_session_username(self.database, token), "artist")
        delete_session(self.database, token)
        self.assertIsNone(get_session_username(self.database, token))

    def test_uploaded_and_generated_images_are_saved_as_history(self):
        image = Image.new("RGB", (48, 32), (50, 100, 150))
        uploaded_id = save_image_history(
            self.database,
            "artist",
            "content",
            image,
            "photo.jpg",
            upload_id="upload-1",
        )
        self.assertEqual(
            save_image_history(
                self.database,
                "artist",
                "content",
                image,
                "photo.jpg",
                upload_id="upload-1",
            ),
            uploaded_id,
        )
        save_result_history(self.database, "artist", image)

        history = get_image_history(self.database, "artist", limit=20)
        self.assertEqual(len(history), 2)
        self.assertEqual({record["kind"] for record in history}, {"content", "result"})
        self.assertTrue(all(bytes(record["image_data"]).startswith(b"\xff\xd8") for record in history))

    def test_existing_local_account_migrates_without_plaintext_password(self):
        salt = b"test-salt"
        password_hash = hashlib.pbkdf2_hmac(
            "sha256",
            b"long-password-123",
            salt,
            600_000,
        )
        with tempfile.TemporaryDirectory() as directory:
            auth_path = Path(directory) / "auth.db"
            with closing(sqlite3.connect(auth_path)) as connection:
                with connection:
                    connection.execute(
                        """
                        CREATE TABLE account (
                            id INTEGER PRIMARY KEY,
                            username TEXT NOT NULL,
                            password_salt BLOB NOT NULL,
                            password_hash BLOB NOT NULL
                        )
                        """
                    )
                    connection.execute(
                        "INSERT INTO account VALUES (1, ?, ?, ?)",
                        ("artist", salt, password_hash),
                    )

            migrate_local_account(self.database, auth_path)

        account = get_account(self.database)
        self.assertEqual(account["username"], "artist")
        self.assertNotIn("password", account)
        self.assertTrue(verify_password(account, "artist", "long-password-123"))


if __name__ == "__main__":
    unittest.main()
