import hashlib
import hmac
import secrets
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from bson.binary import Binary
from pymongo import ASCENDING, DESCENDING
from pymongo.errors import DuplicateKeyError
from PIL import Image


PASSWORD_HASH_ITERATIONS = 600_000
SINGLE_USER_ID = "single"


def initialize_database(database, local_auth_path):
    database.sessions.create_index([("username", ASCENDING)])
    database.image_history.create_index(
        [("username", ASCENDING), ("created_at", DESCENDING)]
    )
    migrate_local_account(database, local_auth_path)


def migrate_local_account(database, auth_path):
    auth_path = Path(auth_path)
    if not auth_path.is_file():
        return

    try:
        with closing(sqlite3.connect(auth_path)) as connection:
            with connection:
                has_account_table = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'account'"
                ).fetchone()
                if not has_account_table:
                    return
                account = connection.execute(
                    "SELECT username, password_salt, password_hash FROM account WHERE id = 1"
                ).fetchone()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Could not read the existing local account: {exc}") from exc

    if account is None:
        return

    username, password_salt, password_hash = account
    database.users.update_one(
        {"_id": SINGLE_USER_ID},
        {
            "$setOnInsert": {
                "username": username,
                "password_salt": Binary(password_salt),
                "password_hash": Binary(password_hash),
                "created_at": datetime.now(timezone.utc),
            }
        },
        upsert=True,
    )


def get_account(database):
    return database.users.find_one({"_id": SINGLE_USER_ID})


def create_account(database, username, password):
    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_HASH_ITERATIONS,
    )
    try:
        database.users.insert_one(
            {
                "_id": SINGLE_USER_ID,
                "username": username,
                "password_salt": Binary(salt),
                "password_hash": Binary(password_hash),
                "created_at": datetime.now(timezone.utc),
            }
        )
    except DuplicateKeyError:
        return False
    return True


def verify_password(account, username, password):
    if account is None:
        return False

    expected_username = account["username"]
    username_matches = hmac.compare_digest(
        username.encode("utf-8"),
        expected_username.encode("utf-8"),
    )
    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes(account["password_salt"]),
        PASSWORD_HASH_ITERATIONS,
    )
    password_matches = hmac.compare_digest(
        password_hash,
        bytes(account["password_hash"]),
    )
    return username_matches and password_matches


def create_session(database, username):
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    database.sessions.insert_one(
        {
            "_id": token_hash,
            "username": username,
            "created_at": datetime.now(timezone.utc),
        }
    )
    return token


def get_session_username(database, token):
    if not token:
        return None

    token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    session = database.sessions.find_one({"_id": token_hash}, {"username": 1})
    return session["username"] if session else None


def delete_session(database, token):
    if token:
        token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
        database.sessions.delete_one({"_id": token_hash})


def save_image_history(database, username, kind, image, filename, upload_id=None):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=84, optimize=True)
    image_bytes = buffer.getvalue()
    identity = upload_id or hashlib.sha256(image_bytes).hexdigest()
    record_id = hashlib.sha256(
        f"{username}:{kind}:{identity}".encode("utf-8")
    ).hexdigest()
    database.image_history.update_one(
        {"_id": record_id},
        {
            "$setOnInsert": {
                "username": username,
                "kind": kind,
                "filename": filename,
                "mime_type": "image/jpeg",
                "image_data": Binary(image_bytes),
                "created_at": datetime.now(timezone.utc),
            }
        },
        upsert=True,
    )
    return record_id


def save_result_history(database, username, image):
    return save_image_history(
        database,
        username,
        "result",
        image,
        "image-makeover.jpg",
        upload_id=uuid.uuid4().hex,
    )


def get_image_history(database, username, limit=20):
    return list(
        database.image_history.find({"username": username})
        .sort("created_at", DESCENDING)
        .limit(limit)
    )
