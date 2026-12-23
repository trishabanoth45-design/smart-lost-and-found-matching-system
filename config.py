
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
os.makedirs(INSTANCE_DIR, exist_ok=True)

UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

DATABASE_PATH = os.path.join(INSTANCE_DIR, "lost_found.db")

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()

# Convert Render PostgreSQL URL
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace(
        "postgres://",
        "postgresql://",
        1
    )


class Config:

    SECRET_KEY = os.environ.get(
        "SECRET_KEY",
        "development-key-change-this"
    )

    SQLALCHEMY_DATABASE_URI = (
        DATABASE_URL
        if DATABASE_URL
        else "sqlite:///" + DATABASE_PATH.replace("\\", "/")
    )

    SQLALCHEMY_TRACK_MODIFICATIONS = False

    SQLALCHEMY_ENGINE_OPTIONS = {
        "pool_pre_ping": True
    }

    UPLOAD_FOLDER = UPLOAD_DIR

    ALLOWED_EXTENSIONS = {
        "png", "jpg", "jpeg", "webp"
    }

    MAX_CONTENT_LENGTH = 5 * 1024 * 1024
