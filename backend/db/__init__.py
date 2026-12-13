"""Database persistence package for accounts and service storage."""
from backend.db.connection import (
    atomic_transaction,
    managed_sqlite,
    open_sqlite,
    secure_dir_permissions,
    secure_file_permissions,
    validate_path_containment,
)
from backend.db.migrations import Migration, MigrationManager
from backend.db.schemas import (
    auth_migrations,
    history_migrations,
    practice_migrations,
    timetable_migrations,
    uploads_migrations,
)

__all__ = [
    "atomic_transaction",
    "managed_sqlite",
    "open_sqlite",
    "secure_dir_permissions",
    "secure_file_permissions",
    "validate_path_containment",
    "Migration",
    "MigrationManager",
    "auth_migrations",
    "history_migrations",
    "practice_migrations",
    "timetable_migrations",
    "uploads_migrations",
]
