"""Explicit public exports; implementations load on first access."""

EXPORTS: dict[str, tuple[str, str]] = {
    "AppDatabase": ("cayu.app_database.database", "AppDatabase"),
    "AppDatabaseError": ("cayu.app_database.errors", "AppDatabaseError"),
    "AppRevision": ("cayu.app_database.revisions", "AppRevision"),
    "CommitOutcomeUnknown": ("cayu.app_database.errors", "CommitOutcomeUnknown"),
    "SharedDatabase": ("cayu.app_database.database", "SharedDatabase"),
    "TransactionBroken": ("cayu.app_database.errors", "TransactionBroken"),
    "app_database_url": ("cayu.app_database.database", "app_database_url"),
    "lock": ("cayu.app_database.locks", "lock"),
    "try_lock": ("cayu.app_database.locks", "try_lock"),
}

PUBLIC_NAMES = list(EXPORTS)
