"""Unit tests for MySQL-compatible checkpoint saver behavior."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import pytest

from langchain_oceanbase.checkpointer import MIGRATIONS, OceanBaseCheckpointSaver


@pytest.fixture
def saver(monkeypatch: pytest.MonkeyPatch) -> OceanBaseCheckpointSaver:
    """Create a saver without opening a real database connection."""
    monkeypatch.setattr(
        OceanBaseCheckpointSaver, "_create_client", lambda self, **_: None
    )
    return OceanBaseCheckpointSaver(connection_args={})


def test_build_where_clause_unquotes_string_metadata_filters(
    saver: OceanBaseCheckpointSaver,
) -> None:
    """String metadata filters should compare against unquoted JSON values."""
    where_clause, params = saver._build_where_clause(
        None,
        {"source": "loop"},
        None,
    )

    assert (
        "JSON_UNQUOTE(JSON_EXTRACT(c.metadata, '$.source')) = :filter_source"
        in where_clause
    )
    assert params == {"filter_source": "loop"}


def test_index_migrations_avoid_mysql_unsupported_if_not_exists() -> None:
    """MySQL should receive CREATE INDEX statements without IF NOT EXISTS."""
    index_migrations = [
        migration.strip()
        for migration in MIGRATIONS
        if migration.strip().startswith("CREATE INDEX")
    ]

    assert index_migrations
    assert all("IF NOT EXISTS" not in migration for migration in index_migrations)


def test_mysql_primary_keys_fit_innodb_utf8mb4_index_limit() -> None:
    """Composite primary key column widths should stay within MySQL's key limit."""
    checkpoint_blobs = MIGRATIONS[2]
    checkpoint_writes = MIGRATIONS[3]

    assert "channel VARCHAR(128)" in checkpoint_blobs
    assert "version VARCHAR(128)" in checkpoint_blobs
    assert "checkpoint_id VARCHAR(128)" in checkpoint_writes
    assert "task_id VARCHAR(128)" in checkpoint_writes


class _FakeResult:
    def __init__(self, row: tuple[int] | None = None) -> None:
        self._row = row

    def fetchone(self) -> tuple[int] | None:
        return self._row


class _FakeConnection:
    def __init__(self, *, version: int, fail_sql: str | None = None) -> None:
        self.version = version
        self.fail_sql = fail_sql
        self.executed_sql: list[str] = []
        self.commits = 0
        self.rollbacks = 0

    def execute(self, statement, params=None):  # type: ignore[no-untyped-def]
        sql = str(statement)
        self.executed_sql.append(sql)
        if "SELECT COALESCE(MAX(v), -1) FROM checkpoint_migrations" in sql:
            return _FakeResult((self.version,))
        if self.fail_sql is not None and self.fail_sql in sql:
            raise RuntimeError("syntax error")
        return _FakeResult()

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


def test_setup_repairs_missing_indexes_when_versions_are_already_recorded(
    saver: OceanBaseCheckpointSaver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """setup() should repair missing indexes even when index migrations are marked applied."""
    conn = _FakeConnection(version=6)

    @contextmanager
    def fake_cursor():  # type: ignore[no-untyped-def]
        yield conn

    monkeypatch.setattr(saver, "_connection", fake_cursor)
    monkeypatch.setattr(saver, "_existing_index_names", lambda *_: set())

    monkeypatch.setattr(saver, "_check_schema", lambda *_, **kw: None)
    saver.setup()

    create_index_sql = [sql for sql in conn.executed_sql if "CREATE INDEX" in sql]
    assert len(create_index_sql) == 3


def test_setup_reraises_unexpected_missing_index_repair_error(
    saver: OceanBaseCheckpointSaver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected index repair failures should abort setup instead of being recorded as success."""
    conn = _FakeConnection(version=6, fail_sql="CREATE INDEX idx_checkpoints_thread_id")

    @contextmanager
    def fake_cursor():  # type: ignore[no-untyped-def]
        yield conn

    monkeypatch.setattr(saver, "_connection", fake_cursor)
    monkeypatch.setattr(saver, "_existing_index_names", lambda *_: set())

    with pytest.raises(RuntimeError, match="syntax error"):
        saver.setup()


def test_setup_converts_only_remaining_unsafe_tables(saver, monkeypatch):
    from unittest.mock import MagicMock

    from langchain_oceanbase.checkpointer import _CHECKPOINT_COLUMNS

    conn = MagicMock()
    conn.dialect.identifier_preparer.quote_identifier.side_effect = lambda name: (
        f"`{name}`"
    )
    conn.execute.return_value.fetchone.return_value = (6,)
    unsafe = {"checkpoint_blobs"}
    altered = []

    def execute(sql):
        table = sql.split("`")[1]
        if sql.startswith("ALTER TABLE"):
            assert "CONVERT TO CHARACTER SET utf8mb4 COLLATE utf8mb4_bin" in sql
            altered.append(table)
            unsafe.remove(table)
        else:
            assert sql.startswith("SHOW FULL COLUMNS")
            rows = [
                (
                    name,
                    "varchar",
                    "utf8mb4_general_ci" if table in unsafe else "utf8mb4_bin",
                )
                for name in _CHECKPOINT_COLUMNS[table]
            ]
            result = MagicMock()
            result.fetchall.return_value = rows
            return result

    conn.exec_driver_sql.side_effect = execute
    monkeypatch.setattr(saver, "_connection", lambda: nullcontext(conn))
    monkeypatch.setattr(saver, "_ensure_required_indexes", lambda _: None)

    with pytest.raises(RuntimeError, match="Run setup"):
        saver.delete_thread("ALICE")
    conn.execute.assert_not_called()
    saver.setup()
    saver.setup()
    assert altered == ["checkpoint_blobs"]
    assert saver._schema_verified


@pytest.mark.parametrize("custom", [False, True])
def test_unverified_migration_fails_closed(custom):
    from unittest.mock import MagicMock

    from langchain_oceanbase._checkpoint_schema import ensure_binary_collation

    conn = MagicMock()
    rows = [("thread_id", "varchar", "utf8mb4_general_ci")]
    if custom:
        rows.append(("extra", "varchar", "utf8mb4_general_ci"))
    conn.exec_driver_sql.return_value.fetchall.return_value = rows
    with pytest.raises(RuntimeError, match="utf8mb4_bin"):
        ensure_binary_collation(conn, "checkpoints", ("thread_id",), migrate=True)
    # A custom schema needs manual migration. Otherwise verify the result of ALTER.
    assert conn.exec_driver_sql.call_count == (1 if custom else 3)
