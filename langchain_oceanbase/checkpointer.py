"""OceanBase checkpoint saver for LangGraph.

This module provides a checkpointer implementation for LangGraph that uses
OceanBase as the persistence backend. It allows LangGraph agents to persist
their state within and across multiple interactions.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import Any, Dict, Optional, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_serializable_checkpoint_metadata,
)
from langgraph.checkpoint.serde.base import SerializerProtocol
from pyobvector import ObVecClient  # type: ignore[import-untyped]
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import ResourceClosedError
from sqlalchemy.pool import NullPool

from langchain_oceanbase._checkpoint_schema import ensure_binary_collation
from langchain_oceanbase.exceptions import OceanBaseConnectionError
from langchain_oceanbase.vectorstores import DEFAULT_OCEANBASE_CONNECTION

logger = logging.getLogger(__name__)

MetadataInput = Dict[str, Any] | None
_BLOB_PREFIX = b"base64:"

# MySQL-compatible migrations for OceanBase
MIGRATIONS = [
    # Migration 0: Create migrations tracking table
    """CREATE TABLE IF NOT EXISTS checkpoint_migrations (
        v INT PRIMARY KEY
    );""",
    # Migration 1: Create checkpoints table
    """CREATE TABLE IF NOT EXISTS checkpoints (
        thread_id VARCHAR(255) NOT NULL,
        checkpoint_ns VARCHAR(255) NOT NULL DEFAULT '',
        checkpoint_id VARCHAR(255) NOT NULL,
        parent_checkpoint_id VARCHAR(255),
        `type` VARCHAR(255),
        checkpoint JSON NOT NULL,
        metadata JSON,
        PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
    ) DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;""",
    # Migration 2: Create checkpoint_blobs table
    """CREATE TABLE IF NOT EXISTS checkpoint_blobs (
        thread_id VARCHAR(255) NOT NULL,
        checkpoint_ns VARCHAR(255) NOT NULL DEFAULT '',
        channel VARCHAR(128) NOT NULL,
        version VARCHAR(128) NOT NULL,
        `type` VARCHAR(255) NOT NULL,
        `blob` LONGBLOB,
        PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
    ) DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;""",
    # Migration 3: Create checkpoint_writes table
    """CREATE TABLE IF NOT EXISTS checkpoint_writes (
        thread_id VARCHAR(255) NOT NULL,
        checkpoint_ns VARCHAR(255) NOT NULL DEFAULT '',
        checkpoint_id VARCHAR(128) NOT NULL,
        task_id VARCHAR(128) NOT NULL,
        idx INT NOT NULL,
        channel VARCHAR(255) NOT NULL,
        `type` VARCHAR(255),
        `blob` LONGBLOB NOT NULL,
        task_path VARCHAR(255) NOT NULL DEFAULT '',
        PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
    ) DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;""",
    # Migration 4: Add indexes for better query performance
    """CREATE INDEX idx_checkpoints_thread_id
       ON checkpoints(thread_id);""",
    # Migration 5: Add index on checkpoint_blobs
    """CREATE INDEX idx_checkpoint_blobs_thread_id
       ON checkpoint_blobs(thread_id);""",
    # Migration 6: Add index on checkpoint_writes
    """CREATE INDEX idx_checkpoint_writes_thread_id
       ON checkpoint_writes(thread_id);""",
]

_CHECKPOINT_COLUMNS = {
    "checkpoints": (
        "thread_id",
        "checkpoint_ns",
        "checkpoint_id",
        "parent_checkpoint_id",
        "type",
    ),
    "checkpoint_blobs": ("thread_id", "checkpoint_ns", "channel", "version", "type"),
    "checkpoint_writes": (
        "thread_id",
        "checkpoint_ns",
        "checkpoint_id",
        "task_id",
        "channel",
        "type",
        "task_path",
    ),
}

REQUIRED_INDEX_MIGRATIONS = (
    ("checkpoints", "idx_checkpoints_thread_id", MIGRATIONS[4]),
    ("checkpoint_blobs", "idx_checkpoint_blobs_thread_id", MIGRATIONS[5]),
    ("checkpoint_writes", "idx_checkpoint_writes_thread_id", MIGRATIONS[6]),
)

# SQL for selecting checkpoints with channel values and pending writes
SELECT_SQL = """
SELECT
    c.thread_id,
    c.checkpoint_ns,
    c.checkpoint_id,
    c.parent_checkpoint_id,
    c.type,
    c.checkpoint,
    c.metadata
FROM checkpoints c
"""

# SQL for upserting checkpoint blobs (MySQL ON DUPLICATE KEY UPDATE syntax)
UPSERT_CHECKPOINT_BLOBS_SQL = """
INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, channel, version, `type`, `blob`)
VALUES (:thread_id, :checkpoint_ns, :channel, :version, :type, :blob)
ON DUPLICATE KEY UPDATE
    `type` = VALUES(`type`),
    `blob` = VALUES(`blob`)
"""

# SQL for upserting checkpoints
UPSERT_CHECKPOINTS_SQL = """
INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, `type`, checkpoint, metadata)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON DUPLICATE KEY UPDATE
    checkpoint = VALUES(checkpoint),
    metadata = VALUES(metadata)
"""

# SQL for upserting checkpoint writes
UPSERT_CHECKPOINT_WRITES_SQL = """
INSERT INTO checkpoint_writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, `type`, `blob`)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON DUPLICATE KEY UPDATE
    channel = VALUES(channel),
    `type` = VALUES(`type`),
    `blob` = VALUES(`blob`)
"""

# SQL for inserting checkpoint writes (ignore on conflict)
INSERT_CHECKPOINT_WRITES_SQL = """
INSERT IGNORE INTO checkpoint_writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, `type`, `blob`)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


class OceanBaseCheckpointSaver(BaseCheckpointSaver[str]):
    """Checkpointer that stores checkpoints in an OceanBase database.

    This checkpointer allows LangGraph agents to persist their state in OceanBase,
    enabling features like conversation memory, time travel, and fault tolerance.

    Setup:
        Install ``langchain-oceanbase`` and deploy a standalone OceanBase server.

        .. code-block:: bash

            pip install -U langchain-oceanbase
            docker run --name=oceanbase -e MODE=mini -e OB_SERVER_IP=127.0.0.1 \\
                -p 2881:2881 -d oceanbase/oceanbase-ce:latest

    Example:
        .. code-block:: python

            from langchain_oceanbase import OceanBaseCheckpointSaver
            from langgraph.graph import StateGraph

            # Create checkpointer
            connection_args = {
                "host": "127.0.0.1",
                "port": "2881",
                "user": "root@test",
                "password": "",
                "db_name": "test",
            }
            checkpointer = OceanBaseCheckpointSaver(connection_args=connection_args)
            checkpointer.setup()

            # Use with LangGraph
            graph = StateGraph(...)
            app = graph.compile(checkpointer=checkpointer)

            # Run with thread_id for persistence
            config = {"configurable": {"thread_id": "my-thread"}}
            result = app.invoke({"messages": [...]}, config)

    Attributes:
        connection_args: Dictionary containing OceanBase connection parameters.
        obvector: The OceanBase vector client used for database operations.
    """

    lock: threading.Lock
    _executor: ThreadPoolExecutor
    _serialize_access: bool

    def __init__(
        self,
        connection_args: Optional[Dict[str, Any]] = None,
        *,
        serde: Optional[SerializerProtocol] = None,
        max_workers: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the OceanBase checkpoint saver.

        Args:
            connection_args: Connection parameters for OceanBase. Should include:
                - host: OceanBase server host (default: "localhost")
                - port: OceanBase server port (default: "2881")
                - user: Database username (default: "root@test")
                - password: Database password (default: "")
                - db_name: Database name (default: "test")
                - path: Embedded SeekDB data directory. When set, uses
                  in-process SeekDB instead of a remote connection.
                  Requires ``pip install langchain-oceanbase[pyseekdb]``.
            serde: Optional serializer for encoding/decoding checkpoints.
            max_workers: Maximum number of threads in the executor pool
                for async operations. Defaults to None (uses Python's default).
            **kwargs: Additional arguments passed to ObVecClient.
        """
        super().__init__(serde=serde)
        self.connection_args: Dict[str, Any] = (
            connection_args
            if connection_args is not None
            else DEFAULT_OCEANBASE_CONNECTION
        )
        self.lock = threading.Lock()
        self._schema_verified = False
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._kwargs = kwargs
        self._create_client(**kwargs)

        # Embedded SeekDB runs against a non-thread-safe, process-wide singleton
        # and must serialize all access via self.lock. Remote OceanBase/MySQL use
        # SQLAlchemy's thread-safe pool and need no global lock — serializing them
        # would needlessly bottleneck concurrency. Detect embedded via the
        # connection_args signal plus a NullPool backstop (see the helper).
        self._serialize_access = self._requires_serialized_access()

    def close(self) -> None:
        """Shut down the thread pool executor backing the async methods.

        Safe to call multiple times. After calling, the async methods can no
        longer be used. Prefer using the saver as a (async) context manager so
        this is invoked automatically.
        """
        self._executor.shutdown(wait=True)

    def __enter__(self) -> "OceanBaseCheckpointSaver":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    async def __aenter__(self) -> "OceanBaseCheckpointSaver":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        # Best-effort cleanup so a saver that was neither closed nor used as a
        # context manager does not leak its worker threads. Never wait or raise
        # from a finalizer.
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=False)

    def _create_client(self, **kwargs: Any) -> None:
        """Create and initialize the OceanBase vector client.

        Args:
            **kwargs: Additional arguments passed to ObVecClient constructor.

        Raises:
            OceanBaseConnectionError: If connection to OceanBase fails.
        """
        path = self.connection_args.get("path")
        db_name = self.connection_args.get("db_name", "test")

        try:
            if path is not None:
                self.obvector: ObVecClient = ObVecClient(
                    path=path,
                    db_name=db_name,
                    **kwargs,
                )
            else:
                host = self.connection_args.get("host", "localhost")
                port = self.connection_args.get("port", "2881")
                user = self.connection_args.get("user", "root@test")
                password = self.connection_args.get("password", "")
                self.obvector = ObVecClient(
                    uri=f"{host}:{port}",
                    user=user,
                    password=password,
                    db_name=db_name,
                    **kwargs,
                )
        except Exception as e:
            error_msg = str(e).lower()
            if (
                "connect" in error_msg
                or "refused" in error_msg
                or "timeout" in error_msg
            ):
                raise OceanBaseConnectionError(
                    f"Failed to connect to OceanBase: {e}",
                    host=self.connection_args.get("host", "localhost"),
                    port=self.connection_args.get("port", "2881"),
                ) from e
            # Re-raise other exceptions as-is
            logger.error(f"Failed to create OceanBase client: {e}")
            raise

    def _requires_serialized_access(self) -> bool:
        """Return True when DB access must be serialized through ``self.lock``.

        Embedded SeekDB wraps a non-thread-safe, process-wide singleton, so its
        connections must run one at a time; remote OceanBase/MySQL use a
        thread-safe connection pool and need no global lock. Embedded is detected
        two ways: an explicit ``path`` / ``pyseekdb_client`` in ``connection_args``
        (``path`` is what :meth:`_create_client` branches on), and — as the
        load-bearing backstop for embedded clients/engines supplied via
        ``**kwargs`` (which never appear in ``connection_args``) — a ``NullPool``
        engine, which is what pyobvector builds for every embedded backend. Also
        serialize when the pool cannot be determined.
        """
        if (
            self.connection_args.get("path") is not None
            or self.connection_args.get("pyseekdb_client") is not None
        ):
            return True
        pool = getattr(getattr(self, "obvector", None), "engine", None)
        pool = getattr(pool, "pool", None)
        return pool is None or isinstance(pool, NullPool)

    @contextmanager
    def _connection(self) -> Iterator[Connection]:
        """Create a database connection as a context manager.

        Acquires the global lock only for backends that require serialized
        access (embedded SeekDB); pooled remote backends run concurrently.

        Yields:
            A SQLAlchemy connection object for executing SQL statements.
        """
        lock_cm = self.lock if self._serialize_access else nullcontext()
        with lock_cm:
            with self.obvector.engine.connect() as conn:
                yield conn

    def _check_schema(self, conn: Connection, *, migrate: bool = False) -> None:
        for table, columns in _CHECKPOINT_COLUMNS.items():
            ensure_binary_collation(conn, table, columns, migrate=migrate)
        self._schema_verified = True

    @contextmanager
    def _cursor(self) -> Iterator[Connection]:
        # Applications may run setup once in a separate deployment job. Verify
        # the actual schema before this instance's first read or write as well.
        with self._connection() as conn:
            if not self._schema_verified:
                self._check_schema(conn)
            yield conn

    @staticmethod
    def _result_fetchone_or_none(result: Any) -> Any:
        """Fetch one row, treating closed empty SELECT results as no rows."""
        try:
            return result.fetchone()
        except ResourceClosedError:
            return None

    @staticmethod
    def _result_fetchall(result: Any) -> list[Any]:
        """Fetch all rows, treating closed empty SELECT results as empty."""
        try:
            return list(result.fetchall())
        except ResourceClosedError:
            return []

    @staticmethod
    def _encode_storage_blob(blob: bytes | None) -> bytes | None:
        """Encode binary blobs in a backend-safe representation."""
        if blob is None:
            return None
        return _BLOB_PREFIX + base64.b64encode(blob)

    @staticmethod
    def _decode_storage_blob(blob: Any) -> bytes | None:
        """Decode storage blobs while remaining compatible with existing raw bytes."""
        if blob is None:
            return None
        if isinstance(blob, memoryview):
            blob = blob.tobytes()
        elif isinstance(blob, bytearray):
            blob = bytes(blob)
        elif isinstance(blob, str):
            blob = blob.encode("utf-8")
        if isinstance(blob, bytes) and blob.startswith(_BLOB_PREFIX):
            return base64.b64decode(blob[len(_BLOB_PREFIX) :])
        return blob

    def setup(self) -> None:
        """Set up the checkpoint database.

        This method creates the necessary tables in the OceanBase database if they
        don't already exist and runs database migrations. It MUST be called directly
        by the user the first time the checkpointer is used.

        Example:
            .. code-block:: python

                checkpointer = OceanBaseCheckpointSaver(connection_args=connection_args)
                checkpointer.setup()  # Must be called before using the checkpointer
        """
        with self._connection() as conn:
            self._schema_verified = False
            # Create migrations table first
            conn.execute(text(MIGRATIONS[0]))
            conn.commit()

            # Get current migration version
            result = conn.execute(
                text("SELECT COALESCE(MAX(v), -1) FROM checkpoint_migrations")
            )
            row = self._result_fetchone_or_none(result)
            version = -1 if row is None else row[0]

            # Run pending migrations
            for v, migration in enumerate(MIGRATIONS[version + 1 :], start=version + 1):
                try:
                    conn.execute(text(migration))
                except Exception as exc:
                    conn.rollback()
                    if v < 4 or not self._is_duplicate_index_error(exc):
                        raise
                self._record_migration(conn, v)
                conn.commit()

            # Repair missing indexes for MySQL users who recorded old migrations
            # before index creation succeeded.
            self._ensure_required_indexes(conn)
            self._check_schema(conn, migrate=True)
            conn.commit()

    async def _run(self, func: Any, /, *args: Any, **kwargs: Any) -> Any:
        """Run a blocking callable on the executor without blocking the loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, partial(func, *args, **kwargs)
        )

    async def asetup(self) -> None:
        """Async version of setup using a thread pool executor."""
        await self._run(self.setup)

    @staticmethod
    def _is_duplicate_index_error(exc: Exception) -> bool:
        """Return True when an index DDL failed because the index already exists."""
        message = str(exc).lower()
        duplicate_markers = (
            "duplicate key name",
            "already exists",
            "already exist",
        )
        return any(marker in message for marker in duplicate_markers)

    @staticmethod
    def _record_migration(conn: Connection, version: int) -> None:
        """Record a successfully applied migration version."""
        conn.execute(
            text("INSERT INTO checkpoint_migrations (v) VALUES (:v)"),
            {"v": version},
        )

    def _existing_index_names(self, conn: Connection, table_name: str) -> set[str]:
        """Return the current index names for a table."""
        try:
            return {
                name
                for index in inspect(conn).get_indexes(table_name)
                if (name := index.get("name"))
            }
        except Exception:
            result = conn.execute(text(f"SHOW INDEX FROM `{table_name}`"))
            return {row[2] for row in self._result_fetchall(result)}

    def _ensure_required_indexes(self, conn: Connection) -> None:
        """Create any missing checkpoint indexes idempotently."""
        for table_name, index_name, migration_sql in REQUIRED_INDEX_MIGRATIONS:
            if index_name in self._existing_index_names(conn, table_name):
                continue
            try:
                conn.execute(text(migration_sql))
            except Exception as exc:
                if not self._is_duplicate_index_error(exc):
                    raise

    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """Async version of get_tuple using a thread pool executor."""
        return await self._run(self.get_tuple, config)

    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """Async version of list using a thread pool executor."""

        def _list_sync() -> list[CheckpointTuple]:
            return list(self.list(config, filter=filter, before=before, limit=limit))

        items = await self._run(_list_sync)
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Async version of put using a thread pool executor."""
        return await self._run(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Async version of put_writes using a thread pool executor."""
        await self._run(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        """Async version of delete_thread using a thread pool executor."""
        await self._run(self.delete_thread, thread_id)

    async def aprune(
        self,
        thread_ids: Sequence[str],
        *,
        strategy: str = "keep_latest",
    ) -> None:
        """Async version of prune using a thread pool executor."""
        await self._run(self.prune, thread_ids, strategy=strategy)

    async def acopy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        """Async version of copy_thread using a thread pool executor."""
        await self._run(self.copy_thread, source_thread_id, target_thread_id)

    async def adelete_for_runs(self, run_ids: Sequence[str]) -> None:
        """Async version of delete_for_runs using a thread pool executor."""
        await self._run(self.delete_for_runs, run_ids)

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """Get a checkpoint tuple from the database.

        This method retrieves a checkpoint tuple from the OceanBase database based
        on the provided config. If the config contains a `checkpoint_id` key, the
        checkpoint with the matching thread ID and checkpoint ID is retrieved.
        Otherwise, the latest checkpoint for the given thread ID is retrieved.

        Args:
            config: Configuration specifying which checkpoint to retrieve.
                Must contain `thread_id` in the `configurable` key.

        Returns:
            The retrieved checkpoint tuple, or None if no matching checkpoint was found.

        Example:
            .. code-block:: python

                config = {"configurable": {"thread_id": "1"}}
                checkpoint_tuple = checkpointer.get_tuple(config)
                if checkpoint_tuple:
                    print(checkpoint_tuple.checkpoint)
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = get_checkpoint_id(config)
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")

        with self._cursor() as conn:
            if checkpoint_id:
                query = text(
                    SELECT_SQL
                    + "WHERE c.thread_id = :thread_id "
                    + "AND c.checkpoint_ns = :checkpoint_ns "
                    + "AND c.checkpoint_id = :checkpoint_id"
                )
                result = conn.execute(
                    query,
                    {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": checkpoint_id,
                    },
                )
            else:
                query = text(
                    SELECT_SQL
                    + "WHERE c.thread_id = :thread_id "
                    + "AND c.checkpoint_ns = :checkpoint_ns "
                    + "ORDER BY c.checkpoint_id DESC LIMIT 1"
                )
                result = conn.execute(
                    query,
                    {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns},
                )

            row = self._result_fetchone_or_none(result)
            if row is None:
                return None

            # Load channel values from blobs
            channel_values = self._load_channel_values(
                conn,
                thread_id,
                checkpoint_ns,
                row[5],  # row[5] is checkpoint JSON
            )

            # Load pending writes
            pending_writes = self._load_pending_writes(
                conn,
                thread_id,
                checkpoint_ns,
                row[2],  # row[2] is checkpoint_id
            )

            return self._row_to_checkpoint_tuple(row, channel_values, pending_writes)

    def _load_channel_values(
        self,
        conn: Connection,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_data: Any,
    ) -> Dict[str, Any]:
        """Load channel values from the checkpoint_blobs table.

        Args:
            conn: Database connection.
            thread_id: The thread ID.
            checkpoint_ns: The checkpoint namespace.
            checkpoint_data: The checkpoint JSON data.

        Returns:
            Dictionary of channel names to deserialized values.
        """
        if isinstance(checkpoint_data, str):
            checkpoint_data = json.loads(checkpoint_data)

        channel_versions = checkpoint_data.get("channel_versions", {})
        if not channel_versions:
            return {}

        # Batch all channel/version lookups into a single query (avoids an N+1
        # round-trip per channel). Match the same OR-of-pairs binding pattern
        # used by prune/delete_for_runs for cross-backend portability.
        params: Dict[str, Any] = {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
        }
        conditions = []
        for idx, (channel, version) in enumerate(channel_versions.items()):
            params[f"channel_{idx}"] = channel
            params[f"version_{idx}"] = str(version)
            conditions.append(
                f"(channel = :channel_{idx} AND version = :version_{idx})"
            )

        query = text(
            "SELECT channel, `type`, `blob` FROM checkpoint_blobs "
            "WHERE thread_id = :thread_id "
            "AND checkpoint_ns = :checkpoint_ns "
            f"AND ({' OR '.join(conditions)})"
        )
        result = conn.execute(query, params)

        channel_values = {}
        for channel, type_str, blob in self._result_fetchall(result):
            if type_str == "empty":
                continue
            decoded_blob = self._decode_storage_blob(blob)
            if decoded_blob is not None:
                channel_values[channel] = self.serde.loads_typed(
                    (type_str, decoded_blob)
                )

        return channel_values

    def _load_pending_writes(
        self,
        conn: Connection,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        """Load pending writes from the checkpoint_writes table.

        Args:
            conn: Database connection.
            thread_id: The thread ID.
            checkpoint_ns: The checkpoint namespace.
            checkpoint_id: The checkpoint ID.

        Returns:
            List of pending writes as (task_id, channel, value) tuples.
        """
        query = text(
            "SELECT task_id, channel, `type`, `blob` FROM checkpoint_writes "
            "WHERE thread_id = :thread_id "
            "AND checkpoint_ns = :checkpoint_ns "
            "AND checkpoint_id = :checkpoint_id "
            "ORDER BY task_path, task_id, idx"
        )
        result = conn.execute(
            query,
            {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            },
        )

        writes = []
        for row in self._result_fetchall(result):
            task_id, channel, type_str, blob = row
            decoded_blob = self._decode_storage_blob(blob)
            if decoded_blob is not None:
                value = self.serde.loads_typed((type_str, decoded_blob))
                writes.append((task_id, channel, value))

        return writes

    def _row_to_checkpoint_tuple(
        self,
        row: Any,
        channel_values: Dict[str, Any],
        pending_writes: list[tuple[str, str, Any]],
    ) -> CheckpointTuple:
        """Convert a database row to a CheckpointTuple.

        Args:
            row: Database row containing checkpoint data.
            channel_values: Loaded channel values.
            pending_writes: Loaded pending writes.

        Returns:
            A CheckpointTuple instance.
        """
        (
            thread_id,
            checkpoint_ns,
            checkpoint_id,
            parent_checkpoint_id,
            type_str,
            checkpoint_data,
            metadata,
        ) = row

        # Parse checkpoint JSON
        if isinstance(checkpoint_data, str):
            checkpoint_data = json.loads(checkpoint_data)

        # Parse metadata JSON
        if isinstance(metadata, str):
            metadata = json.loads(metadata) if metadata else {}
        elif metadata is None:
            metadata = {}

        # Merge loaded channel values with inline values
        checkpoint_channel_values = checkpoint_data.get("channel_values", {})
        checkpoint_channel_values.update(channel_values)

        checkpoint: Checkpoint = {
            "v": checkpoint_data.get("v", 1),
            "id": checkpoint_data.get("id", checkpoint_id),
            "ts": checkpoint_data.get("ts", ""),
            "channel_values": checkpoint_channel_values,
            "channel_versions": checkpoint_data.get("channel_versions", {}),
            "versions_seen": checkpoint_data.get("versions_seen", {}),
            "pending_sends": checkpoint_data.get("pending_sends", []),  # type: ignore[typeddict-unknown-key]
            "updated_channels": checkpoint_data.get("updated_channels"),
        }

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint=checkpoint,
            metadata=cast(CheckpointMetadata, metadata),
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_checkpoint_id,
                    }
                }
                if parent_checkpoint_id
                else None
            ),
            pending_writes=pending_writes,
        )

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints from the database.

        This method retrieves a list of checkpoint tuples from the OceanBase database
        based on the provided config. The checkpoints are ordered by checkpoint ID
        in descending order (newest first).

        All matching tuples are loaded eagerly (so the database connection — and,
        for embedded backends, the global lock — is released before iteration),
        so peak memory scales with the result size. Pass ``limit`` when listing
        long-lived threads.

        Args:
            config: The config to use for listing the checkpoints.
            filter: Additional filtering criteria for metadata.
            before: If provided, only checkpoints before the specified checkpoint ID
                are returned.
            limit: The maximum number of checkpoints to return.

        Yields:
            An iterator of checkpoint tuples.

        Example:
            .. code-block:: python

                config = {"configurable": {"thread_id": "1"}}
                for checkpoint in checkpointer.list(config, limit=5):
                    print(checkpoint.checkpoint["id"])
        """
        where_clause, params = self._build_where_clause(config, filter, before)

        query = SELECT_SQL + where_clause + " ORDER BY c.checkpoint_id DESC"
        if limit is not None:
            query += f" LIMIT {int(limit)}"

        # Materialize all tuples while holding the connection (and, for embedded
        # backends, the lock), then yield outside the cursor block so a slow
        # consumer cannot hold the connection/lock open across iterations.
        items: list[CheckpointTuple] = []
        with self._cursor() as conn:
            result = conn.execute(text(query), params)
            rows = self._result_fetchall(result)

            for row in rows:
                thread_id = row[0]
                checkpoint_ns = row[1]
                checkpoint_id = row[2]
                checkpoint_data = row[5]

                channel_values = self._load_channel_values(
                    conn, thread_id, checkpoint_ns, checkpoint_data
                )
                pending_writes = self._load_pending_writes(
                    conn, thread_id, checkpoint_ns, checkpoint_id
                )

                items.append(
                    self._row_to_checkpoint_tuple(row, channel_values, pending_writes)
                )

        yield from items

    def _build_where_clause(
        self,
        config: Optional[RunnableConfig],
        filter: Optional[Dict[str, Any]],
        before: Optional[RunnableConfig],
    ) -> tuple[str, Dict[str, Any]]:
        """Build WHERE clause for list queries.

        Args:
            config: Configuration for filtering.
            filter: Additional metadata filters.
            before: Config specifying a checkpoint to list before.

        Returns:
            Tuple of (WHERE clause string, parameters dict).
        """
        conditions = []
        params: Dict[str, Any] = {}

        if config:
            thread_id = config["configurable"]["thread_id"]
            conditions.append("c.thread_id = :thread_id")
            params["thread_id"] = thread_id

            checkpoint_ns = config["configurable"].get("checkpoint_ns")
            if checkpoint_ns is not None:
                conditions.append("c.checkpoint_ns = :checkpoint_ns")
                params["checkpoint_ns"] = checkpoint_ns

            if checkpoint_id := get_checkpoint_id(config):
                conditions.append("c.checkpoint_id = :checkpoint_id")
                params["checkpoint_id"] = checkpoint_id

        if filter:
            for key, value in filter.items():
                param_name = f"filter_{key}"
                if isinstance(value, str):
                    conditions.append(
                        f"JSON_UNQUOTE(JSON_EXTRACT(c.metadata, '$.{key}')) = :{param_name}"
                    )
                else:
                    conditions.append(
                        f"JSON_EXTRACT(c.metadata, '$.{key}') = :{param_name}"
                    )
                params[param_name] = (
                    json.dumps(value)
                    if not isinstance(value, (str, int, float, bool))
                    else value
                )

        if before:
            before_checkpoint_id = get_checkpoint_id(before)
            if before_checkpoint_id:
                conditions.append("c.checkpoint_id < :before_checkpoint_id")
                params["before_checkpoint_id"] = before_checkpoint_id

        where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
        return where_clause, params

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Save a checkpoint to the database.

        This method saves a checkpoint to the OceanBase database. The checkpoint
        is associated with the provided config and its parent config (if any).

        Args:
            config: The config to associate with the checkpoint.
            checkpoint: The checkpoint to save.
            metadata: Additional metadata to save with the checkpoint.
            new_versions: New channel versions as of this write.

        Returns:
            Updated configuration after storing the checkpoint.

        Example:
            .. code-block:: python

                config = {"configurable": {"thread_id": "1", "checkpoint_ns": ""}}
                checkpoint = {...}  # Checkpoint data
                metadata = {"source": "input", "step": 1}
                new_config = checkpointer.put(config, checkpoint, metadata, {})
        """
        configurable = config["configurable"].copy()
        thread_id = configurable.pop("thread_id")
        checkpoint_ns = configurable.pop("checkpoint_ns", "")
        parent_checkpoint_id = configurable.pop("checkpoint_id", None)

        # Create a copy of checkpoint for storage
        checkpoint_copy = checkpoint.copy()
        checkpoint_copy["channel_values"] = checkpoint_copy["channel_values"].copy()

        # Separate blob values from inline values
        blob_values: Dict[str, Any] = {}
        for k, v in checkpoint["channel_values"].items():
            if v is not None and not isinstance(v, (str, int, float, bool)):
                blob_values[k] = checkpoint_copy["channel_values"].pop(k)

        next_config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

        with self._cursor() as conn:
            # Save blob values
            blob_versions = {k: v for k, v in new_versions.items() if k in blob_values}
            for channel, version in blob_versions.items():
                value = blob_values[channel]
                type_str, blob = self.serde.dumps_typed(value)
                conn.execute(
                    text(UPSERT_CHECKPOINT_BLOBS_SQL),
                    {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "channel": channel,
                        "version": str(version),
                        "type": type_str,
                        "blob": self._encode_storage_blob(blob),
                    },
                )

            # Prepare metadata for storage
            storage_metadata = self._prepare_metadata(config, metadata)

            # Save checkpoint
            conn.execute(
                text(
                    """
                    INSERT INTO checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                     `type`, checkpoint, metadata)
                    VALUES (:thread_id, :checkpoint_ns, :checkpoint_id,
                            :parent_checkpoint_id, :type, :checkpoint, :metadata)
                    ON DUPLICATE KEY UPDATE
                        checkpoint = VALUES(checkpoint),
                        metadata = VALUES(metadata)
                    """
                ),
                {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint["id"],
                    "parent_checkpoint_id": parent_checkpoint_id,
                    "type": "checkpoint",
                    "checkpoint": json.dumps(checkpoint_copy),
                    "metadata": json.dumps(storage_metadata),
                },
            )
            conn.commit()

        return next_config

    def _prepare_metadata(
        self, config: RunnableConfig, metadata: CheckpointMetadata
    ) -> Dict[str, Any]:
        """Prepare metadata for storage.

        Args:
            config: The configuration.
            metadata: The checkpoint metadata.

        Returns:
            Prepared metadata dictionary.
        """
        return dict(get_serializable_checkpoint_metadata(config, metadata))

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store intermediate writes linked to a checkpoint.

        This method saves intermediate writes associated with a checkpoint to
        the OceanBase database.

        Args:
            config: Configuration of the related checkpoint.
            writes: List of writes to store, each as a (channel, value) tuple.
            task_id: Identifier for the task creating the writes.
            task_path: Path of the task creating the writes.

        Example:
            .. code-block:: python

                config = {"configurable": {
                    "thread_id": "1",
                    "checkpoint_ns": "",
                    "checkpoint_id": "abc123"
                }}
                writes = [("messages", {"role": "user", "content": "Hello"})]
                checkpointer.put_writes(config, writes, task_id="task1")
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]

        with self._cursor() as conn:
            for idx, (channel, value) in enumerate(writes):
                type_str, blob = self.serde.dumps_typed(value)
                write_idx = WRITES_IDX_MAP.get(channel, idx)

                # Use INSERT IGNORE for special writes, UPSERT for others
                if channel in WRITES_IDX_MAP:
                    sql = """
                        INSERT INTO checkpoint_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id,
                         task_path, idx, channel, `type`, `blob`)
                        VALUES (:thread_id, :checkpoint_ns, :checkpoint_id,
                                :task_id, :task_path, :idx, :channel, :type, :blob)
                        ON DUPLICATE KEY UPDATE
                            channel = VALUES(channel),
                            `type` = VALUES(`type`),
                            `blob` = VALUES(`blob`)
                    """
                else:
                    sql = """
                        INSERT IGNORE INTO checkpoint_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id,
                         task_path, idx, channel, `type`, `blob`)
                        VALUES (:thread_id, :checkpoint_ns, :checkpoint_id,
                                :task_id, :task_path, :idx, :channel, :type, :blob)
                    """

                conn.execute(
                    text(sql),
                    {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": checkpoint_id,
                        "task_id": task_id,
                        "task_path": task_path,
                        "idx": write_idx,
                        "channel": channel,
                        "type": type_str,
                        "blob": self._encode_storage_blob(blob),
                    },
                )
            conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        """Delete all checkpoints and writes associated with a thread ID.

        Args:
            thread_id: The thread ID to delete.

        Example:
            .. code-block:: python

                checkpointer.delete_thread("my-thread")
        """
        with self._cursor() as conn:
            conn.execute(
                text("DELETE FROM checkpoints WHERE thread_id = :thread_id"),
                {"thread_id": thread_id},
            )
            conn.execute(
                text("DELETE FROM checkpoint_blobs WHERE thread_id = :thread_id"),
                {"thread_id": thread_id},
            )
            conn.execute(
                text("DELETE FROM checkpoint_writes WHERE thread_id = :thread_id"),
                {"thread_id": thread_id},
            )
            conn.commit()

    def copy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        """Copy all checkpoints and writes from one thread to another.

        Copies the complete parent chain (every ancestor checkpoint and its
        blobs and writes), preserving namespaces, ordering, metadata, channel
        values and pending writes. Only ``thread_id`` is rewritten. If the
        source thread has no checkpoints this is a no-op. Rows already present
        on the target are left untouched (``INSERT IGNORE``), so a repeated copy
        is idempotent.

        .. note::
            This is a maintenance operation. On remote (pooled) backends it runs
            without the embedded-only global lock, so it is not isolated against
            concurrent writes to the source thread. Run it when the source thread
            is not being actively written (the standard single-writer-per-thread
            assumption), as with the other SQL-backed LangGraph savers.

        Args:
            source_thread_id: The thread ID to copy from.
            target_thread_id: The thread ID to copy to.

        Example:
            .. code-block:: python

                checkpointer.copy_thread("thread-a", "thread-b")
        """
        params = {
            "source_thread_id": source_thread_id,
            "target_thread_id": target_thread_id,
        }
        with self._cursor() as conn:
            conn.execute(
                text(
                    """
                    INSERT IGNORE INTO checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                     `type`, checkpoint, metadata)
                    SELECT :target_thread_id, checkpoint_ns, checkpoint_id,
                           parent_checkpoint_id, `type`, checkpoint, metadata
                    FROM checkpoints
                    WHERE thread_id = :source_thread_id
                    """
                ),
                params,
            )
            conn.execute(
                text(
                    """
                    INSERT IGNORE INTO checkpoint_blobs
                    (thread_id, checkpoint_ns, channel, version, `type`, `blob`)
                    SELECT :target_thread_id, checkpoint_ns, channel, version,
                           `type`, `blob`
                    FROM checkpoint_blobs
                    WHERE thread_id = :source_thread_id
                    """
                ),
                params,
            )
            conn.execute(
                text(
                    """
                    INSERT IGNORE INTO checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path,
                     idx, channel, `type`, `blob`)
                    SELECT :target_thread_id, checkpoint_ns, checkpoint_id, task_id,
                           task_path, idx, channel, `type`, `blob`
                    FROM checkpoint_writes
                    WHERE thread_id = :source_thread_id
                    """
                ),
                params,
            )
            conn.commit()

    def delete_for_runs(self, run_ids: Sequence[str]) -> None:
        """Delete all checkpoints and writes associated with the given run IDs.

        ``run_id`` is stored inside each checkpoint's ``metadata`` JSON (it flows
        from ``config["metadata"]["run_id"]``). Checkpoints whose metadata
        ``run_id`` matches are deleted together with their pending writes,
        across all namespaces. An empty list or unknown run IDs are a no-op.

        Channel blobs are content-addressed by ``(thread_id, checkpoint_ns,
        channel, version)`` and shared across the checkpoints of a thread, so
        they are not removed here; reclaim them with :meth:`prune` or
        :meth:`delete_thread`.

        .. note::
            This is a maintenance operation. On remote (pooled) backends it runs
            without the embedded-only global lock, so it is not isolated against
            concurrent writes to the affected threads. Run it when those threads
            are not being actively written (the standard single-writer-per-thread
            assumption).

        Args:
            run_ids: The run IDs whose checkpoints should be deleted.

        Example:
            .. code-block:: python

                checkpointer.delete_for_runs(["run-1", "run-2"])
        """
        if not run_ids:
            return

        with self._cursor() as conn:
            params: Dict[str, Any] = {}
            placeholders = []
            for idx, run_id in enumerate(run_ids):
                key = f"run_id_{idx}"
                params[key] = run_id
                placeholders.append(f":{key}")
            run_id_filter = ", ".join(placeholders)

            # blobs/writes carry no run_id, so identify the checkpoints produced
            # by these runs once and cascade deletes off the matched keys.
            matched = self._result_fetchall(
                conn.execute(
                    text(
                        f"""
                        SELECT thread_id, checkpoint_ns, checkpoint_id
                        FROM checkpoints
                        WHERE JSON_UNQUOTE(JSON_EXTRACT(metadata, '$.run_id'))
                              IN ({run_id_filter})
                        """
                    ),
                    params,
                )
            )
            if not matched:
                return

            # Cascade off the matched keys with an OR-of-tuples predicate. A
            # run_id maps to only a handful of checkpoints (roughly one per
            # namespace), so this stays small; batch it if that ever changes.
            key_params: Dict[str, Any] = {}
            conditions = []
            for idx, (thread_id, checkpoint_ns, checkpoint_id) in enumerate(matched):
                key_params[f"thread_id_{idx}"] = thread_id
                key_params[f"checkpoint_ns_{idx}"] = checkpoint_ns
                key_params[f"checkpoint_id_{idx}"] = checkpoint_id
                conditions.append(
                    f"(thread_id = :thread_id_{idx} "
                    f"AND checkpoint_ns = :checkpoint_ns_{idx} "
                    f"AND checkpoint_id = :checkpoint_id_{idx})"
                )
            where_clause = " OR ".join(conditions)

            for table in ("checkpoint_writes", "checkpoints"):
                conn.execute(
                    text(f"DELETE FROM {table} WHERE {where_clause}"),
                    key_params,
                )
            conn.commit()

    def prune(
        self,
        thread_ids: Sequence[str],
        *,
        strategy: str = "keep_latest",
    ) -> None:
        """Prune checkpoints for the given threads.

        .. note::
            This is a maintenance operation. On remote (pooled) backends it runs
            without the embedded-only global lock, so its read-then-delete steps
            are not isolated against concurrent writes to the same threads. Run it
            when those threads are not being actively written (the standard
            single-writer-per-thread assumption); otherwise a checkpoint or blob
            committed mid-prune may be removed.
        """
        if not thread_ids:
            return

        if strategy == "delete":
            for thread_id in thread_ids:
                self.delete_thread(thread_id)
            return

        if strategy != "keep_latest":
            raise ValueError(f"Unsupported prune strategy: {strategy}")

        with self._cursor() as conn:
            for thread_id in thread_ids:
                keepers = self._result_fetchall(
                    conn.execute(
                        text(
                            """
                            SELECT checkpoint_ns, MAX(checkpoint_id) AS checkpoint_id
                            FROM checkpoints
                            WHERE thread_id = :thread_id
                            GROUP BY checkpoint_ns
                            """
                        ),
                        {"thread_id": thread_id},
                    )
                )
                if not keepers:
                    continue

                refs_by_ns: dict[str, set[tuple[str, str]]] = {}
                for checkpoint_ns, checkpoint_id in keepers:
                    checkpoint_row = self._result_fetchone_or_none(
                        conn.execute(
                            text(
                                """
                                SELECT checkpoint
                                FROM checkpoints
                                WHERE thread_id = :thread_id
                                  AND checkpoint_ns = :checkpoint_ns
                                  AND checkpoint_id = :checkpoint_id
                                """
                            ),
                            {
                                "thread_id": thread_id,
                                "checkpoint_ns": checkpoint_ns,
                                "checkpoint_id": checkpoint_id,
                            },
                        )
                    )
                    if checkpoint_row is None:
                        refs_by_ns[checkpoint_ns] = set()
                        continue

                    checkpoint_data = checkpoint_row[0]
                    if isinstance(checkpoint_data, str):
                        checkpoint_data = json.loads(checkpoint_data)
                    channel_versions = checkpoint_data.get("channel_versions", {})
                    refs_by_ns[checkpoint_ns] = {
                        (channel, str(version))
                        for channel, version in channel_versions.items()
                    }

                    conn.execute(
                        text(
                            """
                            UPDATE checkpoints
                            SET parent_checkpoint_id = NULL
                            WHERE thread_id = :thread_id
                              AND checkpoint_ns = :checkpoint_ns
                              AND checkpoint_id = :checkpoint_id
                            """
                        ),
                        {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": checkpoint_id,
                        },
                    )
                    conn.execute(
                        text(
                            """
                            DELETE FROM checkpoints
                            WHERE thread_id = :thread_id
                              AND checkpoint_ns = :checkpoint_ns
                              AND checkpoint_id <> :checkpoint_id
                            """
                        ),
                        {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": checkpoint_id,
                        },
                    )
                    conn.execute(
                        text(
                            """
                            DELETE FROM checkpoint_writes
                            WHERE thread_id = :thread_id
                              AND checkpoint_ns = :checkpoint_ns
                              AND checkpoint_id <> :checkpoint_id
                            """
                        ),
                        {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": checkpoint_id,
                        },
                    )

                for checkpoint_ns, refs in refs_by_ns.items():
                    if not refs:
                        conn.execute(
                            text(
                                """
                                DELETE FROM checkpoint_blobs
                                WHERE thread_id = :thread_id
                                  AND checkpoint_ns = :checkpoint_ns
                                """
                            ),
                            {
                                "thread_id": thread_id,
                                "checkpoint_ns": checkpoint_ns,
                            },
                        )
                        continue

                    params: dict[str, Any] = {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                    }
                    keep_conditions = []
                    for idx, (channel, version) in enumerate(sorted(refs)):
                        params[f"channel_{idx}"] = channel
                        params[f"version_{idx}"] = version
                        keep_conditions.append(
                            f"(channel = :channel_{idx} AND version = :version_{idx})"
                        )

                    conn.execute(
                        text(
                            f"""
                            DELETE FROM checkpoint_blobs
                            WHERE thread_id = :thread_id
                              AND checkpoint_ns = :checkpoint_ns
                              AND NOT ({" OR ".join(keep_conditions)})
                            """
                        ),
                        params,
                    )

            conn.commit()

    def get_next_version(self, current: str | None, channel: None) -> str:
        """Generate the next version ID for a channel.

        This uses a string format that is both unique and monotonically increasing.

        Args:
            current: The current version identifier.
            channel: Unused, kept for interface compatibility.

        Returns:
            The next version identifier.
        """
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])

        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"


__all__ = ["OceanBaseCheckpointSaver"]
