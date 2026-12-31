# mypy: disable-error-code="import-untyped,typeddict-unknown-key,arg-type,no-untyped-def,misc"
"""Integration tests for OceanBaseCheckpointSaver.

These tests verify that OceanBaseCheckpointSaver correctly implements
the BaseCheckpointSaver interface for LangGraph persistence.

They run against embedded SeekDB when the native runtime is available.
"""

import os
import uuid
from typing import Annotated, TypedDict

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from langchain_oceanbase import OceanBaseCheckpointSaver
from tests.integration_tests._backend_utils import server_connection_args_from_env

# ==============================================================================
# Test Fixtures
# ==============================================================================


def _embedded_seekdb_runtime_available() -> bool:
    try:
        import pylibseekdb  # noqa: F401
    except ImportError:
        return False
    try:
        import pyseekdb  # noqa: F401
    except ImportError:
        return False
    return True


def _ci_db_type() -> str:
    """Return the live database type provisioned by the CI matrix."""
    return os.getenv("OB_CI_DB_TYPE", "").strip().lower()


def _ci_mysql_server_available() -> bool:
    """Return True when CI provisioned a live MySQL server for tests."""
    return _ci_db_type() == "mysql"


def _mysql_connection_args_from_env() -> dict[str, str]:
    """Build MySQL server connection arguments from the shared CI contract."""
    return {
        "host": os.getenv("OB_HOST", "127.0.0.1"),
        "port": os.getenv("OB_PORT", "3306"),
        "user": os.getenv("OB_USER", "root"),
        "password": os.getenv("OB_PASSWORD", ""),
        "db_name": os.getenv("OB_DB", "test"),
    }


def create_checkpointer(
    *,
    path: str | None = None,
    connection_args: dict[str, str] | None = None,
) -> OceanBaseCheckpointSaver:
    """Create a checkpointer backed by the selected test backend."""
    kwargs = {}
    if path is not None:
        kwargs["path"] = path
    return OceanBaseCheckpointSaver(
        connection_args=connection_args or {"db_name": "test"},
        **kwargs,
    )


@pytest.fixture(scope="session")
def seekdb_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Session-scoped embedded SeekDB path.

    The embedded engine is a process-wide singleton — deleting its data
    directory while it is still open causes segfaults (oceanbase/seekdb#870).
    """
    if _ci_mysql_server_available():
        pytest.skip("Embedded SeekDB path fixture is not used in the mysql CI matrix.")
    if not _embedded_seekdb_runtime_available():
        pytest.skip(
            "embedded SeekDB requires pylibseekdb (e.g. pip install 'pyseekdb>=1.2' "
            "or pip install 'pyobvector[pyseekdb]')"
        )
    root = tmp_path_factory.mktemp("checkpoint_seekdb")
    return str(root / "seekdb_data")


@pytest.fixture
def checkpointer_factory(request: pytest.FixtureRequest):
    """Create a new saver instance against the configured backend."""
    if _ci_mysql_server_available():
        return lambda: create_checkpointer(
            connection_args=_mysql_connection_args_from_env()
        )

    if _ci_db_type() in {"seekdb", "oceanbase"}:
        return lambda: create_checkpointer(
            connection_args=server_connection_args_from_env()
        )

    seekdb_path = request.getfixturevalue("seekdb_path")
    return lambda: create_checkpointer(path=seekdb_path)


@pytest.fixture
def checkpointer(checkpointer_factory):
    """Create a checkpointer for testing."""
    saver = checkpointer_factory()
    saver.setup()
    return saver


@pytest.fixture
def unique_thread_id():
    """Generate a unique thread ID for each test."""
    return f"test-thread-{uuid.uuid4()}"


# ==============================================================================
# Basic Functionality Tests
# ==============================================================================


class TestOceanBaseCheckpointSaverSetup:
    """Tests for checkpointer setup and initialization."""

    def test_setup_creates_tables(self, checkpointer_factory):
        """Test that setup() creates required tables."""
        saver = checkpointer_factory()

        # Setup should not raise
        saver.setup()

        # Verify tables exist by running setup again (should be idempotent)
        saver.setup()

    @pytest.mark.skip(
        reason="Default connection args target a standalone OceanBase server, not embedded SeekDB."
    )
    def test_default_connection_args(self):
        """Test that default connection args are used when none provided.

        This test requires a local OceanBase instance at localhost:2881.
        It verifies that OceanBaseCheckpointSaver can be instantiated
        without explicitly providing connection_args.
        """
        saver = OceanBaseCheckpointSaver()
        assert saver.connection_args is not None
        assert "host" in saver.connection_args


class TestOceanBaseCheckpointSaverPutGet:
    """Tests for put and get operations."""

    def test_put_and_get_checkpoint(self, checkpointer, unique_thread_id):
        """Test basic put and get operations."""
        config = {
            "configurable": {
                "thread_id": unique_thread_id,
                "checkpoint_ns": "",
            }
        }

        # Create a checkpoint
        checkpoint: Checkpoint = {
            "v": 1,
            "id": str(uuid.uuid4()),
            "ts": "2024-01-01T00:00:00+00:00",
            "channel_values": {"messages": ["Hello"]},
            "channel_versions": {"messages": "1"},
            "versions_seen": {},
            "pending_sends": [],
            "updated_channels": None,
        }

        metadata: CheckpointMetadata = {
            "source": "input",
            "step": 0,
        }

        # Put the checkpoint
        new_config = checkpointer.put(config, checkpoint, metadata, {"messages": "1"})

        # Verify returned config
        assert "checkpoint_id" in new_config["configurable"]
        assert new_config["configurable"]["thread_id"] == unique_thread_id

        # Get the checkpoint
        result = checkpointer.get_tuple(new_config)

        assert result is not None
        assert result.checkpoint["id"] == checkpoint["id"]
        assert result.metadata["source"] == "input"

        # Cleanup
        checkpointer.delete_thread(unique_thread_id)

    def test_get_nonexistent_checkpoint(self, checkpointer):
        """Test getting a checkpoint that doesn't exist."""
        config = {
            "configurable": {
                "thread_id": f"nonexistent-{uuid.uuid4()}",
                "checkpoint_ns": "",
            }
        }

        result = checkpointer.get_tuple(config)
        assert result is None

    def test_put_with_complex_values(self, checkpointer, unique_thread_id):
        """Test putting checkpoints with complex nested values."""
        config = {
            "configurable": {
                "thread_id": unique_thread_id,
                "checkpoint_ns": "",
            }
        }

        # Complex nested data
        complex_data = {
            "list": [1, 2, {"nested": True}],
            "dict": {"key": "value", "number": 42},
        }

        checkpoint: Checkpoint = {
            "v": 1,
            "id": str(uuid.uuid4()),
            "ts": "2024-01-01T00:00:00+00:00",
            "channel_values": {"data": complex_data},
            "channel_versions": {"data": "1"},
            "versions_seen": {},
            "pending_sends": [],
            "updated_channels": None,
        }

        metadata: CheckpointMetadata = {
            "source": "loop",
            "step": 1,
        }

        new_config = checkpointer.put(config, checkpoint, metadata, {"data": "1"})
        result = checkpointer.get_tuple(new_config)

        assert result is not None
        assert result.checkpoint["channel_values"]["data"] == complex_data

        # Cleanup
        checkpointer.delete_thread(unique_thread_id)


class TestOceanBaseCheckpointSaverList:
    """Tests for listing checkpoints."""

    def test_list_checkpoints(self, checkpointer, unique_thread_id):
        """Test listing multiple checkpoints."""
        # Base config without checkpoint_id for listing
        base_config = {
            "configurable": {
                "thread_id": unique_thread_id,
                "checkpoint_ns": "",
            }
        }

        config = base_config.copy()
        config["configurable"] = base_config["configurable"].copy()

        # Create multiple checkpoints
        for i in range(3):
            checkpoint: Checkpoint = {
                "v": 1,
                "id": f"checkpoint-{i}",
                "ts": f"2024-01-0{i + 1}T00:00:00+00:00",
                "channel_values": {"count": i},
                "channel_versions": {"count": str(i)},
                "versions_seen": {},
                "pending_sends": [],
                "updated_channels": None,
            }

            metadata: CheckpointMetadata = {
                "source": "loop",
                "step": i,
            }

            config = checkpointer.put(config, checkpoint, metadata, {"count": str(i)})

        # List checkpoints - use base_config without checkpoint_id to get all
        checkpoints = list(checkpointer.list(base_config, limit=10))

        assert len(checkpoints) >= 3

        # Verify ordering (newest first)
        steps = [cp.metadata.get("step", -1) for cp in checkpoints[:3]]
        assert steps == sorted(steps, reverse=True)

        # Cleanup
        checkpointer.delete_thread(unique_thread_id)

    def test_list_with_limit(self, checkpointer, unique_thread_id):
        """Test listing checkpoints with a limit."""
        # Base config without checkpoint_id for listing
        base_config = {
            "configurable": {
                "thread_id": unique_thread_id,
                "checkpoint_ns": "",
            }
        }

        config = base_config.copy()
        config["configurable"] = base_config["configurable"].copy()

        # Create 5 checkpoints
        for i in range(5):
            checkpoint: Checkpoint = {
                "v": 1,
                "id": f"cp-{i}",
                "ts": f"2024-01-0{i + 1}T00:00:00+00:00",
                "channel_values": {},
                "channel_versions": {},
                "versions_seen": {},
                "pending_sends": [],
                "updated_channels": None,
            }

            metadata: CheckpointMetadata = {"source": "loop", "step": i}
            config = checkpointer.put(config, checkpoint, metadata, {})

        # List with limit - use base_config without checkpoint_id
        checkpoints = list(checkpointer.list(base_config, limit=2))
        assert len(checkpoints) == 2

        # Cleanup
        checkpointer.delete_thread(unique_thread_id)


class TestOceanBaseCheckpointSaverPutWrites:
    """Tests for put_writes functionality."""

    def test_put_writes(self, checkpointer, unique_thread_id):
        """Test storing intermediate writes."""
        # First create a checkpoint
        config = {
            "configurable": {
                "thread_id": unique_thread_id,
                "checkpoint_ns": "",
            }
        }

        checkpoint: Checkpoint = {
            "v": 1,
            "id": "main-checkpoint",
            "ts": "2024-01-01T00:00:00+00:00",
            "channel_values": {},
            "channel_versions": {},
            "versions_seen": {},
            "pending_sends": [],
            "updated_channels": None,
        }

        metadata: CheckpointMetadata = {"source": "input", "step": 0}
        new_config = checkpointer.put(config, checkpoint, metadata, {})

        # Add writes
        writes = [
            ("messages", {"role": "user", "content": "Hello"}),
            ("messages", {"role": "assistant", "content": "Hi there!"}),
        ]

        checkpointer.put_writes(new_config, writes, task_id="task-1")

        # Retrieve and verify writes are attached
        result = checkpointer.get_tuple(new_config)
        assert result is not None
        assert len(result.pending_writes) >= 2

        # Cleanup
        checkpointer.delete_thread(unique_thread_id)


class TestOceanBaseCheckpointSaverDelete:
    """Tests for delete functionality."""

    def test_delete_thread(self, checkpointer, unique_thread_id):
        """Test deleting all data for a thread."""
        config = {
            "configurable": {
                "thread_id": unique_thread_id,
                "checkpoint_ns": "",
            }
        }

        # Create a checkpoint
        checkpoint: Checkpoint = {
            "v": 1,
            "id": "to-delete",
            "ts": "2024-01-01T00:00:00+00:00",
            "channel_values": {"key": "value"},
            "channel_versions": {"key": "1"},
            "versions_seen": {},
            "pending_sends": [],
            "updated_channels": None,
        }

        metadata: CheckpointMetadata = {"source": "input", "step": 0}
        new_config = checkpointer.put(config, checkpoint, metadata, {"key": "1"})

        # Verify it exists
        result = checkpointer.get_tuple(new_config)
        assert result is not None

        # Delete
        checkpointer.delete_thread(unique_thread_id)

        # Verify it's gone
        result = checkpointer.get_tuple(new_config)
        assert result is None


class TestOceanBaseCheckpointSaverVersioning:
    """Tests for version generation."""

    def test_get_next_version(self, checkpointer):
        """Test version ID generation."""
        # First version
        v1 = checkpointer.get_next_version(None, None)
        # Version format is "{next_v:032}.{next_h:016}", so v1 starts with padded "1"
        assert "1" in v1.split(".")[0]  # First part contains "1"
        assert int(v1.split(".")[0]) == 1  # First part equals 1

        # Next version
        v2 = checkpointer.get_next_version(v1, None)
        assert int(v2.split(".")[0]) == 2  # Second version equals 2

        # Versions should be monotonically increasing
        assert v2 > v1


# ==============================================================================
# LangGraph Integration Tests
# ==============================================================================


class ConversationState(TypedDict):
    """State for the test graph."""

    messages: Annotated[list[BaseMessage], add_messages]


def echo_node(state: ConversationState) -> dict:
    """Simple echo node for testing."""
    last_msg = state["messages"][-1].content
    return {"messages": [AIMessage(content=f"Echo: {last_msg}")]}


class TestLangGraphIntegration:
    """Tests for LangGraph integration."""

    def test_langgraph_with_checkpointer(self, checkpointer, unique_thread_id):
        """Test using checkpointer with a LangGraph graph."""
        # Build graph
        builder = StateGraph(ConversationState)
        builder.add_node("echo", echo_node)
        builder.add_edge(START, "echo")
        builder.add_edge("echo", END)

        graph = builder.compile(checkpointer=checkpointer)

        # Run conversation
        config = {"configurable": {"thread_id": unique_thread_id}}

        result1 = graph.invoke(
            {"messages": [HumanMessage(content="Hello")]},
            config,
        )
        assert "Echo: Hello" in result1["messages"][-1].content

        result2 = graph.invoke(
            {"messages": [HumanMessage(content="World")]},
            config,
        )
        assert "Echo: World" in result2["messages"][-1].content

        # Check state persistence
        state = graph.get_state(config)
        assert state.values is not None
        assert len(state.values.get("messages", [])) >= 4  # 2 human + 2 AI

        # Cleanup
        checkpointer.delete_thread(unique_thread_id)

    def test_state_recovery_after_restart(self, unique_thread_id, checkpointer_factory):
        """Test that state can be recovered after creating a new checkpointer."""
        # First session
        checkpointer1 = checkpointer_factory()
        checkpointer1.setup()

        builder = StateGraph(ConversationState)
        builder.add_node("echo", echo_node)
        builder.add_edge(START, "echo")
        builder.add_edge("echo", END)

        graph1 = builder.compile(checkpointer=checkpointer1)
        config = {"configurable": {"thread_id": unique_thread_id}}

        graph1.invoke(
            {"messages": [HumanMessage(content="Remember this")]},
            config,
        )

        # Second session (simulating restart)
        checkpointer2 = checkpointer_factory()
        checkpointer2.setup()

        graph2 = builder.compile(checkpointer=checkpointer2)

        # Recover state
        state = graph2.get_state(config)
        assert state.values is not None

        messages = state.values.get("messages", [])
        assert len(messages) >= 2
        assert any("Remember this" in str(m.content) for m in messages)

        # Cleanup
        checkpointer2.delete_thread(unique_thread_id)


@pytest.mark.parametrize("scope", ["thread_id", "checkpoint_ns"])
def test_case_and_accent_isolation(checkpointer, unique_thread_id, scope):
    """Identical checkpoint, blob and pending-write keys can coexist per user."""
    names = ("alice", "ALICE", "alicé", "Alicé")
    configs = {}
    threads = set()
    try:
        for name in names:
            keys = {"thread_id": unique_thread_id, "checkpoint_ns": ""}
            keys[scope] = f"{unique_thread_id}-{name}"
            threads.add(keys["thread_id"])
            config = {"configurable": keys}
            assert checkpointer.get_tuple(config) is None
            assert list(checkpointer.list(config)) == []
            data = {
                "id": "same",
                "v": 1,
                "ts": "2024-01-01T00:00:00+00:00",
                "channel_values": {"messages": [name], "MESSAGES": ["control"]},
                "channel_versions": {"messages": "1", "MESSAGES": "1"},
                "versions_seen": {},
            }
            saved = checkpointer.put(config, data, {}, data["channel_versions"])
            checkpointer.put_writes(saved, [("reply", name)], "same-task")
            configs[name] = saved

        if scope == "thread_id":
            removed = configs.pop("ALICE")
            checkpointer.delete_thread(removed["configurable"]["thread_id"])
            assert checkpointer.get_tuple(removed) is None

        for name, saved in configs.items():
            result = checkpointer.get_tuple(saved)
            assert result is not None
            assert result.checkpoint["channel_values"] == {
                "messages": [name],
                "MESSAGES": ["control"],
            }
            assert result.pending_writes == [("same-task", "reply", name)]
            assert [r.config for r in checkpointer.list(saved)] == [saved]
    finally:
        for thread_id in threads:
            checkpointer.delete_thread(thread_id)
