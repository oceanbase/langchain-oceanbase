from __future__ import annotations

import time
from datetime import timedelta
from types import MappingProxyType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import MetaData, create_engine
from sqlalchemy.dialects import mysql
from sqlalchemy.exc import ResourceClosedError
from sqlalchemy.pool import StaticPool
from sqlalchemy.schema import CreateTable

from langchain_oceanbase.store import OceanBaseStore


class DummyEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if "python" in lowered else 0.0,
            1.0 if "java" in lowered else 0.0,
            1.0 if "python" not in lowered and "java" not in lowered else 0.0,
        ]


class AsyncOnlyEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("sync embed_documents called")

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("sync embed_query called")

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return [1.0]


@pytest.fixture
def store() -> OceanBaseStore:
    fake_client = SimpleNamespace(
        engine=create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        ),
        metadata_obj=MetaData(),
    )
    with patch("langchain_oceanbase.store.ObVecClient", return_value=fake_client):
        instance = OceanBaseStore(
            connection_args={
                "host": "localhost",
                "port": "2881",
                "user": "root",
                "password": "",
                "db_name": "test",
            },
            index={"dims": 3, "embed": DummyEmbeddings(), "fields": ["text"]},
            ttl_config={"refresh_on_read": True},
        )
        instance.setup()
        return instance


def test_put_and_get_round_trip(store: OceanBaseStore) -> None:
    store.put(("users", "123"), "prefs", {"theme": "dark", "age": 12})

    item = store.get(("users", "123"), "prefs")

    assert item is not None
    assert item.namespace == ("users", "123")
    assert item.key == "prefs"
    assert item.value == {"theme": "dark", "age": 12}


@pytest.mark.asyncio
async def test_put_accepts_read_only_mappings(store: OceanBaseStore) -> None:
    value = MappingProxyType({"text": "python"})
    store.put(("docs",), "one", value)
    await store.aput(("docs",), "two", value)
    assert [r.value for r in store.search(("docs",), query="python")] == [value, value]


def test_search_honors_filters_and_comparison_operators(store: OceanBaseStore) -> None:
    store.put(("docs", "team-a"), "one", {"text": "python guide", "age": 12})
    store.put(("docs", "team-a"), "two", {"text": "java guide", "age": 8})
    store.put(("docs", "team-b"), "three", {"text": "python tips", "age": 20})
    store.put(("docs", "team-c"), "four", {"text": "python misc"})

    results = store.search(
        ("docs",),
        filter={"age": {"$gte": 10}},
        limit=10,
    )

    assert [result.key for result in results] == ["one", "three"]


def test_search_treats_namespace_prefix_metacharacters_as_literals(
    store: OceanBaseStore,
) -> None:
    store.put(("team_%", "alpha"), "literal-percent", {"text": "python literal"})
    store.put(("teamX", "alpha"), "wildcard-candidate", {"text": "python wildcard"})
    store.put(("team__", "beta"), "literal-underscore", {"text": "python underscore"})
    store.put(("teamZZ", "beta"), "underscore-candidate", {"text": "python wildcard"})

    percent_results = store.search(("team_%",), limit=10)
    underscore_results = store.search(("team__",), limit=10)

    assert [result.key for result in percent_results] == ["literal-percent"]
    assert [result.key for result in underscore_results] == ["literal-underscore"]


def test_mysql_binary_namespace_matching(store: OceanBaseStore) -> None:
    dialect = mysql.dialect()
    ddl = str(CreateTable(store._items_table).compile(dialect=dialect))
    expected = "namespace_path VARCHAR(512) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin"
    assert expected in ddl

    conn = MagicMock(dialect=dialect)
    store._fetch_candidate_rows(conn, ("alice",))
    stmt = conn.execute.call_args.args[0]
    sql = str(stmt.compile(dialect=dialect))
    assert "namespace_path COLLATE utf8mb4_bin" in sql


@pytest.mark.asyncio
async def test_prefix_isolation_precedes_ranking_pagination_and_ttl(
    store: OceanBaseStore,
) -> None:
    # SQLite's LIKE also folds ASCII case, even on a binary-collated column.
    start = store._now()
    with patch.object(store, "_now", return_value=start):
        store.put(("users", "ALICE", "docs"), "one", {"text": "python"}, ttl=5)
        store.put(("users", "alice", "docs"), "one", {"text": "java"}, ttl=5)

    prefix = ("users", "alice")
    with patch.object(store, "_now", return_value=start + timedelta(minutes=3)):
        assert store.search(prefix, offset=1) == []
        results = await store.asearch(prefix, query="python", limit=1, refresh_ttl=True)
        assert [result.namespace for result in results] == [(*prefix, "docs")]

    with patch.object(store, "_now", return_value=start + timedelta(minutes=6)):
        assert store.get(("users", "ALICE", "docs"), "one") is None
        assert store.get((*prefix, "docs"), "one") is not None


def test_semantic_search_ranks_indexed_items_and_fills_with_scoreless_items(
    store: OceanBaseStore,
) -> None:
    store.put(("memories",), "python", {"text": "python patterns"})
    store.put(("memories",), "scoreless", {"text": "python hidden"}, index=False)
    store.put(("memories",), "java", {"text": "java patterns"})

    results = store.search(("memories",), query="python", limit=2)

    assert [result.key for result in results] == ["python", "java"]
    assert results[0].score is not None

    mixed = store.search(("memories",), query="python", limit=3)
    assert [result.key for result in mixed] == ["python", "java", "scoreless"]
    assert mixed[2].score is None


def test_semantic_search_offset_advances_into_scoreless_items(
    store: OceanBaseStore,
) -> None:
    store.put(("memories",), "python", {"text": "python patterns"})
    store.put(("memories",), "java", {"text": "java patterns"})
    store.put(("memories",), "scoreless-a", {"text": "other a"}, index=False)
    store.put(("memories",), "scoreless-b", {"text": "other b"}, index=False)

    page = store.search(("memories",), query="python", limit=1, offset=3)

    assert [result.key for result in page] == ["scoreless-b"]


def test_list_namespaces_supports_prefix_suffix_and_depth(store: OceanBaseStore) -> None:
    store.put(("users", "1", "prefs"), "a", {"text": "python"})
    store.put(("users", "1", "docs"), "b", {"text": "java"})
    store.put(("users", "2", "prefs"), "c", {"text": "python"})
    store.put(("teams", "alpha"), "d", {"text": "python"})

    by_prefix = store.list_namespaces(prefix=("users", "*"), max_depth=2)
    by_suffix = store.list_namespaces(suffix=("prefs",))

    assert by_prefix == [("users", "1"), ("users", "2")]
    assert by_suffix == [("users", "1", "prefs"), ("users", "2", "prefs")]


def test_store_treats_empty_closed_results_as_missing_rows(store: OceanBaseStore) -> None:
    mock_result = SimpleNamespace(
        fetchone=lambda: (_ for _ in ()).throw(
            ResourceClosedError(
                "This result object does not return rows. It has been closed automatically."
            )
        ),
        fetchall=lambda: (_ for _ in ()).throw(
            ResourceClosedError(
                "This result object does not return rows. It has been closed automatically."
            )
        ),
    )
    mock_conn = MagicMock()
    mock_conn.execute.return_value = mock_result

    assert store._fetch_row_by_item_id(mock_conn, "missing") is None
    assert store._fetch_candidate_rows(mock_conn, None) == []


def test_ttl_expires_items_and_refreshes_on_read(store: OceanBaseStore) -> None:
    store.put(("ttl",), "ephemeral", {"text": "ttl marker"}, ttl=0.01)

    time.sleep(0.25)
    assert store.get(("ttl",), "ephemeral", refresh_ttl=True) is not None

    time.sleep(0.45)
    assert store.get(("ttl",), "ephemeral", refresh_ttl=False) is not None

    time.sleep(0.25)
    assert store.get(("ttl",), "ephemeral", refresh_ttl=False) is None


@pytest.mark.asyncio
async def test_async_store_methods_round_trip(store: OceanBaseStore) -> None:
    await store.aput(("async",), "doc", {"text": "python async"})

    item = await store.aget(("async",), "doc")
    results = await store.asearch(("async",), query="python", limit=1)

    assert item is not None
    assert item.key == "doc"
    assert [result.key for result in results] == ["doc"]


@pytest.mark.asyncio
async def test_async_store_methods_use_async_embeddings() -> None:
    fake_client = SimpleNamespace(
        engine=create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        ),
        metadata_obj=MetaData(),
    )
    with patch("langchain_oceanbase.store.ObVecClient", return_value=fake_client):
        store = OceanBaseStore(
            connection_args={
                "host": "localhost",
                "port": "2881",
                "user": "root",
                "password": "",
                "db_name": "test",
            },
            index={"dims": 1, "embed": AsyncOnlyEmbeddings(), "fields": ["text"]},
        )
        store.setup()

        await store.aput(("async",), "doc", {"text": "python async"})
        results = await store.asearch(("async",), query="python", limit=1)

    assert [result.key for result in results] == ["doc"]
