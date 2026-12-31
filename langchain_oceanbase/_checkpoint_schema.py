"""Schema checks shared by the current and legacy checkpoint savers."""

from sqlalchemy.engine import Connection


def ensure_binary_collation(
    conn: Connection,
    table_name: str,
    columns: tuple[str, ...],
    *,
    migrate: bool = False,
) -> None:
    """Require case- and accent-sensitive keys, including for upsert conflicts.

    CREATE TABLE IF NOT EXISTS leaves old columns unchanged. Inspect the actual
    columns (not the table default or a recorded migration number) so a retry
    after a partially committed DDL upgrade only touches remaining tables.
    """
    table = conn.dialect.identifier_preparer.quote_identifier(table_name)

    def verified() -> bool:
        rows = conn.exec_driver_sql(f"SHOW FULL COLUMNS FROM {table}").fetchall()
        collations = {row[0]: row[2] for row in rows if row[2] is not None}
        if all(collations.get(name) == "utf8mb4_bin" for name in columns):
            return True
        # CONVERT affects every text column. Do not rewrite a custom schema
        # with missing keys or additional application-owned text columns.
        if set(collations) != set(columns):
            raise RuntimeError(
                f"Unexpected text columns in {table}. Migrate the checkpoint "
                "columns to utf8mb4_bin manually before use."
            )
        return False

    if verified():
        return
    if migrate:
        conn.exec_driver_sql(
            f"ALTER TABLE {table} CONVERT TO CHARACTER SET utf8mb4 COLLATE utf8mb4_bin"
        )
        if verified():
            return
    raise RuntimeError(
        f"Unsafe checkpoint schema for {table}. Run setup() with ALTER privileges "
        "or migrate the checkpoint tables to utf8mb4_bin before use."
    )
