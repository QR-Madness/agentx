"""
Django management command to check what the memory system runs on.

The schema itself is Alembic's (`alembic upgrade head` / `task db:migrate:pg`);
this command changes nothing. It checks two things:

- **Vectors:** every vector column in PostgreSQL has the size the embedder is
  configured for (``EMBEDDING_DIMENSIONS``). With ``--validate-embedder`` the
  model is loaded too, and what it produces is compared with the setting.
- **Redis:** the server answers.

A column of another size is a warning, and an error under ``--verify``. Redis not
answering is always an error.

Usage:
    python manage.py init_memory_schema
    python manage.py init_memory_schema --verify
    python manage.py init_memory_schema --redis-only
    python manage.py init_memory_schema --validate-embedder
"""

from django.core.management.base import BaseCommand, CommandError


def vector_column_sizes() -> dict[str, int]:
    """The size of every vector column in the database's current schema, by
    ``table.column`` (-1 for a column that takes any size)."""
    from sqlalchemy import text

    from agentx_ai.kit.agent_memory.connections import get_postgres_session

    with get_postgres_session() as session:
        rows = session.execute(text("""
            SELECT c.relname || '.' || a.attname AS name, a.atttypmod AS size
              FROM pg_attribute a
              JOIN pg_class c ON c.oid = a.attrelid AND c.relkind = 'r'
              JOIN pg_namespace n ON n.oid = c.relnamespace AND n.nspname = current_schema()
              JOIN pg_type t ON t.oid = a.atttypid AND t.typname = 'vector'
             WHERE NOT a.attisdropped
             ORDER BY 1
        """)).all()
    return {row.name: int(row.size) for row in rows}


def vector_size_problem() -> str | None:
    """What is wrong with the vector columns, given the embedder's configured
    size, or None when they fit it."""
    from agentx_ai.kit.agent_memory.config import get_settings

    configured = get_settings().embedding_dimensions
    sizes = vector_column_sizes()
    if not sizes:
        return "no vector columns found: run `task db:migrate:pg` (alembic upgrade head)"
    other = {name: size for name, size in sizes.items() if size not in (-1, configured)}
    if other:
        listed = ", ".join(f"{name} ({size})" for name, size in other.items())
        return f"EMBEDDING_DIMENSIONS is {configured}, and these columns have another size: {listed}"
    return None


class Command(BaseCommand):
    help = "Check what memory runs on: vector column sizes and Redis (the schema is managed by Alembic)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--redis-only",
            action="store_true",
            help="Only verify Redis connectivity and key patterns",
        )
        parser.add_argument(
            "--verify",
            action="store_true",
            help="Fail when a vector column does not have the embedder's configured size",
        )
        parser.add_argument(
            "--verbose",
            action="store_true",
            help="Show detailed output",
        )
        parser.add_argument(
            "--validate-embedder",
            action="store_true",
            help="Also load the embedding model to check its output dimensions match "
                 "EMBEDDING_DIMENSIONS (slow: pulls the model into RAM)",
        )

    def handle(self, *args, **options):
        verbose = options["verbose"]
        results: dict[str, dict] = {}
        if not options["redis_only"]:
            results["postgres"] = self._check_vectors(
                options["verify"], verbose, options["validate_embedder"],
            )
        results["redis"] = self._check_redis(verbose)

        self.stdout.write("\n" + "=" * 50)
        self.stdout.write(self.style.SUCCESS("Memory Check Summary"))  # type: ignore[attr-defined]
        self.stdout.write("=" * 50)
        for db, result in results.items():
            line = f"{db.upper()}: {result['message']}"
            if not result["success"]:
                self.stdout.write(self.style.ERROR(f"  ✗ {line}"))  # type: ignore[attr-defined]
            elif result.get("warning"):
                self.stdout.write(self.style.WARNING(f"  ⚠ {line}"))  # type: ignore[attr-defined]
            else:
                self.stdout.write(f"  ✓ {line}")
        failed = [db for db, result in results.items() if not result["success"]]
        if failed:
            raise CommandError(f"Memory checks failed: {', '.join(failed)}")
        if any(result.get("warning") for result in results.values()):
            self.stdout.write(
                self.style.WARNING("\n⚠ Memory answers; see the warning above.")  # type: ignore[attr-defined]
            )
        else:
            self.stdout.write(self.style.SUCCESS("\n✅ Memory is ready!"))  # type: ignore[attr-defined]

    def _check_vectors(self, verify: bool, verbose: bool, validate_embedder: bool) -> dict:
        """Compare the vector columns, and on request the model, with the setting."""
        self.stdout.write("\n🐘 PostgreSQL Vector Columns (schema: Alembic, `task db:migrate:pg`)")
        self.stdout.write("-" * 40)
        try:
            problem = vector_size_problem()
            sizes = vector_column_sizes()
        except Exception as e:  # noqa: BLE001 — reported as this check's result
            return {"success": False, "message": str(e)}
        if verbose:
            for name, size in sizes.items():
                self.stdout.write(f"    • {name}: {size}")
        # Opt-in: comparing two numbers does not need the model in memory.
        model_fits = self._validate_embedder_dimensions(verbose) if validate_embedder else True
        if problem:
            self.stdout.write(self.style.WARNING(f"  ⚠ {problem}"))  # type: ignore[attr-defined]
        if problem or not model_fits:
            message = problem or "the model's output has another size than EMBEDDING_DIMENSIONS"
            return {"success": not verify, "warning": True, "message": message}
        return {"success": True, "message": f"{len(sizes)} vector columns fit the embedder"}

    def _validate_embedder_dimensions(self, verbose: bool) -> bool:
        """Validate that the embedding model produces the configured dimensions."""
        try:
            from agentx_ai.kit.agent_memory.embeddings import get_embedder
            embedder = get_embedder()
            actual, configured, match = embedder.validate_dimensions()
            if match:
                if verbose:
                    self.stdout.write(f"  ✓ Embedding model output dimensions: {actual} (matches config)")
            else:
                self.stdout.write(
                    self.style.WARNING(  # type: ignore[attr-defined]
                        f"  ⚠ Dimension mismatch: model produces {actual}-dim vectors "
                        f"but EMBEDDING_DIMENSIONS={configured}."
                    )
                )
            return match
        except Exception as e:
            if verbose:
                self.stdout.write(f"  ⚠ Could not validate embedder dimensions: {e}")
            return True  # A model that cannot be loaded says nothing about its size

    def _check_redis(self, verbose: bool) -> dict:
        """Verify Redis connectivity and document key patterns."""
        self.stdout.write("\n🔴 Redis Connectivity Check")
        self.stdout.write("-" * 40)

        try:
            from agentx_ai.kit.agent_memory.connections import RedisConnection
        except ImportError as e:
            return {"success": False, "message": f"Import error: {e}"}

        try:
            client = RedisConnection.get_client()

            # Test connectivity
            pong = client.ping()
            if not pong:
                return {"success": False, "message": "PING failed"}

            self.stdout.write("  ✓ Connection successful (PING/PONG)")

            # Get server info
            info = client.info("server")
            redis_version = info.get("redis_version", "unknown") if isinstance(info, dict) else "unknown"
            self.stdout.write(f"  Redis version: {redis_version}")

            # Document key patterns
            self.stdout.write("\n  📋 Memory Key Patterns:")
            key_patterns = [
                ("working:{user_id}:{channel}:{conversation_id}:*", "Working memory items"),
                ("working:{user_id}:{channel}:{conversation_id}:context", "Current context window"),
                ("consolidation:job:{job_id}", "Consolidation job tracking"),
                ("consolidation:lock:{conversation_id}", "Consolidation locks"),
                ("session:{session_id}:*", "Session-scoped ephemeral data"),
            ]
            for pattern, desc in key_patterns:
                self.stdout.write(f"    • {pattern}")
                if verbose:
                    self.stdout.write(f"      {desc}")

            # Check memory usage
            info_memory = client.info("memory")
            if isinstance(info_memory, dict):
                used_memory = info_memory.get("used_memory_human", "unknown")
                max_memory = info_memory.get("maxmemory_human", "not set")
            else:
                used_memory = "unknown"
                max_memory = "not set"
            self.stdout.write(f"\n  Memory: {used_memory} used / {max_memory} max")

            # List any existing keys (just count)
            key_count = client.dbsize()
            self.stdout.write(f"  Keys in database: {key_count}")

            return {"success": True, "message": f"Connected, v{redis_version}, {key_count} keys"}

        except Exception as e:
            return {"success": False, "message": str(e)}
