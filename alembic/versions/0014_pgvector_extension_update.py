"""pgvector — the extension in the database follows the image the stack names

The database image names a pgvector version now (`docker-compose.yml`), where it
floated on the `pg16` tag. The image decides the library the server loads. It
does not decide the extension as a database's catalog holds it: a database made
on pgvector 0.8.2 goes on saying 0.8.2, and keeps that version's SQL
definitions, until it is told to update.

This revision brings the extension to 0.8.7, the version named when it was
written, and never past it. From 0.8.2 that adds descriptions to the extension's
functions and operators and nothing else, so what it buys today is a catalog
that says what is running. What the database holds decides what happens:

- *0.8.7* (a new database, CI's): nothing.
- *An earlier version, on a server that can update it to 0.8.7*: the update.
  A newer server can too, so a database that has been running on the floating
  tag (pgvector 1.0.0 since 2026-12-08) keeps its way to the named image. A
  role that does not own the extension (a managed database) gets a warning and
  the statement to run instead.
- *A version the server's library has no update from*: the revision stops and
  says so. The usual cause is a database created from a newer image and now
  started on the named one: it holds SQL definitions its library may not
  provide. `AGENTX_POSTGRES_IMAGE` keeps such a database on its own image.
- *A later version, on a server that provides it*: nothing. That database is on
  a newer image, and a later revision of this kind is the one that concerns it.
- *An earlier version, on a server older than 0.8.7*: left as it is, with a
  warning in the server's log.

Each later change of the named version wants a revision like this one;
`tests.DatabaseImagePinTest` asks for it.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0014_pgvector_extension_update"
down_revision: str | Sequence[str] | None = "0013_memory_turn_consolidated_at"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# One statement, so it is the same online and in `alembic upgrade --sql`. The version
# is written once, on the `named` line, and tests.DatabaseImagePinTest reads that line.
UPDATE_EXTENSION = """
DO $$
DECLARE
    named CONSTANT text DEFAULT '0.8.7';
    in_database text;
    provided text;
    reaches_named boolean;
    reaches_provided boolean;
    past_named boolean;
BEGIN
    SELECT extversion INTO in_database FROM pg_extension WHERE extname = 'vector';
    IF in_database IS NULL OR in_database = named THEN
        RETURN;
    END IF;

    SELECT default_version INTO provided FROM pg_available_extensions WHERE name = 'vector';
    IF provided IS NULL THEN
        RAISE WARNING 'pgvector stays at % in this database: the server it runs on provides no pgvector',
            in_database;
        RETURN;
    END IF;

    SELECT coalesce(bool_or(source = in_database AND target = named), false),
           coalesce(bool_or(source = in_database AND target = provided), false),
           coalesce(bool_or(source = named AND target = in_database), false)
      INTO reaches_named, reaches_provided, past_named
      FROM pg_extension_update_paths('vector')
     WHERE path IS NOT NULL;

    IF reaches_named THEN
        BEGIN
            EXECUTE format('ALTER EXTENSION vector UPDATE TO %L', named);
        EXCEPTION WHEN insufficient_privilege THEN
            RAISE WARNING 'pgvector stays at % in this database: % does not own the extension',
                in_database, current_user
                USING HINT = format('As its owner: ALTER EXTENSION vector UPDATE TO %L;', named);
        END;
    ELSIF in_database <> provided AND NOT reaches_provided THEN
        RAISE EXCEPTION 'pgvector in this database is at %, and the library the server loads (%) has no update from it',
            in_database, provided
            USING HINT = format('The usual cause is a database created from a newer image than the one '
                || 'it now runs on. Set AGENTX_POSTGRES_IMAGE to the image it was created from (the official '
                || 'one is pgvector/pgvector:%s-pg%s) and start it again, or dump it and restore it into a '
                || 'new database.', in_database, current_setting('server_version_num')::int / 10000);
    ELSIF NOT past_named THEN
        RAISE WARNING 'pgvector stays at % in this database: the server provides %, which has no update to %',
            in_database, provided, named
            USING HINT = format('Start the database on an image that provides pgvector %s, then: '
                || 'ALTER EXTENSION vector UPDATE TO %L;', named, named);
    END IF;
END
$$
"""


def upgrade() -> None:
    op.execute(UPDATE_EXTENSION)


def downgrade() -> None:
    """Nothing to undo: PostgreSQL does not move an extension back to an earlier version."""
