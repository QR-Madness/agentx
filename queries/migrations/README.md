# Legacy PostgreSQL migrations (frozen — historical only)

These `NNNN_*.sql` files are the PostgreSQL migrations from **before Alembic**. They are
**frozen for reference** and are no longer applied by anything.

PostgreSQL schema is now managed by **Alembic**:

- Baseline (everything these files + the old `postgres_builder.sql` produced) is
  `alembic/baseline.sql`, applied by the `0001_baseline` revision.
- New PostgreSQL changes are **Alembic revisions** — `task db:revision -- "msg"`,
  then `task db:migrate:pg` (`alembic upgrade head`).

Do **not** add new files here. See `alembic/README` and `Decisions.md`.
