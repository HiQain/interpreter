from logging.config import fileConfig

from sqlalchemy import engine_from_config
from sqlalchemy import pool

from alembic import context

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# add your model's MetaData object here
# for 'autogenerate' support
# from myapp import mymodel
# target_metadata = mymodel.Base.metadata
import sys
import os

# Both the gateway package directory (for `models`) and its parent (for
# `gateway.*`), so migrations run from any working directory.
_GATEWAY_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..')
)
for _path in (_GATEWAY_DIR, os.path.dirname(_GATEWAY_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from gateway.database import Base
from gateway.settings import GATEWAY_SETTINGS
# Imported as part of the package: gateway/models.py uses relative
# imports, so loading it as a top level `models` module fails.
from gateway.models import User  # noqa: F401  (registers the tables)
from gateway.consultation_access import ConsultationAccess  # noqa: F401

target_metadata = Base.metadata

# Migrate the database the gateway actually opens. Reading the URL from
# alembic.ini instead would silently migrate a different database, and
# the missing consultation_access table only shows up later as every
# WebSocket refusing to connect.
config.set_main_option(
    "sqlalchemy.url",
    GATEWAY_SETTINGS.database_url.replace("%", "%%"),
)


# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.

    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection, target_metadata=target_metadata
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
