"""HTTP API.

The service is a thin layer over :mod:`framelake.pipeline`: routes validate input,
call a stage function, and serialise the result.  No business logic lives here, so
``POST /datasets/{id}/versions`` and ``python -m framelake.cli demo`` cannot drift
apart.
"""

from framelake.api.app import create_app, get_db

__all__ = ["create_app", "get_db"]
