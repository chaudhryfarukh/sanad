"""Run the API server: `python -m sanad` or the `sanad` console script."""

from __future__ import annotations

import uvicorn

from sanad import logs
from sanad.api import create_app
from sanad.config import Settings


def main() -> None:
    settings = Settings.from_env()
    logs.configure(settings.log_level)
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_config=None,
        # In-flight answers may be streaming from the model; give them a moment.
        timeout_graceful_shutdown=15,
    )


if __name__ == "__main__":
    main()
