"""ASGI entrypoint."""

from portfolio_opt.adapters.http.app import create_app

app = create_app()
