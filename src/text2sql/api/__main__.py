"""``python -m text2sql.api [--host 127.0.0.1] [--port 8000]``: serve the API with uvicorn."""

from text2sql.api.app import main

main()
