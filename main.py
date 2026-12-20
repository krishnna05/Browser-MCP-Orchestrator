"""Local Uvicorn entry point."""

from api.application import create_app

app = create_app()

if __name__ == "__main__":
    import uvicorn

    settings = app.state.runtime.settings
    uvicorn.run(app, host=settings.host, port=settings.port)
