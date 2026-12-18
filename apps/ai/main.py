from fastapi import FastAPI

app = FastAPI(
    title="Assay API",
    description="API for evaluating RAG applications",
    version="0.1.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to Assay"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }