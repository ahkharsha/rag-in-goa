from fastapi import FastAPI
import winloop
from contextlib import asynccontextmanager

winloop.install()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm ONNX runtime and HTTP/2 pools
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health_check():
    return {"status": "online"}
