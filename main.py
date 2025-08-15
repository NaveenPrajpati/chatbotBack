from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from router import router
from memory import memory_service
import os
from dotenv import load_dotenv
import uvicorn

load_dotenv()

app = FastAPI(
    title="Chatbot API",
    description="LangChain + LangGraph Chatbot API",
    version="1.0.0",
)

# CORS middleware for React Native
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(router)


@app.get("/")
async def root():
    return {"message": "Chatbot API is running"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


# Startup hook to check Redis connectivity
@app.on_event("startup")
async def startup_check():
    # Try to ping Redis so we can show a friendly warning if it's down
    try:
        await memory_service.redis.ping()
        print("[startup] Connected to Redis.")
    except Exception as e:
        print(f"[startup] Warning: Redis is not reachable: {e}")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=True,
    )
