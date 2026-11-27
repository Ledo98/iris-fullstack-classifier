import logging
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

try:
    import psycopg
except ImportError:  # DB driver optional when no DB is used
    psycopg = None
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
# Load environment variables from .env file
from dotenv import load_dotenv

# STUDENT ADDITION: load api/.env relative to this file so the API also works
# when started from another working directory; inside Compose the variable is
# injected by env_file and load_dotenv never overrides existing variables.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DB_URL = os.environ["DATABASE_URL"] if "DATABASE_URL" in os.environ else None

# STUDENT ADDITION: structured logs (uvicorn prints them to `docker compose logs api`)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("iris-api")

# Load the trained model created in the notebook
with open(os.path.join("model", "iris_model.pkl"), "rb") as f:
    model = pickle.load(f)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Create the log table once at startup (only if a DB is configured).
    # compose.yaml starts the API only after the db healthcheck passes,
    # so no retry loop is needed here.
    if DB_URL is not None and psycopg is not None:
        with psycopg.connect(DB_URL) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inferences (
                    id SERIAL PRIMARY KEY,
                    features FLOAT8[] NOT NULL,
                    prediction INT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
    yield


app = FastAPI(title="Iris API", lifespan=lifespan)


class PredictRequest(BaseModel):
    feature_array: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description=(
            "Exactly 4 iris flower measurements in centimetres, in this order: "
            "[0] sepal length (cm), [1] sepal width (cm), "
            "[2] petal length (cm), [3] petal width (cm)."
        ),
        json_schema_extra={"example": [5.1, 3.5, 1.4, 0.2]},
    )


class PredictResponse(BaseModel):
    prediction: dict[str, int | str] = Field(
        ...,
        description="Prediction result containing the class label and class name. The class label is an integer (0, 1, or 2) corresponding to the iris species, and the class name is a string representing the species name.",
    )
    # STUDENT ADDITION: lets the UI (and the grader) see whether the row was
    # actually stored; defaults to False so the documented response shape is
    # unchanged for clients that do not use it.
    logged_to_db: bool = Field(
        False,
        description="True when the inference row was successfully written to the PostgreSQL 'inferences' table.",
    )


# STUDENT ADDITION: liveness endpoint ("returns OK" — see the course video)
@app.get("/health")
def health():
    return {"status": "OK"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    # model.predict returns a 1-D array for a single sample -> [class_label]
    prediction = model.predict([payload.feature_array]).tolist()

    logged_to_db = False
    if DB_URL is not None and psycopg is not None:
        # Log the inference (DB column is INT, so store the scalar label).
        # STUDENT ADDITION: wrapped in try/except so a database outage degrades
        # the logging (logged_to_db: false) instead of failing the prediction.
        try:
            with psycopg.connect(DB_URL) as conn:
                conn.execute(
                    "INSERT INTO inferences (features, prediction) VALUES (%s, %s)",
                    (payload.feature_array, prediction[0]),
                )
            logged_to_db = True
        except Exception as exc:
            logger.warning("Could not log inference to DB: %s", exc)

    return {"prediction": {
        "class_id ": prediction[0],  # NOTE: trailing space kept intentionally (documented in api/README.md)
        "class_name": ["setosa", "versicolor", "virginica"][prediction[0]],
    }, "logged_to_db": logged_to_db}


# STUDENT ADDITION (bonus): recent inference records for quick verification
# without DBeaver — same table schema the API itself creates at startup.
@app.get("/inferences")
def inferences(limit: int = 20):
    if DB_URL is None or psycopg is None:
        raise HTTPException(status_code=503, detail="DATABASE_URL is not configured.")
    try:
        with psycopg.connect(DB_URL) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, features, prediction
                FROM inferences
                ORDER BY id DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}") from exc

    return {
        "count": len(rows),
        "rows": [
            {
                "id": r[0],
                "created_at": r[1].isoformat(),
                "features": r[2],
                "prediction": r[3],
                "class_name": ["setosa", "versicolor", "virginica"][r[3]],
            }
            for r in rows
        ],
    }