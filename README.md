# Iris Full-Stack Classifier

- **Description:** Extend the FastAPI Iris classifier with a web UI and PostgreSQL inference logging, all runnable with Docker Compose.
- **Inputs:** Sepal length, sepal width, petal length, and petal width in centimetres.
- **Classes:** Setosa, versicolor, and virginica.

## Assignment

- Create a `ui/` directory with a Streamlit app for entering the four measurements.
- Send the measurements from the UI to the API's `POST /predict` endpoint and display the predicted species.
- Add a `ui/Dockerfile` to build and run the Streamlit app.
- Add a root-level `compose.yaml` with services for the API, UI, and PostgreSQL.
- Use the lightweight official PostgreSQL image `postgres:16-alpine` and configure a persistent data volume.
- Create `api/.env` with a `DATABASE_URL` for the Compose PostgreSQL service, for example:
  `DATABASE_URL=postgresql://postgres:postgres@db:5432/iris`
- Keep the database name, user, and password consistent between `api/.env` and the Compose PostgreSQL settings.
- Configure the UI to call the API at `http://api:8000` from inside Compose; use the Compose service name, not `localhost`.
- Start the full stack from the project root with `docker compose up --build`.
- Verify the UI prediction, API docs at `http://localhost:8000/docs`, and inference records in PostgreSQL.

## Solution (added in this fork)

- `ui/` — Streamlit client (`app.py`), `requirements.txt` and `Dockerfile`
- `compose.yaml` — root-level stack definition: `api` + `ui` + `db` (`postgres:16-alpine`) with a persistent `pgdata` volume and a db healthcheck
- `api/.env` — `DATABASE_URL=postgresql://postgres:postgres@db:5432/iris` (kept consistent with the db service; committed because the assignment requires it — see the note at the end of `.gitignore`)
- `api/main.py` — small documented additions: `GET /health`, graceful inference logging (`logged_to_db` in the response, prediction still succeeds if the DB is down) and a `GET /inferences` verification endpoint. The core `POST /predict` contract is unchanged.
- `api/requirements.txt` — `python-dotenv` listed explicitly (main.py imports it directly)

### Run the stack

```bash
docker compose up --build
```

- UI: http://localhost:8501
- API docs: http://localhost:8000/docs
- PostgreSQL check (DBeaver/pgAdmin → `localhost:5432`, db `iris`, user `postgres`, password `postgres`):

```sql
SELECT * FROM inferences ORDER BY id DESC;
```
