# Civic Sentinel

Civic Sentinel is a Flask application for submitting civic issue reports and reviewing them in a municipal admin dashboard.

## Requirements

- Python 3.10 or newer
- Windows PowerShell (commands below use the repository's `.venv` virtual environment)

## Setup and run

From the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Set the initial administrator credentials in the same PowerShell session that will run the backend:

```powershell
$env:CIVIC_SENTINEL_ADMIN_USERNAME = "your-admin-username"
$env:CIVIC_SENTINEL_ADMIN_PASSWORD = "use-a-unique-password-of-at-least-12-characters"
.\.venv\Scripts\python.exe backend\app.py
```

Open [http://localhost:5000](http://localhost:5000) for the citizen portal and [http://localhost:5000/admin](http://localhost:5000/admin) for the admin dashboard.

## Credentials

- **Admin login:** There is no shared/default admin username or password. Set `CIVIC_SENTINEL_ADMIN_USERNAME` and `CIVIC_SENTINEL_ADMIN_PASSWORD` before starting the backend. The password must be at least 12 characters. Do not commit real credentials to source control.
- **Existing databases:** On startup, the application removes the old `admin` account only when its password matches the legacy `admin123` default. Other admin accounts are preserved. Environment credentials create an account only if that username does not already exist; they do not reset an existing account's password.
- **API key (development only):** The backend and frontend currently use `civic-sentinel-local-key` as a local development value (`CIVIC_SENTINEL_API_KEY` in the backend and `API_KEY` in `frontend/api.js`). It is present in client-side code and is not a secret or sufficient protection for a public deployment. Do not expose the development setup publicly; production deployments need proper server-side authorization and should not rely on a key embedded in browser code.

## Configuration

- `CIVIC_SENTINEL_ADMIN_USERNAME` and `CIVIC_SENTINEL_ADMIN_PASSWORD` provision the initial admin account.
- `CIVIC_SENTINEL_API_KEY` overrides the backend's local API key. The frontend's `API_KEY` in `frontend/api.js` must match for local requests.
- The backend listens on port `5000` by default.

## Main endpoints

- `POST /api/admin/login` — admin login
- `POST /api/complaints` — submit a complaint
- `GET /api/complaints` — list complaints
- `PATCH /api/complaints/<id>` — update complaint status, department, or remarks
- `GET /api/stats` — dashboard statistics

The API is served by the Flask backend. The frontend is served from the `frontend` directory through the backend routes.
