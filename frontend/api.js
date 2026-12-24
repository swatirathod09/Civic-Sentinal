// Central place to configure the backend API base URL.
// Change this if your Flask backend runs on a different host/port.
const API_BASE = "http://localhost:5000";
// Keep this value in sync with CIVIC_SENTINEL_API_KEY used by the backend.
const API_KEY = "civic-sentinel-local-key";

function apiFetch(path, options = {}) {
	const headers = new Headers(options.headers || {});
	headers.set("X-API-Key", API_KEY);
	return fetch(`${API_BASE}${path}`, { ...options, headers });
};