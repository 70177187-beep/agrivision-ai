# Deployment

Import the private GitHub repository into Vercel with the repository root as the project root. The root Vercel configuration installs and builds the React frontend from `frontend/` and serves client-side routes.

For a hosted single-user workspace, add an external rewrite for `/api/:path*` to the Railway HTTPS origin followed by `/api/:path*` before the SPA rewrite. Set `VITE_HOSTED=1` on Vercel. Use the same-origin route for the workspace cookie. Set `AGRIVISION_ORIGIN` on Railway to the exact Vercel origin. The optional `VITE_API_ORIGIN` is for development against a separate trusted API.

The Railway Docker image runs one process on CPU. Mount the persistent volume at `/data` and place the model files under `/data/model`. The SQLite database and new cloud scans live under `/data/agrivision`. Configure a random `AGRIVISION_ACCESS_KEY` of at least 20 characters in Railway's secret variables. The single-user API is locked behind that key. Keep the key in your password manager and grant access only to people authorized to see the same scan history.

Model binaries, datasets, uploaded images, scan records, and local credentials are excluded from the repository. Install the trusted model release separately and verify its files before testing the deployed readiness endpoint. Use a public held-out leaf for the deployment smoke test.
