# Deployment

Import the private GitHub repository into Vercel with the repository root as the project root. The root Vercel configuration installs and builds the React frontend from `frontend/` and serves client-side routes.

Set `VITE_API_ORIGIN` in Vercel to the HTTPS origin of the FastAPI server, with no `/api/v1` path. Configure it before building. Set `AGRIVISION_ORIGIN` on the backend to the exact frontend origin. Set `AGRIVISION_STORAGE` to a persistent volume directory and `AGRIVISION_MODEL` to the verified model directory. Restart the backend after changing its environment.

The application uses one SQLite database and file storage. Run a single backend instance with a persistent volume. The local backend assumes one trusted user. Set up authenticated access for both the API and the site before sharing a hosted deployment. The frontend API URL is public configuration.

Model binaries, datasets, uploaded images, scan records, and local credentials are excluded from the repository. Install the trusted model release separately and verify its files before testing the deployed readiness endpoint. Use a public held-out leaf for the deployment smoke test.
