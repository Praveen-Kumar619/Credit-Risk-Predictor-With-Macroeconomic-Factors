# Credit Risk Research Dashboard

The frontend reads the current CSVs and figures directly from `../reports` through Vite's `publicDir`, so retraining and refreshing the project artifacts updates the dashboard without duplicating data in React.

```powershell
cd frontend
npm install
npm run dev
```

Create a production build with `npm run build`. The deployable output is written to `frontend/dist` and includes the current report assets.
