# FutureProof AI v3 — Git update

Copy app.py over the existing app.py at the repository root.

For the matching theme, copy .streamlit/config.toml into the repository's .streamlit directory. If your existing Streamlit config has other settings, merge the [theme] section and keep those settings.

Keep your current runtime.py, requirements.txt, data/, models/ and reports/. The app uses the selected models and catalog exported from your Colab experiment. No retraining and no new dependencies are required with the original Streamlit >=1.50 requirements.

The redesigned experience has four screens: Occupation, AI exposure, Career options and Roadmap. A default 40-hour workload and occupation-derived skill profile allow the user to proceed without manual entry. Workload and skills can be personalized. Exposure estimates and planning timelines are assumptions, not job-loss or qualification forecasts.

The Python source passed static checks and the main navigation was tested on a synthetic in-memory fixture. A real browser screenshot was unavailable in the development environment; the styling has not been visually verified with your deployment or actual models.
