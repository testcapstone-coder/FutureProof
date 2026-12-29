# Install the V5 usability update

1. If the combined Colab timing notebook has not completed, run it as planned.
2. Extract its FutureProof_Timing_Results.zip into your existing Git repository first, merging reports/ without deleting other reports. The combined notebook contains the earlier app.py.
3. **Apply this UX ZIP last.** Replace the repository-root app.py with the app.py contained here.
4. Apply the theme in .streamlit/config.toml. If you already have other Streamlit settings, merge only the [theme] values.
5. Leave runtime.py, requirements.txt, data, models and all reports untouched. UX_REVIEW.md and DEPLOY.md are optional documentation.
6. Commit and redeploy. Check a role with an approved forecast, a role without one, editing the workload, filtering careers and downloading a roadmap.

This patch introduces no data, model weights or retraining obligations. It accepts the same timing_forecasts.json schema from the existing Colab workflow. Models and data must already be deployed through the original notebooks. Do not copy fixture data from development. If you run a prior export again, reapply app.py from this UX package after the export so the older app does not overwrite it.
