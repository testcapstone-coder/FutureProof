# FutureProof timing update

Extract this ZIP at the root of the existing FutureProof Git repository.
Replace app.py and merge the reports directory; retain all existing reports,
runtime.py, data, checkpoints, requirements and .streamlit configuration.
Do not delete exposure_test.json or titles_test.json.

The app uses precomputed forecast results. No new forecast model is trained in
Streamlit. Inspect reports/timing_experiment.json and the test metrics first.
The JSON forecast status says ready or not_ready. A not_ready export displays
historical observations only.

Source metric: global Claude automation share by occupation, not the
probability of job loss or share of workers replaced.
