# FutureProof AI — application export

This package was created by your own Colab experiment. It contains the selected model and tokenizer (if a transformer won), the selected title retrieval index, the prepared public data tables, an editable Streamlit app, and source/experiment metadata.

Extract the ZIP. From its extracted directory, in an environment that supports Python 3.11 or 3.12:

```
python -m pip install -r requirements.txt
streamlit run app.py --server.address=127.0.0.1
```

This is an optional local demo after all the training has been performed in Colab. No training or deployment is performed by this export. Use it privately. No job-seeker records or example profile exports are packaged.

The app uses US O*NET categories, task exposure research labels and employer-adoption assumptions. It does not predict an individual's dismissal or a replacement date. Verify local vacancies and requirements independently.

Attribution and permissions: see SOURCES.md and the versioned manifests in reports. Verify the upstream redistribution terms before distributing or hosting the exported archive publicly.
