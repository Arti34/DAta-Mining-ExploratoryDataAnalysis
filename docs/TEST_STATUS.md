# Real-data verification
All three original CSVs supplied by the student were loaded. Both Part 1 notebooks ran in independent Jupyter kernels with actual data: 14 Airbnb and 16 Delhi code cells, 9 and 11 charts, and 6 and 7 conventional model/baseline/ablation configurations. Finite metrics, holdout predictions, chart output and prediction-error consistency were checked. The Gemini setup notebook ran five code cells but did not call a live LLM. The separate actual ChatGPT-assisted EDA notebook executed six code cells and verified seven numerical claims. No synthetic data or mocked agent results are used in the displayed assignment results.

AutoViML package is absent and both package-index and source requests fail because of restricted network/DNS. AutoViML-specific model training remains unverified. Gemini UI/API access was unavailable. The ChatGPT alternative is explicitly identified and has not been approved by the instructor. Video recording and GitHub publishing remain pending.

See `executed/verification.json` for machine-readable results. Original smoke tests are historical software QA only.
