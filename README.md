# CMPE 255 - Data Preparation and Agentic EDA

Student Name: Arti Ramesh Nalawade

Student Id: 020757113


## Project goal
I explore two public Kaggle datasets, prepare them for machine learning, compare prediction models and investigate AI-agent-assisted exploratory data analysis. The notebooks explain the input, processing, learning and actual output of each step in simple English. Code and analysis were prepared with AI assistance.

## Executed notebooks and results
| Part | Notebook | Status |
|---|---|---|
| 1A | [NYC Airbnb - tabular data](part1/01_airbnb_tabular.ipynb) | Executed on the original CSV; conventional models passed; AutoViML pending |
| 1B | [Delhi weather - time series](part1/02_delhi_weather_timeseries.ipynb) | Executed on the original CSV; conventional models passed; AutoViML pending |
| 2 | [ChatGPT-assisted agentic EDA](part2/04_chatgpt_agent_eda_executed.ipynb) | Actual ChatGPT tool-assisted analysis, executed evidence and seven validated claims |
| 2 optional | [Gemini Data Science Agent setup](part2/03_agentic_eda.ipynb) | Input loading and setup executed; live Gemini not executed |

The original uploaded Kaggle CSVs were used for all results. The saved notebooks have inline charts and outputs, so they can be reviewed without rerunning them. The [verification report](executed/verification.json) records the actual execution status. The [Airbnb results](executed/airbnb_outputs/) and [weather results](executed/weather_outputs/) contain tables, predictions and charts. [Part 2 evidence](executed/chatgpt_agent_outputs/) contains charts and claim verification.

## Part 1 - Main findings
| Metric | Airbnb | Delhi weather |
|---|---|---|
| Raw rows | 48,895 | 1,462 historical + 114 test |
| Cleaning | 11 zero-price rows removed; 10,052 missing review rates belong to zero-review listings | 8 pressure values outside 850-1100 hPa; 1 overlapping date; forward fill |
| Train / validation / test | 34,218 / 7,333 / 7,333 | 1,157 / 290 / 114 |
| Isolation Forest flags (training) | 685 | 24 |
| Feature selection | 25 of 177 | 10 of 18 |
| Validation-selected model | Random Forest, all rows / selected features | Ridge |
| Validation MAE | $63.24 | 1.244 C |
| Test MAE | $62.79 | 1.304 C |
| Test RMSE | $179.29 | 1.655 C |
| Test R2 | 0.1941 | 0.9317 |
| Baseline test MAE | $80.58 (median) | 1.314 C (persistence) |

The models were selected by validation MAE, not test scores. The Airbnb result shows that keeping rare training records can help. Extreme listing prices contribute to high errors. Delhi has strong seasonality and lag correlation, but the Ridge model only slightly improves on persistence. This is rolling one-day-ahead forecasting, not a multi-day forecast.

## Part 2 - Agentic EDA
ChatGPT acted as the analysis agent during the conversation: it inspected real profiling results, chose follow-up checks, ran Python and verified seven numerical findings. The executed notebook records the decisions and reproducible analysis. For example, the agent investigated whether missing review rates were structural and whether the weather files overlapped. Rerunning the notebook replays the recorded analysis; it does not invoke an LLM. This alternative is not the exact Gemini Data Science Agent shown in class. The Gemini-specific route is included separately and still needs live execution if the instructor requires that tool. Acceptance of the ChatGPT alternative has not been confirmed.

## Assignment coverage
- Detailed EDA before cleaning: quality tables, distributions, groups, geography, time trends, autocorrelation.
- Data preparation: missing values, duplicate handling, validity rules, training-only median/mode, time-aware forward fill, encoding and scaling.
- Clustering and anomaly handling: KMeans, DBSCAN, PCA, Isolation Forest, filtered vs unfiltered model comparison.
- Feature engineering and selection: date/text-derived features, buckets, lags, rolling means, calendar features, mutual information and correlation filtering.
- Model comparisons: median baseline, Ridge, Random Forest, gradient boosting, ablations, weather persistence. AutoViML linear, Random Forest and XGBoost code is included but unexecuted.
- Agent-assisted EDA and validation of real evidence.

## Reproduce in Colab or locally (optional for viewing saved results)
1. Download the source CSVs from the Kaggle links below. Put them in `data/` locally or upload to the Colab Files panel. The original CSVs are not bundled for redistribution; the notebooks already contain real-data outputs. Part 1 and Gemini setup also have download fallbacks.
2. Open the Part 1 notebooks using Google Colab or Jupyter. Use Python with pandas, NumPy, matplotlib, seaborn, scikit-learn, threadpoolctl and IPython. Run all cells. AutoViML requires additional packages; the notebook attempts an isolated Python 3.12 install and reports actual success or failure.
3. For the lecture-specific Part 2 tool, follow the prompts in the Gemini setup notebook. A valid API key is needed only for the optional API route. Never commit keys.
4. The optional GitHub Actions workflow can be run manually from Actions. It attempts AutoViML and writes executed results as an artifact. The workflow has not been live-tested. Use the actual saved local outputs for review now.

## YouTube walkthroughs (pending recording and upload)
- Part 1 - code and user journey: TODO_PASTE_PART1_YOUTUBE_URL
- Part 2 - code and user journey: TODO_PASTE_PART2_YOUTUBE_URL

The [video scripts](docs/VIDEO_SCRIPTS.md) contain the real numeric findings. Replace the placeholders only with actual published video links. No videos or GitHub repository have been published by the assistant.

## References
- [NYC Airbnb Open Data - Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
- [Daily Climate Time Series Data - Kaggle](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data)
- [AutoViML](https://github.com/AutoViML/Auto_ViML)
- [Google Colab Data Science Agent](https://developers.googleblog.com/en/data-science-agent-in-colab-with-gemini/)
- CMPE 255 Fall 2026 Data Preparation lecture deck: data cleaning, feature portability, feature selection, AutoViML and Data Agents.
