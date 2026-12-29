# monkeytype

Explore personal [Monkeytype](https://monkeytype.com/) test results in the
[interactive analysis app](https://blog.jbreffle.workers.dev/apps/monkeytype/).

## Usage notes for local development

- Install dependencies with `uv sync --group dev --group notebooks`
- Replace the data in ./data/raw/ with your own data downloaded from your monkeytype [account](https://monkeytype.com/account) using the "Export CSV" button
- Run the notebook as desired
- Note: monkeytype only retains the 1000 most recent trials, so to store all of your results you must periodically download your data
- Note: The "Export CSV" button on the monkeytype.com/account page will export only the data you are currently viewing, so make sure "all" is selected under the "filters" option in order to export all of your data

## Static app build

The Streamlit app can be replicated as generated static files:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python scripts/build_static.py
python -m http.server 8000 --directory dist
```

The build copies `static_app/` into `dist/`, precomputes simulations and model
predictions, and writes page-specific JSON under `dist/data/`. If local
Monkeytype data exists under `data/raw/` or `data/processed/`, it is processed
with the existing Python pipeline and included in the static app. Without local
typing data, the static app still builds with upload support, simulations, and
model outputs, but the default Home and Trial difficulty charts show a data
availability notice.

For GitHub Pages, configure Pages to deploy from GitHub Actions and add the
private data token as the `MT_GITHUB_TOKEN` repository secret. The
`.github/workflows/pages.yml` workflow runs:

```bash
uv run python scripts/build_static.py --allow-download --strict-data
```

The [old project link](https://jbreffle.github.io/monkeytype-analysis/)
redirects to the live app. The workflow keeps the original HTML as
`app-index.txt` alongside the assets and data for import into the website.
The local `dist/` remains a standalone app and is ignored by Git.

Edits confined to this README, the redirect or its workflow skip automatic
publication. To update just the interface without fetching private exports,
run **Static Pages** manually and select **Republish the interface with
the existing public JSON files**.

## Notebooks

- 1_explore: What does the data look like when we apply basic visualizations and analysis?
- 2a_z_scoring: Can we compare trials with different difficulties by z-scoring by trial-type?
- 2b_learning_curve: Can we fit a learning curve to the data?
- 3a_sim_simple: What is the intrinsic correlation between accuracy and performance if we model typing as consisting of random errors with random error-correction times?
- 3b_sim_poisson: Does modeling typing as a Poisson process produce the same results?
- 4_nn_predict: Can we train a neural network to predict WPM performance from trial-type labels and number of trials completed?
- 5_nn_hyperopt: Using hyperopt to optimize the hyperparameters of the neural network
- state-space: Can we fit a state-space model to the data that takes into account trial-type difficulty to predict performance across time?
- stationary-performance: What would we expect the data to look like if there were no long-run improvement in performance?
- z_dynamodb_example.ipynb: Testing out reading/writing to a DynamoDB table
- z_s3_example.ipynb: Testing out reading/writing to an S3 bucket

## TODOs

- Calculate wpm v acc correlation for each trial type
- Run parameter grids in the simulation analyses
- Try simpler models of skill analysis: XGBregressor, fit a combined Learning Curve model
- Finalize some sort of "skill" metric that accounts for wpm difference by trial type
- Finish state_space analysis
- Finish stationary_performance analysis
- Correlate performance with health data from watch: sleep score, resting heart rate, stress levels, air quality, etc.
- Try out TimeGPT <https://arxiv.org/pdf/2310.03589.pdf> or other transformer for skill analysis
