# Poison Tester UI

Poison Tester UI is an interactive experimentation toolkit for data poisoning and backdoor research. It provides end-to-end workflows for building attacks, retraining compromised models, applying filtering defenses, and exporting reproducible run artifacts across TensorFlow/Keras, PyTorch, and tabular SVM settings.

Traditional Chinese version: see [README.zh-TW.md](README.zh-TW.md).
//For LLM Analyzer, You you enter you own API key under[poison_tester_ui\reporting\env](support DeepSeek API only)
## What This Project Does

- Runs attack-to-defense experiments from a single interface
- Supports image and tabular poisoning workflows
- Produces reports, plots, run metadata, and downloadable archives
- Exposes both a Gradio interface and a browser-based FastAPI plus HTML UI
- Keeps attack, defense, reporting, and visualization logic inside one codebase

## Available Interfaces

### Gradio UI

The Gradio application is launched from [app.py](app.py). This is the original interactive interface and still serves as the main workflow backend.

### FastAPI plus HTML UI

The browser UI is served by [fastapi_server.py](fastapi_server.py) and uses [index_Poison.html](index_Poison.html) as the frontend. It reuses the workflow logic from [app.py](app.py) instead of duplicating attack or defense implementations.

## Supported Workflows

### TensorFlow/Keras image workflow

Typical flow:

1. Load an NPZ image dataset
2. Load a compiled Keras model (.h5) and wrap it as an ART KerasClassifier
3. Run a poisoning or backdoor attack
4. Retrain the attacked model
5. Apply selected defenses
6. Retrain on the kept samples when a filtering defense is enabled
7. Export reports, plots, artifacts, and a run archive

Supported attacks:

- Hidden Trigger Backdoor (ART)
- Clean-label Backdoor (ART)
- Backdoor Poisoning (ART)

Supported defenses:

- Spectral Signature
- Activation Defence
- Neural Cleanse mitigation

### PyTorch image workflow

Typical flow:

1. Load an NPZ image dataset
2. Load a PyTorch model (.pt) and validate it as an ART PyTorchClassifier
3. Run a poisoning attack
4. Retrain the attacked model
5. Apply selected defenses
6. Export artifacts, plots, and reports

Supported attacks:

- Feature Collision (ART, PyTorch)
- Backdoor Poisoning (ART, PyTorch)
- Gradient Matching (clean-label targeted poisoning, PyTorch)
- Sleeper Agent (ART, PyTorch)

Supported defenses:

- Spectral Signature
- Activation Defence

### SVM tabular workflow

This workflow supports poisoning experiments on binary tabular data using sklearn SVC plus ART SVM poisoning logic.

## Key Features

- Trigger preview before running trigger-based attacks
- Poisoned sample gallery saved with each run
- Stage-by-stage progress updates and interruption controls for long-running jobs
- Attack metadata, defense metadata, filtering summaries, and model packaging
- Final plots including metric bars, ROC curves, retraining losses, and defense effects

## Project Layout

- [app.py](app.py): Gradio entry point and core workflow orchestration
- [fastapi_server.py](fastapi_server.py): FastAPI backend for the browser UI
- [index_Poison.html](index_Poison.html): browser frontend
- [poison_tester_ui](poison_tester_ui): core package for attacks, defenses, data utilities, plotting, reporting, and model loaders
- [sample_generator](sample_generator): sample dataset and model generation scripts
- [assets](assets): generated or reusable sample assets
- [run](run): per-run output folders and archives

## Input Formats

### Image datasets

Image workflows expect NPZ input.

Supported schemas:

- Schema A: x_train, y_train, x_val, y_val, x_test, y_test
- Schema B: x, y, train_idx, val_idx, test_idx

Notes:

- x may be NHWC or NCHW
- y may be integer labels with shape (N,) or one-hot labels with shape (N, K)

### Tabular datasets

Tabular workflows accept CSV or NPZ inputs.

Notes:

- The label column is selected in the UI for CSV inputs
- Validation and test split ratios are configurable in the UI

### Model inputs

- TensorFlow/Keras workflow: compiled .h5 models
- PyTorch workflow: .pt model packages supported by the validation path in [app.py](app.py)
- Tabular workflow: sklearn SVC loaded from .joblib or .pkl, or trained from the current dataset

## Installation

Use Python 3.10 or newer.

1. Create and activate a virtual environment
2. Install dependencies

   pip install -r requirement.txt

Note: the dependency file is named [requirement.txt](requirement.txt) in this repository.

## Quick Start

### Start the Gradio UI

Run from the project root:

python app.py

Then open the Gradio URL shown in the terminal.

### Start the FastAPI plus HTML UI

Run from the project root:

uvicorn fastapi_server:api --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000 in your browser.

The FastAPI server serves [index_Poison.html](index_Poison.html) at the root route and also exposes workflow and preview endpoints for the browser UI.

## Generated Outputs

Each execution creates a timestamped folder under [run](run).

Common outputs include:

- Environment and run metadata
- Attack artifacts such as poisoned indices and attack configuration
- Defense artifacts such as selected or dropped indices and defense-specific outputs
- Plots for metrics, ROC, retraining loss, rejection behavior, and defense effects
- Markdown and JSON reports
- A downloadable zip archive for the run

Depending on the workflow, the output may also include packaged defended models and saved poisoned sample previews.

## Sample Data and Fixture Generation

Example generators live under [sample_generator](sample_generator).

For example, to create a toy binary tabular dataset and matching SVC fixture:

python sample_generator/generate_svm_poison_fixture.py

This writes sample files under [assets/tabular](assets/tabular), including:

- a CSV dataset
- a fitted sklearn.svm.SVC model
- generation metadata in JSON format

## Notes and Limitations

- High-iteration attacks can take a long time to finish
- Attack success can be sensitive to preprocessing choices, feature-layer selection, and training initialization
- Some defense outcomes depend strongly on the realized poison fraction and the selected reject-rate targets
- PyTorch support depends on the model package being compatible with the current ART wrapper path
- The browser UI and Gradio UI share backend logic, so workflow behavior should stay aligned across both interfaces