# ML Studio

ML Studio is a local, interactive machine-learning workbench for exploring CSV datasets, identifying patterns, training and comparing models, analyzing feature importance, and experimenting with neural networks. It combines a React interface with a FastAPI and scikit-learn backend.

> ML Studio is designed for learning, prototyping, and exploratory analysis. It is not a production-ready model-serving platform.

## Table of Contents

- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [How It Works](#how-it-works)
- [Getting Started](#getting-started)
- [Running the Application](#running-the-application)
- [Using ML Studio](#using-ml-studio)
- [API Reference](#api-reference)
- [Model Details](#model-details)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## Key Features

### Dataset Management

- Upload CSV files from the browser.
- View row, column, missing-cell, and duplicate-row counts.
- Inspect column names, inferred data types, missing values, and unique values.
- Preview the first eight records in a sortable table.

### Exploratory Data Analysis

- Generate descriptive statistics for numeric columns.
- Detect outliers using the 1.5 x IQR rule.
- Calculate skewness.
- Review Pearson correlation matrices.
- Run K-Means clustering with 2 to 6 clusters and compare silhouette scores.

### Feature Analysis

- Automatically determine classification or regression based on the selected target.
- Measure feature importance with permutation importance.
- View the engineered feature names produced by preprocessing.

### Model Training

- Train the complete model set for the detected task or select individual models.
- Automatically identify the best model using three-fold cross-validation.
- View accuracy and weighted F1 for classification tasks.
- View R-squared and mean absolute error for regression tasks.
- Download a trained scikit-learn pipeline as a `.pkl` file.

### Deep Learning

- Configure a multilayer perceptron with a custom number of neurons per hidden layer.
- Train either `MLPClassifier` or `MLPRegressor`.
- Review test scores and the training-loss curve.

### AI Dataset Assistant

- Ask questions about the loaded dataset.
- Send column metadata and descriptive statistics to Anthropic Claude.
- Get explanations of dataset characteristics and machine-learning choices in plain language.

## Technology Stack

| Layer | Technology |
| --- | --- |
| Frontend | React 18, Vite 5, Tailwind CSS 3 |
| Backend | FastAPI, Uvicorn |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| Model serialization | joblib |
| AI assistant | Anthropic SDK |

## How It Works

1. The React frontend uploads a CSV file through `POST /api/upload`.
2. The FastAPI backend reads the dataset with pandas and stores it in process memory.
3. The frontend requests the data profile, analysis, feature importance, or model options.
4. The backend preprocesses numeric and categorical columns independently.
5. Numeric values are median-imputed and standardized.
6. Categorical values are converted with one-hot encoding.
7. The selected target is separated from the input features.
8. The backend uses 80% of the available rows for training and 20% for testing.
9. Classification versus regression is inferred from the target column.
10. The best trained pipeline can be downloaded for local reuse.

The frontend proxies `/api` requests to `http://localhost:8000` during development.

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Node.js 18 or newer
- npm
- Windows PowerShell or another command-line terminal

Verify the tools:

```powershell
python --version
node --version
npm --version
```

### 1. Open the Project

```powershell
cd C:\path\to\ml-studio
```

Replace the path with the location of this repository.

### 2. Set Up the Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Set Up the Frontend

Open a second terminal:

```powershell
cd C:\path\to\ml-studio\frontend
npm install
```

## Running the Application

### Start the Backend

From the `backend` directory:

```powershell
uvicorn main:app --reload
```

The API is available at:

- API: `http://localhost:8000`
- Interactive Swagger documentation: `http://localhost:8000/docs`
- ReDoc documentation: `http://localhost:8000/redoc`

### Start the Frontend

From the `frontend` directory:

```powershell
npm run dev
```

Open `http://localhost:5173` in your browser.

Keep both terminals running while using the application.

## Using ML Studio

### 1. Upload a Dataset

Open **Overview**, choose a CSV file, and upload it. The overview reports dataset health and displays a preview.

For reliable preprocessing:

- Include a header row.
- Use consistent values within categorical columns.
- Remove or repair malformed CSV syntax.
- Keep at least a few records per target class.

### 2. Explore the Dataset

Open **Analysis** and select **Analyse data** to view:

- Summary statistics
- Outlier counts
- Skewness
- Correlations
- K-Means silhouette scores

The analysis requires at least one numeric column.

### 3. Select a Target

Choose a target column on the **Features**, **Training**, or **Deep learning** page.

ML Studio uses this logic to detect the task:

- Numeric targets with more than 10 unique values are treated as regression.
- All other targets are treated as classification.

### 4. Analyze Feature Importance

Open **Features**, select a target, and run feature analysis. Permutation importance measures how much model performance decreases when a feature is shuffled.

### 5. Train Models

Open **Training** to:

- Automatically evaluate every model supported for the detected task.
- Select one or more individual models.
- Compare cross-validation and test scores.
- Download the best pipeline.

The backend ranks models by cross-validation score and stores the top pipeline as the downloadable model.

### 6. Experiment with Deep Learning

Open **Deep learning**, choose a target, enter hidden-layer sizes such as `64,32`, and train an MLP.

The `epochs` field is accepted by the API but the frontend sends the default value of 200; the backend also caps the MLP's `max_iter` value at 1000.

### 7. Use the Assistant

Open **Assistant** and ask a natural-language question. The assistant is optional and requires `ANTHROPIC_API_KEY`.

PowerShell:

```powershell
$env:ANTHROPIC_API_KEY="your-api-key"
cd backend
uvicorn main:app --reload
```

Command Prompt:

```bat
set ANTHROPIC_API_KEY=your-api-key
cd backend
uvicorn main:app --reload
```

The assistant sends column names, data types, and the first 4000 characters of descriptive statistics. It does not upload raw dataset records.

## API Reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/upload` | Upload a CSV dataset |
| `GET` | `/api/analysis` | Return summary, correlation, outlier, skewness, and clustering data |
| `GET` | `/api/models?target=<name>` | Return the task type and supported model names |
| `POST` | `/api/features` | Calculate permutation feature importance |
| `POST` | `/api/train` | Cross-validate and train selected or all compatible models |
| `GET` | `/api/download` | Download the best trained scikit-learn pipeline |
| `POST` | `/api/deep` | Train an MLP classifier or regressor |
| `POST` | `/api/ask` | Send dataset context and a question to Claude |

Request and response schemas can be inspected interactively in Swagger UI at `http://localhost:8000/docs`.

## Model Details

### Classification

- Logistic Regression
- KNN
- Support Vector Machine
- Gaussian Naive Bayes
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- AdaBoost
- MLPClassifier

### Regression

- Linear Regression
- Ridge
- Lasso
- KNN
- Support Vector Machine
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- AdaBoost
- MLPRegressor

### Preprocessing

- Target values with missing rows are removed.
- All-missing feature columns are removed.
- Numeric features use median imputation and standard scaling.
- Categorical features are converted to strings, then one-hot encoded.
- One-hot encoding keeps up to 20 categories per feature.
- Unknown categories are ignored during inference.
- Stratified train/test splitting is used for classification targets when each class has at least two records.

### Evaluation

- Cross-validation uses three folds.
- Classification cross-validation uses weighted F1.
- Regression cross-validation uses R-squared.
- Test metrics are not used to rank models.
- The test split is generated with a fixed random seed for reproducibility.

## Project Structure

```text
ml-studio/
├── backend/
│   ├── main.py             # FastAPI application and ML endpoints
│   └── requirements.txt    # Python dependencies
├── frontend/
│   ├── public/             # Static public assets
│   ├── src/
│   │   ├── App.jsx         # Application pages and API integration
│   │   ├── index.css       # Tailwind component styles
│   │   └── main.jsx        # React entry point
│   ├── index.html
│   ├── package.json
│   └── vite.config.js      # Vite and API proxy configuration
└── README.md
```

## Configuration

### Optional Environment Variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | Only for Assistant | Authenticates requests to Anthropic |

The application does not require database credentials or environment files for basic CSV analysis and model training.

## Limitations

- Only CSV uploads are supported.
- One dataset is stored in memory for the process.
- Uploading a new dataset replaces the previous dataset.
- Training data is randomly sampled to at most 5000 rows.
- Data and trained models are not persisted after the backend restarts.
- The backend is intended for a local, single-user workflow.
- The frontend does not support authentication or multi-user projects.
- Cross-validation and preprocessing can be expensive for wide or large datasets.
- Small datasets may not provide enough records for reliable cross-validation or train/test evaluation.
- A model downloaded as a pipeline includes preprocessing and requires compatible scikit-learn APIs when reused.
- The AI Assistant is a paid external API feature and can fail if the key or service is unavailable.

## Troubleshooting

### Frontend Cannot Reach the Backend

Confirm that Uvicorn is running on port 8000 and Vite is running on port 5173. Check `frontend/vite.config.js` and ensure the proxy target is `http://localhost:8000`.

### Port Is Already in Use

Stop the existing process or run the backend or frontend on another port:

```powershell
uvicorn main:app --reload --port 8001
npm run dev -- --port 5174
```

If you change the backend port, update the Vite proxy in `frontend/vite.config.js`.

### CSV Upload Fails

- Use a `.csv` file rather than Excel or another tabular format.
- Confirm the file has a header row.
- Open the file in a text editor to verify it is not malformed.
- Try UTF-8 encoding if the file contains special characters.

### Model Training Returns an Error

Common causes include:

- No usable feature columns
- Too little data for cross-validation
- A target with only one observation or class
- Extremely small or inconsistent datasets
- Unsupported values or invalid model configurations

Try removing the all-missing columns or choosing a target with enough distinct records.

### Assistant Is Not Working

Verify that `ANTHROPIC_API_KEY` is set in the same terminal used to start Uvicorn, then restart the backend.

### Python Packages Do Not Install

Use a clean virtual environment and confirm that `pip` is running inside it:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Keep changes focused and document them.
4. Add or update tests for behavioral changes.
5. Open a pull request with setup notes and verification steps.

Suggested improvements include test coverage, persistent datasets, authentication, Docker support, richer visualizations, and expanded model tuning.

## License

No license is currently specified in this repository. Add a license file before distributing or commercially using the project.
