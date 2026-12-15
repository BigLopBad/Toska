# Toska | Weather Data Analysis & Machine Learning

Toska is a Python-based weather data analysis and machine learning project focused on exploring historical weather patterns and predicting short-term weather conditions in Tehran, Iran.

The project uses hourly historical weather data from 2025 to build and evaluate machine learning models for two prediction tasks:

- **Temperature Forecasting:** Predicting the temperature one hour ahead.
- **Weather Condition Classification:** Predicting the weather condition one hour ahead.

The project also includes exploratory data analysis, data visualization, feature engineering, and model evaluation.

---

## Project Objectives

- Analyze hourly weather patterns throughout 2025.
- Explore relationships between meteorological variables.
- Engineer time-based and prediction-target features.
- Build regression models for short-term temperature forecasting.
- Build classification models for next-hour weather condition prediction.
- Compare machine learning models against a simple baseline.

## Dataset

The project uses an hourly weather dataset for Tehran covering the period from January 1 to December 31, 2025.

| Property | Value |
|---|---|
| Location | Tehran, Iran |
| Time period | January–December 2025 |
| Total observations | 8,760 |
| Time interval | 1 hour |
| Number of features | 8 |

### Dataset Features

| Feature | Description |
|---|---|
| `time` | Observation timestamp |
| `temperature_2m` | Air temperature at 2 meters |
| `relative_humidity_2m` | Relative humidity |
| `pressure_msl` | Mean sea-level pressure |
| `cloud_cover` | Cloud cover percentage |
| `wind_speed_10m` | Wind speed at 10 meters |
| `precipitation` | Precipitation amount |
| `weather_code` | Weather condition code |

The dataset is stored in:

`data/raw/tehran_weather_2025.csv`

## Project Workflow

The project follows a structured machine learning workflow:

1. **Data Loading & Inspection**
   Load the dataset, validate required columns, inspect data types, and check for missing values and duplicate observations.

2. **Data Cleaning**
   Parse timestamps, convert numerical columns, remove duplicate records, and sort observations chronologically.

3. **Feature Engineering**
   Extract time-based features and construct next-hour prediction targets. Observations without a valid one-hour successor are excluded.

4. **Exploratory Data Analysis**
   Generate visualizations to investigate temperature distributions, weather patterns, and relationships between variables.

5. **Model Training**
   Train regression and classification models using a chronological train-test split.

6. **Model Evaluation**
   Compare model performance using appropriate regression and classification metrics.

## Machine Learning Models

### Regression

Target: `temperature_next_hour`

Models:
- Persistence Baseline
- Linear Regression
- Random Forest Regressor

Evaluation metrics:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### Classification

Target: `condition_next_hour`

Models:
- Logistic Regression
- Random Forest Classifier

Evaluation metrics:
- Accuracy
- Precision
- Recall
- Weighted F1-score
- Macro F1-score
- Confusion Matrix

## Results

The following results were obtained from the current model evaluation.

### Temperature Prediction

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence Baseline | 0.9383 | 1.2441 | 0.9649 |
| Linear Regression | 0.9201 | 1.2164 | 0.9664 |
| Random Forest | **0.5153** | **0.7102** | **0.9885** |

Random Forest achieved the lowest prediction error among the evaluated regression models.

### Weather Condition Classification

| Model | Accuracy | Weighted F1 | Macro F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.8459 | 0.8285 | **0.4057** |
| Random Forest | **0.8790** | **0.8654** | 0.3497 |

Although Random Forest achieved higher accuracy and weighted F1, its lower Macro F1 indicates weaker performance across the imbalanced weather classes.

This highlights the importance of evaluating classification models beyond accuracy alone.

## Visualizations

The project generates visual outputs, including:

- Temperature over time
- Temperature distribution
- Temperature versus humidity
- Correlation heatmap
- Actual versus predicted temperature
- Regression model comparison
- Classification model comparison
- Confusion matrices
- Random Forest feature importance

Generated plots are saved in:

`data/plots/`

## Project Structure

```text
Toska/
│
├── api/
│   └── weather_api.py
│
├── data/
│   ├── analysis/
│   │   └── cleaner.py
│   ├── plots/
│   ├── processed/
│   └── raw/
│       └── tehran_weather_2025.csv
│
├── features/
│   └── engineering.py
│
├── ml/
│   ├── classification.py
│   ├── evaluation.py
│   └── regression.py
│
├── visualization/
│   └── plots.py
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/BigLopBad/Toska.git
cd Toska
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```cmd
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the project

```bash
python main.py
```

After execution, evaluation results are displayed in the terminal and generated visualizations are saved in `data/plots/`.

## Limitations

- The current implementation focuses on one-hour-ahead prediction, not multi-day forecasting.
- The dataset represents a single geographic location and one calendar year.
- Weather condition classes are highly imbalanced, which affects the reliability of minority-class predictions.
- Model performance has not yet been validated across multiple years or geographic locations.
- The reported results should be interpreted as experimental evaluation, not guaranteed operational forecast accuracy.

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Requests

## Future Improvements

- Improve classification performance on rare weather conditions.
- Evaluate models using more extensive time-based validation.
- Experiment with additional forecasting approaches.
- Extend the dataset to multiple years and locations.
- Develop a user-facing weather prediction interface.

---

**Toska** is an experimental machine learning project exploring historical weather data analysis and short-term weather prediction.
