# 24-Hour Ontario Electricity Demand Forecasting & High-Demand Warnings

**SFWRTECH 4NN3 · Group 13 · Final Project**<br>
Irene Kwon · Carmen Whitton · Winston Martinez · Vibhuti Sahdev

This project forecasts Ontario's hourly electricity demand for the next 24 hours and issues a warning when a forecast hour exceeds a seasonal high-demand threshold. It compares three models:

- an LSTM;
- linear regression;
- an MLP.

It also tests two GenAI-suggested training changes:

- a learning-rate schedule;
- an asymmetric loss that penalizes under-prediction.

## Code

| Notebook | Contents |
|---|---|
| [Advanced model](source_code/4NN3_Advanced_Model_Group_13.ipynb) | LSTM tuning and the basic vs preprocessed comparison |
| [Baseline models](source_code/4NN3_Baseline_Model_Group_13.ipynb) | Linear regression, MLP and the model comparison |
| [GenAI-optimized](optimized_code/4NN3_GenAI_Optimized_Group13.ipynb) | Integrated, vectorized pipeline, plus the learning-rate schedule and asymmetric loss experiments |

Other folders:

- [`data_preprocessing/`](data_preprocessing/): the prepared datasets, the high-demand thresholds and the evaluation script.
- [`source_code/results/`](source_code/results/): predictions and results from the original notebooks.

## Results

Test set: 13,050 forecast origins, mid-2024 to 2025.

| Model | MAE (MW) | RMSE (MW) |
|---|---|---|
| Linear regression | 534.56 | 742.70 |
| MLP | 554.91 | 738.19 |
| **LSTM** (seed 100) | **517.67** | **705.71** |

LSTM training variants (mean of seeds 100–102, seasonal warnings):

| Variant | MAE (MW) | RMSE (MW) | Precision | Recall |
|---|---|---|---|---|
| Standard MSE | 511.9 | 699.2 | 83.9% | 78.3% |
| Learning-rate schedule | 508.6 | 696.1 | 84.0% | 78.4% |
| Asymmetric MSE (α = 2) | **494.8** | **680.5** | 79.8% | **85.4%** |

Preprocessing (standardization and sin/cos time encoding) reduced the LSTM's MAE from 2,047 MW to 512 MW.

## Methodology highlights

1. **No temporal leakage:**
   - The data is split chronologically: training (2016–2022), then validation, then test.
   - Standardization statistics and the 90th-percentile high-demand thresholds (global and seasonal) are computed from the training years only.
   - Input windows are built within each split and never cross a data gap or a split boundary.
   - Every input is available at the forecast origin. No future demand or weather is used; holiday flags are known in advance.
2. **Feature engineering:** 39 inputs per hour over a 24-hour history:
   - demand, temperature, humidity and wind;
   - demand 1, 24 and 168 hours earlier;
   - sin/cos encodings of hour, weekday and month;
   - weekend and holiday flags, and holiday flags for the next 24 hours.
3. **Model comparison:**
   - LSTM(64) → Dropout(0.2) → Dense(24), trained with Adam and early stopping.
   - It is compared against linear regression and an MLP on the same inputs and the same test origins.
4. **Peak-aware optimization:**
   - Standard MSE is compared with a learning-rate schedule (`ReduceLROnPlateau`) and an asymmetric MSE loss (α = 2).
   - The asymmetric loss penalizes under-prediction more heavily, to catch more high-demand hours.
   - Warnings are scored with precision, recall and F1.
5. **Reproducibility:**
   - LSTM results are averaged over seeds 100–102; the three-model comparison uses seed 100, which was selected before the test scores were evaluated.
   - The GenAI variants start from the same initial weights as the standard LSTM, so differences come from the change being tested.

**Data sources:** hourly demand from the [IESO](https://reports-public.ieso.ca/public/Demand/), Toronto weather from [Environment and Climate Change Canada](https://climate.weather.gc.ca/), and Ontario public holidays, for 2016–2025.

## How to run

The notebooks run in **Google Colab** and use TensorFlow/Keras, scikit-learn, NumPy, pandas and Matplotlib, which are all preinstalled in Colab. A GPU speeds up LSTM training.

Download the CSVs from [`data_preprocessing/`](data_preprocessing/), then run the notebooks in this order:

1. **Advanced model:** put both dataset CSVs in the root of your Google Drive. This notebook produces the LSTM predictions.
2. **Baseline models:** upload `ontario_preprocessed_2016_2025.csv` and `source_code/results/lstm_enhanced_predictions_seed100.csv` when prompted.
3. **GenAI-optimized:** upload `ontario_basic_2016_2025.csv` when prompted. It runs on its own: it builds the features, trains every model and saves all results.

## Team

| Member | Contribution |
|---|---|
| Irene Kwon | Data acquisition and preprocessing; high-demand threshold definition and forecast-evaluation script |
| Carmen Whitton | LSTM architecture design and hyperparameter tuning; raw vs preprocessed input comparison |
| Winston Martinez | Linear regression and MLP baselines; comparative evaluation against the LSTM |
| Vibhuti Sahdev | GenAI-assisted optimization and high-demand warning evaluation; pipeline integration |
