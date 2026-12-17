# Sales Prediction Studio

A Streamlit web app that predicts monthly sales from advertising spend, price, month and promotions, using a Linear Regression model built with scikit-learn. It turns the `SalesPrediction.ipynb` notebook into an interactive tool where you can run forecasts, test what-if scenarios, explore the data and review model quality.

## Features

| Tab | What it does |
|---|---|
| **Forecast** | Enter a scenario and get a sales estimate, a comparison with the historical average and the same month, and a breakdown of what makes up the forecast. |
| **What-if analysis** | Compare scenarios such as advertising ±10–20%, promotion on or off, and price ±5%. Shows predicted sales against advertising spend and across all 12 months. |
| **Data explorer** | Sales trend, outlier boxplot, correlation heatmap, and the cleaned dataset (downloadable as CSV). |
| **Model report** | MAE, MSE, RMSE, R² and Adjusted R², actual vs. predicted chart, residual plot, model coefficients and a cross-validation check. |

The app also warns you when an input is outside the range the model was trained on, because predictions there are unreliable.

## How the model works

The app repeats the notebook's pipeline exactly:

1. **Validate and clean:** check required columns, remove outliers in `Sales` with the 1.5 × IQR rule.
2. **Encode:** `Month` names to numbers (Jan = 1 ... Dec = 12), `Promotions` Yes/No to 1/0.
3. **Features and target:** `Advertising`, `Price`, `Month_Num`, `Promotions_Flag` predict `Sales`.
4. **Split:** 80% train, 20% test (`random_state=42`).
5. **Train:** `sklearn.linear_model.LinearRegression`.
6. **Evaluate:** MAE, MSE, RMSE, R² and Adjusted R² on the test set.

The model is trained when the app starts, so there is no model file to manage.

## Results (built-in sample data)

Measured on 6 held-out months from the 30-row dataset:

| Metric | Value |
|---|---|
| MAE | 321.93 |
| MSE | 116,025.996 |
| RMSE | 340.63 |
| R² | 0.996 |
| Adjusted R² | 0.98 |
| 5-fold cross-validated R² (all 30 rows) | about 0.997 |

Learned coefficients: Month about +571 per month, Promotion about +151, Price about +17.6 per ₹1, Advertising about +3.77 per ₹1.

## Limitations

- **Small dataset.** 30 rows means the 6-row test score is noisy, which is why the app also reports cross-validation.
- **Correlated inputs.** Advertising and month correlate at about 0.98, and price and sales at about 0.90. Individual coefficients are indicative only.
- **Price is not causal here.** Price and sales both rise over the year in this data, so the positive price effect reflects timing, not proof that raising price raises sales.
- **Stay inside the data range.** Advertising in the data runs from ₹5,000 to ₹9,100 and price from ₹118 to ₹151. Predictions outside these ranges are extrapolation.

## Getting started

### Requirements

- Python 3.9 or newer

### Install and run

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### Using your own data

The app looks for data in this order:

1. A CSV uploaded in the sidebar.
2. `sales_data.csv` in the same folder as `app.py`.
3. The 30-row sample built into the app.

Your CSV needs these columns:

| Column | Values |
|---|---|
| `Month` | Jan, Feb, ... Dec |
| `Advertising` | number |
| `Price` | number |
| `Promotions` | Yes or No |
| `Sales` | number |

At least 15 usable rows are needed to train and test the model.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository, with `app.py` and `requirements.txt` at the top level.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Choose **New app**, select your repository and branch, and set the main file path to `app.py`.
4. Click **Deploy**.

## Project structure

```
.
├── app.py                  # Streamlit app
├── requirements.txt        # Python dependencies
├── SalesPrediction.ipynb   # Original notebook (optional, for reference)
├── sales_data.csv          # Your dataset (optional, the app has a built-in sample)
└── .streamlit/
    └── config.toml         # Sky blue, lemon yellow and white theme
```

The `.streamlit/config.toml` file must sit in a folder named `.streamlit` next to `app.py`. Without it the app still runs, but widgets use Streamlit's default accent colour.

## Tech stack

Python, pandas, NumPy, scikit-learn, Plotly, Streamlit.

## Author

[Your Name] · [LinkedIn profile link]
