# California Housing Price Prediction

Predicting the median house price of a district in California from things like income, location and number of rooms.

I did this project to practise a full machine learning workflow, from exploring the data to a trained model that can predict on new houses. I explored in notebooks first and then moved the final steps into Python files.

**Result:** random forest with a test RMSE of **49,359** and R² of **0.824**.

![Map of California coloured by house price](reports/figures/price_map.png)

## Dataset

20,640 districts from the 1990 California census, with 9 features and the target `median_house_value`. It is the version used in the book *Hands-On Machine Learning* by Aurélien Géron. The file is in `data/raw/housing.csv`.

Each row is a district, not a single house.

## What I found in the EDA

- **Income matters the most.** Its correlation with the house price is 0.69, and no other column comes close.
- **Location is next.** The median price inland is 108,500, compared to 215,000 - 234,000 for the three big coastal groups. The gap is still there when I compare districts with the same income level.
- **Prices are capped at 500,001.** 965 districts (4.7%) sit on that value, so their real price is unknown. Almost none of them are inland.
- **Missing values look random.** Only `total_bedrooms` has them (207 rows, 1%). I first thought they were grouped around Los Angeles, but that is just where most of the districts are.
- **Rooms, bedrooms, population and households repeat each other** (correlations from 0.86 to 0.98), and all four are very skewed.
- **Ratios say more than counts.** `bedrooms_per_room` has a correlation of -0.26 with the price, while `total_bedrooms` has 0.05.
- **Some districts are strange.** One has 7,460 people in 6 households. I kept these rows.
- **There are only 5 `ISLAND` districts**, so I would not trust any prediction there.

![Income against house price](reports/figures/income_vs_price.png)

The line at the top is the price cap.

## Preprocessing

Everything is in one scikit-learn pipeline, so training data and new data go through the same steps.

| Columns | Steps |
|---|---|
| rooms, bedrooms, population, households | fill missing with median → add 3 ratios → log → scale |
| longitude, latitude, age, income | fill missing with median → scale |
| ocean_proximity | fill missing with most common value → one-hot encoding |

The 3 ratios are rooms per household, bedrooms per room and people per household.

## Models

First I compared three models with 5-fold cross-validation on the training set, with the capped districts removed:

| Model | CV RMSE |
|---|---|
| Decision tree | 64,406 |
| Linear regression | 58,422 |
| Random forest | 45,719 |
| Random forest, `max_features=6` | 45,035 |

On the test set the first random forest got 53,248, clearly worse than in cross-validation. The reason was the capped districts. I had removed them from training, but they were still in the test set, and the model predicted them about 116,000 too low on average.

So I tested it: keeping the capped rows in training was better in all 5 folds. The final model keeps them and uses `max_features=6`.

| Test set | RMSE | MAE | R² |
|---|---|---|---|
| First version | 53,248 | 34,892 | 0.795 |
| **Final model** | **49,359** | **32,332** | **0.824** |

![Actual against predicted price](reports/figures/actual_vs_predicted.png)

The capped districts are still the weak point. The RMSE there is about 107,000, against 44,400 for the rest.

## Project structure

```
├── data/raw/housing.csv
├── notebooks/
│   ├── 01_housing_eda.ipynb
│   ├── 02_housing_preprocessing.ipynb
│   └── 03_housing_model_training.ipynb
├── reports/figures/
├── src/
│   ├── config.py               column names and paths
│   ├── data_loader.py
│   ├── feature_engineering.py  the ratio features
│   ├── preprocessing.py        impute, log, scale, encode
│   ├── pipeline.py             preprocessing + model
│   ├── train.py                train, evaluate and save
│   └── predict.py              load the model and predict
└── requirements.txt
```

## How to reproduce

I used Python 3.12. The dataset is already in the repo, and the split and the model use `random_state=42`, so with the versions in `requirements.txt` you should get the same numbers.

**1. Get the code and install the packages**

```
git clone <repo-url>
cd <repo-folder>
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows (PowerShell) or `source .venv/bin/activate` on Linux / Mac, then:

```
pip install -r requirements.txt
```

**2. Train the model** (from the project folder)

```
python -m src.train
```

It should print:

```
Test RMSE: 49,359
Test MAE: 32,332
Test R2: 0.824
```

This also saves the model in `models/`. It is not in the repo because the file is too big for GitHub.

**3. Predict a price**

```
python -m src.predict
```

It predicts one example district, with the number of bedrooms missing on purpose, and should print `Predicted price: $434,293`. To try other values, change the example in `src/predict.py`.

**4. Run the notebooks (optional)**

The notebooks import from `src/`, so the project folder has to be on the Python path.

Windows (PowerShell):

```powershell
$env:PYTHONPATH = (Get-Location).Path
jupyter notebook
```

Linux / Mac:

```bash
export PYTHONPATH=$(pwd)
jupyter notebook
```

Then open them in order (01, 02, 03) and use *Restart and Run All*. This also creates the charts in `reports/figures/` again.

## Mistakes that taught me something

- `ColumnTransformer` changes the order of the columns. I put the old column names back on the result, and for a while my `longitude` column was really the scaled bedrooms.
- Ratios have to be made before the log and scaling. Dividing two scaled numbers means nothing.
- I was looking at `X_train` after fitting and wondering why nothing had changed. The pipeline transforms a copy, the original stays the same.
- Removing the capped prices looked like cleaning, but it made the model worse on expensive districts.