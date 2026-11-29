---
license: mit
library_name: sklearn
pipeline_tag: tabular-regression
tags:
- sklearn
- tabular-regression
- real-estate
- built-environment
- gradient-boosting
- melbourne
- ai-methods-1
- iaac-maai
metrics:
- r2
- mae
- mape
---

# Melbourne Housing Price Prediction

A scikit-learn pipeline with a tuned `HistGradientBoostingRegressor` for educational analysis of historical Melbourne property sale prices.

## Intended use

For students, architects, designers, buyers, and agents to explore broad price patterns or compare similar properties during early research. This is not a valuation product. It must not be used for lending, investment, taxation, legal decisions, listing/purchasing decisions, or other high-stakes financial use.

## Model details

| Field | Value |
|---|---|
| Task | Regression |
| Target | `log10(Price in AUD)` |
| Estimator | Tuned `HistGradientBoostingRegressor` |
| Preprocessing | Numeric median imputation and scaling; nominal imputation and one-hot encoding |
| Tuning | `GridSearchCV` with 5-fold CV over learning rate, max leaf nodes, and 300 iterations |
| Input columns | 19 model features |
| Random seed | 42 |
| Output | Predicted `log10` price; convert to AUD with `10 ** log_price` |

Location is represented by one-hot encoded `Postcode`, plus `Distance`, `Latitude`, `Longitude`, and derived `DistanceZone`. `Suburb`, `CouncilArea`, and `Regionname` are not model inputs. Jointly shuffling the location fields on the held-out data lowered R2 from 0.891 to -0.077, showing strong model dependence on location; this is not a causal effect.

## Dataset

[Melbourne Housing Market on Kaggle](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market), originally scraped from publicly available Domain.com.au results. The cleaned modelling data contains 12,078 of 34,857 raw rows and covers February 2016 to March 2018. Kaggle lists the dataset licence as CC BY-NC-SA 4.0; that licence applies to the dataset and adaptations.

## Evaluation

R2 is reported on the log10-price target. Test-set MAE, RMSE, and MAPE are calculated on prices after inverse-transforming both actual and predicted log values to AUD.

| Held-out test metric | Result |
|---|---:|
| R2 (log10 price) | 0.891 |
| MAE (AUD) | 151,671 |
| RMSE (AUD) | 252,604 |
| MAPE (price) | 13.49% |
| Within +/-20% of actual price | 79.3% |

The top actual-price quintile (AUD 1.465M to 8.0M) has the largest dollar MAE (about AUD 331,932) and the highest MAPE (15.01%). The lowest quintile also has elevated MAPE (14.81%). Model comparison shows Random Forest R2 = 0.86 +/- 0.01 and Gradient Boosting R2 = 0.87 +/- 0.01; their score variation overlaps. Gradient Boosting fit about 2.2 times faster in this run. Ordinary Linear Regression is unstable with correlated predictors and one-hot postcode categories, producing extreme negative R2 and non-finite inverse-transformed errors.

## Input features

The pipeline expects 19 columns produced by the preprocessing notebook: `Rooms`, `Distance`, `Postcode`, `Bedroom2`, `Bathroom`, `Car`, `Landsize`, `YearBuilt`, `Latitude`, `Longitude`, `Propertycount`, `SaleYear`, `SaleMonth`, `HouseAge`, `LandPerRoom`, `BathPerRoom`, `HasCarSpace`, `IsHouse`, and `DistanceZone`. `Price` is the target and is not an input.

## Use the hosted model

```python
import joblib
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="iaac-maai/team5-melbourne-price-prediction",
    filename="melbourne_house_gradient_boosting.joblib",
)
model = joblib.load(model_path)
log_price = model.predict(example)[0]
price_aud = 10 ** log_price
```

## Reproducibility

Source notebooks and run instructions: [GitHub repository](https://github.com/iaac-maai/5-day2-assignment). Run `notebook/data_cleaning_and_EDA.ipynb` first, then `notebook/supervised_learning.ipynb`. Dependencies are pinned in `requirements.txt`.

## Limitations

The data is historical and geographically limited. Performance may be weaker for unusual properties, rare categories, and price ranges poorly represented in the training data. Errors vary by actual-price range. The model does not account for current economic conditions or provide uncertainty intervals.

## Licence and repository

Model repository code is MIT licensed. Dataset rights remain with the dataset provider and CC BY-NC-SA 4.0 applies to the dataset and adaptations. Model weights are hosted here and are not committed to the GitHub repository.
