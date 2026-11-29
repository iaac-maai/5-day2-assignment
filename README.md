# Melbourne House Price Prediction

**Team:** Sindhuja Davuluri, Diego Alpizar, Breno Sader, Soumya Datta

**Course:** AI Methods I - Day 2: Supervised learning (IAAC MaAI 2026/27)

**Repository:** [iaac-maai/5-day2-assignment](https://github.com/iaac-maai/5-day2-assignment)  
**Hosted model:** [team5-melbourne-price-prediction on Hugging Face](https://huggingface.co/iaac-maai/team5-melbourne-price-prediction)

## Use case

The model gives Melbourne buyers and property agents a broad estimate for comparing similar properties during early research. It is a screening aid, not a valuation. A costly mistake would be underpricing a listing or making an offer based on an inaccurate estimate; the model is not intended for lending, investment, taxation, legal, or purchase decisions.

## Dataset

The notebooks use the [Melbourne Housing Market dataset on Kaggle](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market), a historical collection of Melbourne property records originally scraped from Domain.com.au. The source has 34,857 rows and 21 columns; the cleaned modelling table has 12,078 rows and 28 columns and covers February 2016 to March 2018. Kaggle lists the data licence as CC BY-NC-SA 4.0. The raw CSV is downloaded by the notebook and is not committed. The cleaned CSV is retained for reproducibility.

## Repository structure

```text
.
|-- data/
|   `-- melbourne_house_prices_clean.csv
|-- figures/
|-- models/
|   `-- README.md                     # Hugging Face model card source
|-- notebook/
|   |-- data_cleaning_and_EDA.ipynb
|   `-- supervised_learning.ipynb
|-- .gitignore
|-- LICENSE
|-- README.md
`-- requirements.txt
```

Model weight files are hosted on Hugging Face and are not stored in this repository.

## How to run

Use Python 3.12 from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter notebook notebook/data_cleaning_and_EDA.ipynb
```

Run the EDA notebook first; it downloads the Kaggle source if needed and writes the cleaned CSV. Then open `notebook/supervised_learning.ipynb` and run all cells. The supervised-learning notebook can also download the raw Kaggle CSV if it is absent. KaggleHub may require Kaggle credentials depending on access settings.

## Approach

The target is `log10(Price in AUD)`, which reduces the effect of the right-skewed price distribution. Numeric features are imputed with the training median and scaled where appropriate. `Postcode` is one-hot encoded; `Distance`, `Latitude`, `Longitude`, and `DistanceZone` provide additional location information. `Suburb`, `CouncilArea`, and `Regionname` are excluded from the model inputs. The notebook compares a baseline and six model families, then tunes a `HistGradientBoostingRegressor` with five-fold cross-validation.

## Results

R2 values are evaluated on the log10-price target. MAE is reported in AUD. For ordinary Linear Regression, exponentiating predictions overflows because the unregularized model is numerically unstable; its AUD MAE is therefore unavailable.

| Model | CV R2 (log10 price), mean +/- SD | CV MAE (AUD), mean +/- SD | Mean fit time per fold |
|---|---:|---:|---:|
| Baseline (mean) | -0.00 +/- 0.00 | 452,134 +/- 17,552 | 0.03 s |
| Linear Regression | -7.17e16 +/- 9.27e16 | Not finite | 0.09 s |
| Ridge | 0.80 +/- 0.01 | 201,481 +/- 5,470 | 0.07 s |
| KNN (k=10) | 0.80 +/- 0.01 | 208,306 +/- 7,128 | 0.03 s |
| Decision Tree | 0.77 +/- 0.02 | 221,743 +/- 11,173 | 0.10 s |
| Random Forest | 0.86 +/- 0.01 | 166,924 +/- 8,326 | 5.08 s |
| Gradient Boosting | 0.87 +/- 0.01 | 162,167 +/- 6,947 | 2.29 s |

On the held-out test set, the tuned Gradient Boosting model achieved **R2 = 0.891** on log10 price, **MAE = AUD 151,671**, **RMSE = AUD 252,604**, and **MAPE = 13.49%** after converting both predictions and actual values back to AUD. About **79.3%** of test properties were within 20% of their actual prices.

The top actual-price quintile (AUD 1.465M to 8.0M) had the largest dollar MAE (about AUD 331,932) and the highest MAPE (15.01%). The lowest quintile also had elevated MAPE (14.81%). These errors may support broad screening, but they are too large for setting an offer or listing price without a professional valuation.

Random Forest and Gradient Boosting have overlapping cross-validation variation: their mean R2 differs by 0.01 with standard deviations of 0.01. This run does not establish a meaningful accuracy advantage for Gradient Boosting. Its practical advantage here is speed: about 2.2 times faster per CV fold (2.29 s versus 5.08 s).

The model uses postcode, distance, coordinates, and distance zone to represent location. Jointly shuffling those location columns on the held-out set lowered R2 from 0.891 to -0.077 (mean over 10 shuffles), a drop of 0.969. The model relies heavily on location; this test measures model dependence, not a causal effect.

![Cross-validation model comparison and fit time](figures/03_regression_model_comparison.png)

![Final test-set price error diagnostics](figures/05_regression_test_results.png)

![Permutation feature importance](figures/06_house_feature_importance.png)

## Limitations

The training data covers historical Melbourne-area sales from 2016-2018 and is not a current market benchmark. The model may be less reliable for rare property types, unusual homes, or prices outside the training range. Missingness, scraping coverage, and cleaning rules may bias the training sample. No uncertainty intervals are provided. This educational model is not suitable for high-stakes financial decisions.

## AI usage disclosure

ChatGPT/Codex assisted with repository cleanup, notebook error correction, metric conversion to AUD, and documentation updates. Claude was also listed as a tool used in the previous submission. Both notebooks were executed and their outputs checked against transformed test-price values. The team remains responsible for reviewing the code and conclusions.

## Licence

Repository code is licensed under the MIT License in [LICENSE](LICENSE). The dataset and its adaptations remain subject to Kaggle's CC BY-NC-SA 4.0 terms.
