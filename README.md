# AgricPredict

AgricPredict links local farm systems, food insecurity, diet-related disease and economic distress for all 3,143 U.S. counties, predicts adult food insecurity for counties without CDC estimates, and lets planners compare budget allocation rules.

**Conceived and directed by Yetunde Khadijat Olaogun, MBA** (University of Kentucky). Built with a technical collaborator under her direction.

## Pages
Home · County map · County profiles · Double burden · Predictive model · Budget planner · Live food prices (BLS CPI, loaded in the browser) · Methods · About

## Data (all public)
- CDC PLACES, County Data (GIS Friendly Format), 2025 release
- USDA ERS Food Environment Atlas, 2025 data
- USDA ERS County Typology Codes, 2025 edition
- U.S. Bureau of Labor Statistics CPI (live)

## Reproduce
```
python agripredict_build_data.py PLACES.csv 2025-food-environment-atlas-data.zip erscountytypology2025edition.csv out/
```
This writes `site_data.json` (embedded in `index.html`), `county_table.csv`, `model_coefficients.csv`, `model_validation.csv` and `headline_numbers.txt`. Copies of the outputs are in `data/`.

## Model
Ridge regression on 30 standardized county predictors, trained on 2,299 counties with CDC food-insecurity estimates; 10-fold leave-states-out cross-validation R² = 0.914, mean absolute error = 1.29 percentage points.

## License
MIT. Data are U.S. government public data. AgricPredict is not affiliated with or endorsed by USDA, CDC or BLS.
