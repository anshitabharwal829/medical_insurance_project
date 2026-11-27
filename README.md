# medical_insurance_project
this is my Medical Insurance charges project, done in my internship journey EDUNET

## Features
- Loads the bundled `insurance.csv`, or your own CSV with the same columns
- Filters by age, BMI, sex, smoker and region, with CSV download
- Interactive distributions, scatter plots and correlation heatmap
- Compares four regression models, with feature importance
- Single prediction with a typical range and "what if" scenarios
- Batch prediction from a CSV file

## Run
```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Test
```bash
pytest
```

## Files
- `app.py` - the Streamlit dashboard
- `model.py` - data cleaning, training and prediction
- `test_app.py` - tests
- `python_sklearn_regression.ipynb` - original exploration notebook
