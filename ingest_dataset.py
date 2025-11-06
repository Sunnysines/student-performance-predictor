"""
Simple script to ingest a CSV/XLSX dataset into the project's ML model.
Run from the project root (where app.py is):

python ingest_dataset.py "C:\path\to\student_lifestyle_dataset.csv"

The script will load the dataset, call the model ingestion routine and print results.
"""
import sys
import pandas as pd
from models.predictor import RandomForestPredictor

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python ingest_dataset.py <path-to-csv-or-xlsx>')
        sys.exit(1)
    path = sys.argv[1]
    print('Loading', path)
    if path.lower().endswith('.csv'):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)

    predictor = RandomForestPredictor()
    result = predictor.ingest_external_dataset(df)
    print('Result:')
    import json
    print(json.dumps(result, indent=2))
    print('Model trained:', predictor.is_trained)
