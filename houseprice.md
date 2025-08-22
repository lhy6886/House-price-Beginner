```python
# pip install pandas scikit-learn
import pandas as pd
from sklearn.model_selection import train_test_split
# split training set into 80 % train and 20 % validation
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
# same as Titanic: impute + one-hot
from sklearn.ensemble import RandomForestRegressor
# regressor forest
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
# use MAE to measure the gap between predicted and true house prices
import numpy as np
# numerical library; not used here but harmless to keep

# 1. read data
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')
# 2. training set contains the 'SalePrice' column, test set does not; we need to predict
# train.csv has a column called SalePrice with true house prices for training the model.
# test.csv does not have this column; you will use the model to compute prices for these houses
# and upload the results to Kaggle for scoring.

# 2. simple features: all numeric columns + a few categorical columns
num_cols = train.select_dtypes(include=['int64','float64']).columns.drop('SalePrice')
# all numeric columns except SalePrice
cat_cols = ['MSZoning', 'Street', 'LotShape', 'LandContour']
# hand-picked 4 categories

X = train[num_cols + cat_cols]
# feature matrix
y = train['SalePrice']
# target
X_test = test[num_cols + cat_cols]

# 3. preprocessing + model
preprocess = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num_cols),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('ohe', OneHotEncoder(handle_unknown='ignore'))]),
               cat_cols)
    ])

model = Pipeline([
        ('prep', preprocess),
        ('reg',  RandomForestRegressor(n_estimators=100, random_state=42))
    ])
# same structure as Titanic

# 4. training
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)
print('MAE:', mean_absolute_error(y_valid, model.predict(X_valid)))
# print final MAE; smaller is better
# 5. prediction + submission
pred = model.predict(X_test)
# fit once more on the full training set X so the model learns everything
# before using model.predict() on new houses
submit = pd.DataFrame({'Id': test['Id'], 'SalePrice': pred})
submit.to_csv('submission_houseprices.csv', index=False)
print('House Prices baseline done!')
```