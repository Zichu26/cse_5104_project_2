import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

df = pd.read_csv('heart_disease_multiclass.csv')

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

train_df = pd.concat([X_train, y_train], axis=1)
val_df = pd.concat([X_val, y_val], axis=1)

train_df.to_csv('multiclass_train.csv', index=False)
val_df.to_csv('multiclass_validation.csv', index=False)
