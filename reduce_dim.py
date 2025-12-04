import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

print("="*70)
print("BINARY CLASSIFICATION - PCA DIMENSION REDUCTION")
print("="*70)

# Load training and validation sets
train_df = pd.read_csv('binary_train.csv')
val_df = pd.read_csv('binary_validation.csv')

X_train = train_df.iloc[:, :-1].values
y_train = train_df.iloc[:, -1].values
X_val = val_df.iloc[:, :-1].values
y_val = val_df.iloc[:, -1].values

print(f"Original number of features: {X_train.shape[1]}")

# Standardize features before PCA
scaler_binary = StandardScaler()
X_train_scaled = scaler_binary.fit_transform(X_train)
X_val_scaled = scaler_binary.transform(X_val)

# Apply PCA to reduce features from 13 to 6
n_components = 6
pca_binary = PCA(n_components=n_components)
X_train_pca = pca_binary.fit_transform(X_train_scaled)
X_val_pca = pca_binary.transform(X_val_scaled)

print(f"Reduced number of features: {X_train_pca.shape[1]}")
print(f"\nExplained variance ratio per component:")
for i, var in enumerate(pca_binary.explained_variance_ratio_):
    print(f"  PC{i+1}: {var:.4f} ({var*100:.2f}%)")
print(f"\nTotal variance explained: {sum(pca_binary.explained_variance_ratio_):.4f} ({sum(pca_binary.explained_variance_ratio_)*100:.2f}%)")

# Create new dataframes with PCA features
pca_columns = [f'PC{i+1}' for i in range(n_components)]

train_pca_df = pd.DataFrame(X_train_pca, columns=pca_columns)
train_pca_df['target'] = y_train

val_pca_df = pd.DataFrame(X_val_pca, columns=pca_columns)
val_pca_df['target'] = y_val

# Save to CSV files
train_pca_df.to_csv('binary_train_pca.csv', index=False)
val_pca_df.to_csv('binary_validation_pca.csv', index=False)

print(f"\nFiles saved:")
print(f"  Training set: binary_train_pca.csv ({train_pca_df.shape[0]} samples, {n_components} features)")
print(f"  Validation set: binary_validation_pca.csv ({val_pca_df.shape[0]} samples, {n_components} features)")

print("\n" + "="*70)
print("MULTI-CLASS CLASSIFICATION - PCA DIMENSION REDUCTION")
print("="*70)

# Load training and validation sets
train_df_mc = pd.read_csv('multiclass_train.csv')
val_df_mc = pd.read_csv('multiclass_validation.csv')

X_train_mc = train_df_mc.iloc[:, :-1].values
y_train_mc = train_df_mc.iloc[:, -1].values
X_val_mc = val_df_mc.iloc[:, :-1].values
y_val_mc = val_df_mc.iloc[:, -1].values

print(f"Original number of features: {X_train_mc.shape[1]}")

# Standardize features before PCA
scaler_mc = StandardScaler()
X_train_mc_scaled = scaler_mc.fit_transform(X_train_mc)
X_val_mc_scaled = scaler_mc.transform(X_val_mc)

# Apply PCA to reduce features from 13 to 6
pca_mc = PCA(n_components=n_components)
X_train_mc_pca = pca_mc.fit_transform(X_train_mc_scaled)
X_val_mc_pca = pca_mc.transform(X_val_mc_scaled)

print(f"Reduced number of features: {X_train_mc_pca.shape[1]}")
print(f"\nExplained variance ratio per component:")
for i, var in enumerate(pca_mc.explained_variance_ratio_):
    print(f"  PC{i+1}: {var:.4f} ({var*100:.2f}%)")
print(f"\nTotal variance explained: {sum(pca_mc.explained_variance_ratio_):.4f} ({sum(pca_mc.explained_variance_ratio_)*100:.2f}%)")

# Create new dataframes with PCA features
train_mc_pca_df = pd.DataFrame(X_train_mc_pca, columns=pca_columns)
train_mc_pca_df['target'] = y_train_mc

val_mc_pca_df = pd.DataFrame(X_val_mc_pca, columns=pca_columns)
val_mc_pca_df['target'] = y_val_mc

# Save to CSV files
train_mc_pca_df.to_csv('multiclass_train_pca.csv', index=False)
val_mc_pca_df.to_csv('multiclass_validation_pca.csv', index=False)

print(f"\nFiles saved:")
print(f"  Training set: multiclass_train_pca.csv ({train_mc_pca_df.shape[0]} samples, {n_components} features)")
print(f"  Validation set: multiclass_validation_pca.csv ({val_mc_pca_df.shape[0]} samples, {n_components} features)")

