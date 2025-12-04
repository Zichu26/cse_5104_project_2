import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def plot_cv_results(cv_results, n_estimators_values, title, save_path):
    means = [cv_results[n]['mean'] for n in n_estimators_values]
    stds = [cv_results[n]['std'] for n in n_estimators_values]
    
    plt.figure(figsize=(10, 6))
    plt.errorbar(n_estimators_values, means, yerr=stds, marker='o', capsize=5, capthick=2,
                 linewidth=2, markersize=8, color='forestgreen')
    plt.xlabel('Number of Trees (n_estimators)', fontsize=12)
    plt.ylabel('Cross-Validation Accuracy', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xticks(n_estimators_values)
    plt.grid(True, alpha=0.3)
    
    best_n = n_estimators_values[np.argmax(means)]
    plt.axvline(x=best_n, color='red', linestyle='--', alpha=0.7, label=f'Best n_estimators={best_n}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {save_path}")


def plot_confusion_matrix(cm, classes, title, save_path):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap='Greens')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.colorbar()
    
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)
    
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=14)
    
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {save_path}")


def cross_validate_rf(X, y, n_estimators_values, n_folds=5, random_state=42):
    results = {}
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    
    for n_est in n_estimators_values:
        print(f"  Testing n_estimators={n_est}...")
        rf = RandomForestClassifier(n_estimators=n_est, max_depth=10, random_state=random_state)
        scores = cross_val_score(rf, X, y, cv=kf, scoring='accuracy')
        results[n_est] = {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'scores': scores.tolist()
        }
    
    return results


def run_rf_experiment_pca(train_path, val_path, problem_name, n_estimators_values, n_folds=5):
    """
    Run Random Forest experiment using pre-split PCA-reduced datasets.
    """
    print("\n" + "="*70)
    print(f"RANDOM FOREST EXPERIMENT (PCA): {problem_name}")
    print("="*70)
    
    # Load pre-split PCA datasets
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    X_train = train_df.iloc[:, :-1].values
    y_train = train_df.iloc[:, -1].values
    X_val = val_df.iloc[:, :-1].values
    y_val = val_df.iloc[:, -1].values
    
    print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features (PCA reduced)")
    print(f"Validation set: {X_val.shape[0]} samples, {X_val.shape[1]} features (PCA reduced)")
    print(f"Class distribution in training: {Counter(y_train)}")
    
    # Standardize PCA components
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Step 1: Perform k-fold cross validation
    print(f"\nPerforming {n_folds}-fold cross-validation...")
    cv_results = cross_validate_rf(X_train_scaled, y_train, n_estimators_values, n_folds=n_folds, random_state=42)
    
    print("\nCross-Validation Results:")
    print("-" * 50)
    for n in n_estimators_values:
        print(f"n_estimators={n:3d}: Mean Accuracy = {cv_results[n]['mean']:.4f} (+/- {cv_results[n]['std']:.4f})")
    
    # Find best n_estimators
    best_n = max(n_estimators_values, key=lambda n: cv_results[n]['mean'])
    print(f"\nBest n_estimators value: {best_n} with accuracy {cv_results[best_n]['mean']:.4f}")
    
    # Step 2: Visualize cross-validation results
    plot_cv_results(cv_results, n_estimators_values,
                    f'Random Forest Cross-Validation Results (PCA) - {problem_name}',
                    f'rf_pca_cv_{problem_name.lower().replace(" ", "_")}.png')
    
    # Step 3: Train on full training set with best n_estimators
    print(f"\nTraining final model with n_estimators={best_n}...")
    start_time = time.time()
    
    final_model = RandomForestClassifier(n_estimators=best_n, max_depth=10, random_state=42)
    final_model.fit(X_train_scaled, y_train)
    
    train_time = time.time() - start_time
    
    # Step 4: Predict on validation set
    start_time = time.time()
    y_pred = final_model.predict(X_val_scaled)
    predict_time = time.time() - start_time
    
    # Step 5: Report performance
    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_val, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_val, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_val, y_pred)
    
    print("\n" + "-"*50)
    print("FINAL VALIDATION RESULTS")
    print("-"*50)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f} (macro)")
    print(f"Recall:    {recall:.4f} (macro)")
    print(f"F1 Score:  {f1:.4f} (macro)")
    print(f"\nTraining time:   {train_time:.6f} seconds")
    print(f"Prediction time: {predict_time:.6f} seconds")
    
    print("\nConfusion Matrix:")
    print(cm)
    
    # Plot confusion matrix
    n_classes = len(np.unique(np.concatenate([y_train, y_val])))
    class_labels = [str(i) for i in range(n_classes)]
    plot_confusion_matrix(cm, class_labels,
                          f'Random Forest Confusion Matrix (PCA) - {problem_name}',
                          f'rf_pca_cm_{problem_name.lower().replace(" ", "_")}.png')
    
    return {
        'best_n_estimators': best_n,
        'cv_results': cv_results,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'train_time': train_time,
        'predict_time': predict_time
    }


if __name__ == "__main__":
    n_estimators_values = [50, 100, 150, 200, 250]
    n_folds = 5
    
    # Run for binary classification with PCA data
    binary_results = run_rf_experiment_pca(
        'binary_train_pca.csv',
        'binary_validation_pca.csv',
        'Binary Classification',
        n_estimators_values,
        n_folds
    )
    
    # Run for multi-class classification with PCA data
    multiclass_results = run_rf_experiment_pca(
        'multiclass_train_pca.csv',
        'multiclass_validation_pca.csv',
        'Multi-class Classification',
        n_estimators_values,
        n_folds
    )
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY - RANDOM FOREST WITH PCA DIMENSION REDUCTION")
    print("="*70)
    print(f"\nBinary Classification:")
    print(f"  Best n_estimators: {binary_results['best_n_estimators']}")
    print(f"  Validation Accuracy: {binary_results['accuracy']:.4f}")
    print(f"  Validation F1 Score: {binary_results['f1']:.4f}")
    
    print(f"\nMulti-class Classification:")
    print(f"  Best n_estimators: {multiclass_results['best_n_estimators']}")
    print(f"  Validation Accuracy: {multiclass_results['accuracy']:.4f}")
    print(f"  Validation F1 Score: {multiclass_results['f1']:.4f}")