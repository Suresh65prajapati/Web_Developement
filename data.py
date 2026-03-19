

"""
STUDENT SCORE PREDICTION - MACHINE LEARNING MODEL
Dataset: student_score_dataset.csv
Target: final_exam_score (Regression Problem)
"""

# ============================================
# 1. LIBRARIES IMPORT
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# TensorFlow / Keras for Neural Network
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("=" * 60)
print("STUDENT SCORE PREDICTION - MACHINE LEARNING MODEL")
print("=" * 60)

# ============================================
# 2. DATA LOADING & EXPLORATION
# ============================================
print("\n📁 STEP 1: Loading Dataset...")
try:
    df = pd.read_csv("D:\skill_lab\Skill_;ab_ml\C2\student_score_dataset.csv")
    print(f"✅ Dataset loaded successfully!")
    print(f"   Total Records: {len(df)}")
    print(f"   Total Features: {len(df.columns)}")
    print(f"   Features: {list(df.columns)}")
except FileNotFoundError:
    print("❌ ERROR: student_score_dataset.csv not found!")
    print("   Make sure the file is in the same folder as this script.")
    exit()

print("\n📊 STEP 2: Data Overview")
print("-" * 40)
print("First 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())

# ============================================
# 3. MISSING VALUES ANALYSIS
# ============================================
print("\n🔍 STEP 3: Missing Values Analysis")
print("-" * 40)
missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Values': missing_values,
    'Percentage': missing_percentage
})
print(missing_df[missing_df['Missing Values'] > 0])

# Visualize missing values
plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), yticklabels=False, cbar=True, cmap='viridis')
plt.title('Missing Values Heatmap')
plt.savefig('missing_values.png')
print("✅ Missing values visualization saved as 'missing_values.png'")

# ============================================
# 4. DATA PREPROCESSING
# ============================================
print("\n🛠️ STEP 4: Data Preprocessing")
print("-" * 40)

# Separate features and target
X = df.drop('final_exam_score', axis=1)
y = df['final_exam_score']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Handle missing values - using median imputation
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

print("\nAfter Imputation:")
print(f"Missing values in features: {X_imputed.isnull().sum().sum()}")

# ============================================
# 5. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================
print("\n📈 STEP 5: Exploratory Data Analysis")
print("-" * 40)

# Correlation analysis
plt.figure(figsize=(10, 8))
correlation_matrix = pd.concat([X_imputed, y.reset_index(drop=True)], axis=1).corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig('correlation_matrix.png')
print("✅ Correlation matrix saved as 'correlation_matrix.png'")

# Feature vs Target plots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
features = X_imputed.columns
for idx, feature in enumerate(features):
    row = idx // 3
    col = idx % 3
    axes[row, col].scatter(X_imputed[feature], y, alpha=0.6)
    axes[row, col].set_xlabel(feature)
    axes[row, col].set_ylabel('Final Exam Score')
    axes[row, col].set_title(f'{feature} vs Final Score')
    # Add trend line
    z = np.polyfit(X_imputed[feature], y, 1)
    p = np.poly1d(z)
    axes[row, col].plot(X_imputed[feature].sort_values(), 
                       p(X_imputed[feature].sort_values()), 
                       "r--", alpha=0.8)
plt.tight_layout()
plt.savefig('feature_relationships.png')
print("✅ Feature relationship plots saved as 'feature_relationships.png'")

# ============================================
# 6. TRAIN-TEST SPLIT & SCALING
# ============================================
print("\n✂️ STEP 6: Train-Test Split & Feature Scaling")
print("-" * 40)

X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set size: {len(X_train)} samples")
print(f"Test set size: {len(X_test)} samples")
print(f"Features after scaling: {X_train_scaled.shape[1]}")

# ============================================
# 7. MULTIPLE MODELS TRAINING & COMPARISON
# ============================================
print("\n🤖 STEP 7: Training Multiple ML Models")
print("-" * 40)

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=1.0),
    'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'KNN': KNeighborsRegressor(n_neighbors=5),
    'SVR': SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
}

results = []
trained_models = {}

for name, model in models.items():
    print(f"Training {name}...")
    
    # Train the model
    model.fit(X_train_scaled, y_train)
    trained_models[name] = model
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
    
    results.append({
        'Model': name,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2 Score': r2,
        'CV Mean R2': cv_scores.mean(),
        'CV Std': cv_scores.std()
    })
    
    print(f"   ✅ R² Score: {r2:.4f}, MAE: {mae:.2f}")

# Create results dataframe
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('R2 Score', ascending=False)

print("\n📊 Model Performance Comparison:")
print(results_df.to_string(index=False))

# Save results to CSV
results_df.to_csv('model_comparison.csv', index=False)
print("✅ Model comparison saved to 'model_comparison.csv'")

# Visualize model comparison
plt.figure(figsize=(12, 6))
models_names = results_df['Model']
r2_scores = results_df['R2 Score']
colors = ['green' if x > 0.8 else 'orange' if x > 0.6 else 'red' for x in r2_scores]
plt.barh(models_names, r2_scores, color=colors)
plt.xlabel('R² Score')
plt.title('Model Performance Comparison (Higher is Better)')
plt.xlim(0, 1)
for i, (name, score) in enumerate(zip(models_names, r2_scores)):
    plt.text(score + 0.01, i, f'{score:.3f}', va='center')
plt.tight_layout()
plt.savefig('model_comparison.png')
print("✅ Model comparison chart saved as 'model_comparison.png'")

# ============================================
# 8. BEST MODEL SELECTION & HYPERPARAMETER TUNING
# ============================================
print("\n🎯 STEP 8: Best Model Selection & Hyperparameter Tuning")
print("-" * 40)

best_model_name = results_df.iloc[0]['Model']
best_r2 = results_df.iloc[0]['R2 Score']
print(f"Best Model: {best_model_name} with R² Score = {best_r2:.4f}")

# Tune the best model (example with Random Forest if it's best)
if 'Random Forest' in best_model_name or best_r2 < 0.8:
    print("\nPerforming Hyperparameter Tuning for Random Forest...")
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    rf = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)
    
    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best CV Score: {grid_search.best_score_:.4f}")
    
    best_model = grid_search.best_estimator_
else:
    best_model = trained_models[best_model_name]

# ============================================
# 9. NEURAL NETWORK MODEL (TensorFlow/Keras)
# ============================================
print("\n🧠 STEP 9: Neural Network Model (Deep Learning)")
print("-" * 40)

# Build neural network
nn_model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=[X_train.shape[1]]),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dense(1)
])

nn_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Early stopping callback
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=50,
    restore_best_weights=True
)

# Train neural network
print("Training Neural Network...")
history = nn_model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=500,
    batch_size=4,
    callbacks=[early_stop],
    verbose=0
)

# Evaluate neural network
nn_pred = nn_model.predict(X_test_scaled).flatten()
nn_r2 = r2_score(y_test, nn_pred)
nn_mae = mean_absolute_error(y_test, nn_pred)

print(f"Neural Network - R² Score: {nn_r2:.4f}, MAE: {nn_mae:.2f}")

# Plot training history
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Neural Network Training History')

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Training MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.xlabel('Epochs')
plt.ylabel('MAE')
plt.legend()
plt.title('Neural Network MAE History')
plt.tight_layout()
plt.savefig('nn_training_history.png')
print("✅ Neural Network training history saved")

# ============================================
# 10. FEATURE IMPORTANCE ANALYSIS
# ============================================
print("\n🔬 STEP 10: Feature Importance Analysis")
print("-" * 40)

# For tree-based models
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': X_imputed.columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print("\nFeature Importance:")
    print(feature_importance_df)
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'])
    plt.xlabel('Importance')
    plt.title('Feature Importance Analysis')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("✅ Feature importance plot saved")
else:
    # For linear models, use coefficients
    if hasattr(best_model, 'coef_'):
        coef_df = pd.DataFrame({
            'Feature': X_imputed.columns,
            'Coefficient': best_model.coef_
        }).sort_values('Coefficient', ascending=False)
        print("\nModel Coefficients:")
        print(coef_df)

# ============================================
# 11. FINAL EVALUATION & PREDICTIONS
# ============================================
print("\n📝 STEP 11: Final Model Evaluation")
print("-" * 40)

# Get best model predictions
y_pred_best = best_model.predict(X_test_scaled)

# Calculate final metrics
final_mae = mean_absolute_error(y_test, y_pred_best)
final_mse = mean_squared_error(y_test, y_pred_best)
final_rmse = np.sqrt(final_mse)
final_r2 = r2_score(y_test, y_pred_best)

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   R² Score: {final_r2:.4f}")
print(f"   Mean Absolute Error: {final_mae:.2f}")
print(f"   Root Mean Square Error: {final_rmse:.2f}")
print(f"   Accuracy (approx): {final_r2*100:.1f}%")

# Actual vs Predicted plot
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_best, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Scores')
plt.ylabel('Predicted Scores')
plt.title(f'Actual vs Predicted - {best_model_name}\nR² = {final_r2:.3f}')
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
print("✅ Actual vs Predicted plot saved")

# Residual plot
plt.figure(figsize=(10, 6))
residuals = y_test - y_pred_best
plt.scatter(y_pred_best, residuals, alpha=0.7)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.tight_layout()
plt.savefig('residuals.png')
print("✅ Residual plot saved")

# ============================================
# 12. SAVE MODELS FOR DEPLOYMENT
# ============================================
print("\n💾 STEP 12: Saving Models for Deployment")
print("-" * 40)

import joblib

# Save traditional ML model
joblib.dump(best_model, 'best_ml_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(imputer, 'imputer.pkl')

# Save neural network model
nn_model.save('nn_model')

# Save feature names
feature_names = X_imputed.columns.tolist()
joblib.dump(feature_names, 'feature_names.pkl')

print("✅ Models saved successfully:")
print("   - best_ml_model.pkl (Best ML model)")
print("   - scaler.pkl (Feature scaler)")
print("   - imputer.pkl (Missing value imputer)")
print("   - nn_model/ (Neural network model)")
print("   - feature_names.pkl (Feature names)")

# ============================================
# 13. PREDICTION FUNCTION
# ============================================
print("\n🎯 STEP 13: Creating Prediction Function")
print("-" * 40)

def predict_student_score(study_hours, attendance, assignments, sleep, previous_score):
    """
    Predict final exam score for a new student
    """
    # Create input array
    new_data = np.array([[study_hours, attendance, assignments, sleep, previous_score]])
    
    # Impute if needed (though new data shouldn't have missing values)
    new_data_imputed = imputer.transform(new_data)
    
    # Scale the data
    new_data_scaled = scaler.transform(new_data_imputed)
    
    # Make prediction
    prediction = best_model.predict(new_data_scaled)
    
    return prediction[0]

# Test the prediction function
print("\n🔮 Sample Predictions:")
test_students = [
    (5, 75, 6, 7, 50),    # Average student
    (8, 95, 9, 8, 80),     # Topper student
    (2, 40, 2, 5, 30),     # Weak student
]

for study, att, assign, sleep, prev in test_students:
    pred = predict_student_score(study, att, assign, sleep, prev)
    print(f"Student (Study={study}h, Att={att}%, Assign={assign}, Sleep={sleep}h, Prev={prev})")
    print(f"   → Predicted Final Score: {pred:.1f}")

# ============================================
# 14. INTERACTIVE PREDICTION MODE
# ============================================
print("\n💬 STEP 14: Interactive Prediction Mode")
print("-" * 40)
print("Want to predict your own student's score?")
print("Run the prediction script separately with:")
print("   python predict_student.py")

# Create a separate prediction script
predict_script = """
# predict_student.py
import joblib
import numpy as np

# Load models
print("Loading models...")
best_model = joblib.load('best_ml_model.pkl')
scaler = joblib.load('scaler.pkl')
imputer = joblib.load('imputer.pkl')
feature_names = joblib.load('feature_names.pkl')
print("Models loaded successfully!\\n")

def get_student_input():
    print("Enter student details:")
    study_hours = float(input("Study hours per day (0-10): "))
    attendance = float(input("Attendance percentage (0-100): "))
    assignments = float(input("Assignments completed (0-10): "))
    sleep_hours = float(input("Sleep hours per day (0-10): "))
    previous_score = float(input("Previous exam score (0-100): "))
    
    return study_hours, attendance, assignments, sleep_hours, previous_score

def predict():
    study, att, assign, sleep, prev = get_student_input()
    
    new_data = np.array([[study, att, assign, sleep, prev]])
    new_data_imputed = imputer.transform(new_data)
    new_data_scaled = scaler.transform(new_data_imputed)
    
    prediction = best_model.predict(new_data_scaled)[0]
    
    print(f"\\n📊 PREDICTED FINAL EXAM SCORE: {prediction:.1f}")
    
    # Grade prediction
    if prediction >= 75:
        grade = "A (Excellent)"
    elif prediction >= 60:
        grade = "B (Good)"
    elif prediction >= 45:
        grade = "C (Average)"
    else:
        grade = "D (Needs Improvement)"
    
    print(f"📝 Predicted Grade: {grade}")

if __name__ == "__main__":
    predict()
"""

with open('predict_student.py', 'w') as f:
    f.write(predict_script)
print("✅ Created 'predict_student.py' for interactive predictions")

# ============================================
# 15. FINAL REPORT
# ============================================
print("\n" + "=" * 60)
print("✅✅✅ PROJECT COMPLETED SUCCESSFULLY ✅✅✅")
print("=" * 60)
print("\n📋 FILES GENERATED:")
print("   1. correlation_matrix.png - Feature correlation heatmap")
print("   2. feature_relationships.png - Feature vs Target plots")
print("   3. model_comparison.csv - All models performance comparison")
print("   4. model_comparison.png - Model performance chart")
print("   5. nn_training_history.png - Neural network training history")
print("   6. actual_vs_predicted.png - Best model predictions")
print("   7. residuals.png - Residual analysis plot")
print("   8. feature_importance.png - Feature importance analysis")
print("   9. missing_values.png - Missing values visualization")
print("   10. best_ml_model.pkl - Best ML model (saved)")
print("   11. scaler.pkl - Feature scaler (saved)")
print("   12. imputer.pkl - Missing value imputer (saved)")
print("   13. nn_model/ - Neural network model (saved)")
print("   14. predict_student.py - Interactive prediction script")
print("\n🎯 BEST MODEL: {} (R² Score: {:.4f})".format(best_model_name, final_r2))
print("\n✨ THANK YOU FOR USING STUDENT SCORE PREDICTOR! ✨")