import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ==========================================
# 1. Dataset Loading
# ==========================================
# Ensure the dataset file is in your working directory
df = pd.read_csv("real_estate_listings_clean.csv")

print("=== INITIAL DATA PREVIEW ===")
print(df.head())

print("\n=== DATASET STRUCTURAL INFO ===")
df.info()

# ==========================================
# 2. Data Cleaning & Imputation
# ==========================================
missing_summary = df.isnull().sum().sort_values(ascending=False).to_frame(name='Missing Values')
print("\n=== MISSING VALUES BEFORE IMPUTATION ===")
print(missing_summary)

# Dynamically identify column types
num_cols_init = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols_init = df.select_dtypes(include=['object']).columns.tolist()

# Impute numerical missing values using the median
for col in num_cols_init:
    df[col] = df[col].fillna(df[col].median())

# Impute categorical missing values using the mode
for col in cat_cols_init:
    if not df[col].mode().empty:
        df[col] = df[col].fillna(df[col].mode()[0])

# ==========================================
# 3. Outlier Removal (IQR Method)
# ==========================================
def remove_outliers(dataframe, col):
    Q1 = dataframe[col].quantile(0.25)
    Q3 = dataframe[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return dataframe[(dataframe[col] >= lower) & (dataframe[col] <= upper)]

# Remove outliers from key numerical distributions if columns exist
for c in ['price', 'area', 'rooms']:
    if c in df.columns:
        df = remove_outliers(df, c)

# ==========================================
# 4. Exploratory Data Analysis (EDA)
# ==========================================
os.makedirs("plots", exist_ok=True)

# Plot 1: Target variable distribution
plt.figure()
sns.histplot(df['price'], kde=True)
plt.title("Price distribution")
plt.savefig("plots/1_price_distribution.png")
plt.close()

# Log transformation to fix target right-skewness
df['log_price'] = np.log1p(df['price'])

# Plot 2: Log-transformed target distribution
plt.figure()
sns.histplot(df['log_price'], kde=True)
plt.title("Log Price distribution")
plt.savefig("plots/2_log_price_distribution.png")
plt.close()

# Plot 3: Correlation matrix
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=False, cmap="coolwarm")
plt.title("Correlation matrix")
plt.savefig("plots/3_correlation_matrix.png")
plt.close()

# Plot 4: Area vs Price scatter plot
plt.figure()
sns.scatterplot(x=df['area'], y=df['price'])
plt.title("Area vs Price")
plt.savefig("plots/4_area_vs_price.png")
plt.close()

# ==========================================
# 5. Feature Engineering
# ==========================================
# Generate domain-specific features
df['building_age'] = 2026 - df['construction_year']
df['rooms_density'] = df['rooms'] / df['area']

# Explicit list of continuous variables that require standard scaling
cols_to_scale = ['area', 'rooms', 'level', 'building_age', 'rooms_density']

# ==========================================
# 6. Categorical Variable Encoding
# ==========================================
# Drop target columns and construction_year (to avoid perfect multicollinearity with age)
cols_to_drop = ['price', 'log_price', 'construction_year']
if 'price_per_area' in df.columns:
    cols_to_drop.append('price_per_area')

# One-Hot Encoding for text variables and zip codes
df = pd.get_dummies(df, columns=['energy', 'heating', 'zipcode'], drop_first=True, dtype=int)

# ==========================================
# 7. Features and Target Definition
# ==========================================
X = df.drop(columns=cols_to_drop)
X = X.select_dtypes(include=[np.number]) 
y = df['log_price']

# ==========================================
# 8. Train-Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================
# 9. Column Transformer for Selective Scaling
# ==========================================
# Apply StandardScaler ONLY to continuous features, leaving dummy columns (0/1) intact
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), [c for c in cols_to_scale if c in X.columns])
    ],
    remainder='passthrough'
)

# ==========================================
# 10. Model Training & Selection (via Pipeline)
# ==========================================
# 1. Linear Regression Pipeline
lr_pipeline = Pipeline([('preprocessor', preprocessor), ('model', LinearRegression())])
lr_pipeline.fit(X_train, y_train)
pred_lr = lr_pipeline.predict(X_test)

# 2. Ridge Regression Pipeline
ridge_pipeline = Pipeline([('preprocessor', preprocessor), ('model', Ridge(alpha=1.0))])
ridge_pipeline.fit(X_train, y_train)
pred_ridge = ridge_pipeline.predict(X_test)

# 3. Random Forest Base Pipeline
rf_pipeline = Pipeline([('preprocessor', preprocessor), ('model', RandomForestRegressor(random_state=42))])

# ==========================================
# Hyperparameter Tuning (Random Forest)
# ==========================================
# Use 'model__' prefix to route hyperparameters correctly through the pipeline step
param_grid = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [None, 10, 20]
}

grid = GridSearchCV(
    rf_pipeline,
    param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

grid.fit(X_train, y_train)
print("\nBest parameters found:", grid.best_params_)

best_pipeline_rf = grid.best_estimator_
pred_best_rf = best_pipeline_rf.predict(X_test)

# ==========================================
# 11. Performance Evaluation
# ==========================================
def get_metrics(y_true, y_pred, name):
    mae_log = mean_absolute_error(y_true, y_pred)
    rmse_log = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # Convert log error back to an approximate percentage error in real monetary terms
    pct_error = (np.expm1(mae_log)) * 100
    
    return [name, mae_log, rmse_log, r2, f"{pct_error:.1f}%"]

results = []
results.append(get_metrics(y_test, pred_lr, "Linear Regression"))
results.append(get_metrics(y_test, pred_ridge, "Ridge Regression"))
results.append(get_metrics(y_test, pred_best_rf, "Random Forest Tuned"))

results_df = pd.DataFrame(results, columns=["Model", "MAE (Log)", "RMSE (Log)", "R2", "Mean Error (%)"])

print("\n" + "="*55)
print("              MODEL PERFORMANCE COMPARISON")
print("="*55)
print(results_df.to_string(index=False))

# ==========================================
# 12. Robust Validation (Cross-Validation)
# ==========================================
print("\nRunning Robust Cross-Validation via Pipeline...")
# Evaluate the tuned pipeline on the entire dataset to ensure zero data leakage
cv_scores = cross_val_score(best_pipeline_rf, X, y, cv=5, scoring='r2')

cv_df = pd.DataFrame({
    'Fold': [f'Fold {i+1}' for i in range(len(cv_scores))],
    'R2 Score': cv_scores
})
cv_df.loc[len(cv_df)] = ['MEAN', cv_scores.mean()]

print("\n" + "="*45)
print("     5-FOLD CROSS VALIDATION RESULTS (TUNED RF)")
print("="*45)
print(cv_df.to_string(index=False))

# ==========================================
# 13. Feature Importance Analysis
# ==========================================
# Extract feature importance metrics directly from the pipeline's estimator step
rf_model = best_pipeline_rf.named_steps['model']
importances = rf_model.feature_importances_

feat_imp = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\n" + "="*45)
print("         TOP 10 FEATURE IMPORTANCE")
print("="*45)
print(feat_imp.head(10).to_string(index=False))