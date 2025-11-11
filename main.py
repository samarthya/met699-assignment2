"""
Credit Card Data Analysis - Assignment 2 (MET699)

This script performs comprehensive statistical analysis on credit card application data.
The analysis includes:

Part I: Simple Linear Regression
- Explores the relationship between income and dependents
- Creates scatterplots with best-fit lines
- Calculates correlation coefficients and tests for significance
- Builds a simple linear regression model to predict income from dependents
- Analyzes residuals to identify prediction errors

Part II: Multiple Linear Regression
- Builds correlation matrices to identify multicollinearity
- Removes highly correlated variables to prevent multicollinearity issues
- Implements backward elimination to select significant predictors
- Creates a multiple linear regression model to predict income using multiple variables

The script partitions the data into training (60%) and validation (40%) sets using
a random seed based on the last 3 digits of the student's BU ID (750).

All visualizations are saved to the 'output' folder.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
import statsmodels.api as sm
from scipy import stats

# Create output directory if it doesn't exist
os.makedirs('output', exist_ok=True)

# set style for plots
sns.set_style("whitegrid")
# Using seed 750
seed_value = 750

# Set style for plots
plt.rcParams['figure.figsize'] = (10, 6)

print("CREDIT CARD DATA ANALYSIS")

# Read CreditCard.csv using pandas
print("\n2. Reading CreditCard.csv...")
df = pd.read_csv('data/CreditCard.csv')
print("File loaded successfully!")

# Describe the dataset
print("\n3. DATASET DESCRIPTION")
print("\nFirst few rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nDataset Shape:")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\nBasic Statistics:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# Count rows and columns in the dataframe
print("\n4. DATASET DIMENSIONS")
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")


# Partition data: 60% training, 40% validation (seed=750 from BU ID)
print("\n5. DATA PARTITIONING")
print(f"Using random seed: {seed_value}")

# Split into training (60%) and validation (40%)
# Split arrays or matrices into random train and test subsets.
train_df, val_df = train_test_split(df, test_size=0.4, random_state=seed_value)

# Print the size of the training and validation sets
print(f"\nTraining set size: {len(train_df)} rows ({len(train_df)/len(df)*100:.1f}%)")

# Print the size of the validation set
print(f"Validation set size: {len(val_df)} rows ({len(val_df)/len(df)*100:.1f}%)")

# Print the total size of the training  and validation sets
print(f"Total: {len(train_df) + len(val_df)} rows")

# Explain importance of data partitioning
print("\n6. WHY PARTITION DATA?")

print("""
Data partitioning is crucial because:
1. It prevents overfitting - by testing on unseen data, we can assess how well
   our model generalizes to new observations
2. It provides an unbiased evaluation - the validation set acts as a proxy for
   real-world performance
3. It helps detect data leakage - if we analyze the full dataset before splitting,
   we might inadvertently use information from the validation set
4. It allows for proper model selection - we can compare different models on
   the validation set without bias
5. It maintains statistical validity - random partitioning ensures both sets
   are representative of the population
""")


# PART I: SIMPLE LINEAR REGRESSION (Income vs Dependents)
print("\nPART I: SIMPLE LINEAR REGRESSION (Income vs Dependents)")

# Create scatterplot: income (y-axis) vs dependents (x-axis) with best-fit line
print("\n1. Creating scatterplot: Income vs Dependents")

plt.figure(figsize=(10, 6))
plt.scatter(train_df['dependents'], train_df['income'], alpha=0.5, s=50)
plt.xlabel('Dependents', fontsize=12)
plt.ylabel('Income (USD 10,000)', fontsize=12)
plt.title('Income vs Dependents (Training Set)', fontsize=14, fontweight='bold')

# Add best-fit line
z = np.polyfit(train_df['dependents'], train_df['income'], 1)
p = np.poly1d(z)

plt.plot(train_df['dependents'], p(train_df['dependents']), "r--",
         label=f'Best-fit line: y = {z[0]:.4f}x + {z[1]:.4f}', linewidth=2)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/income_vs_dependents.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'output/income_vs_dependents.png'")
plt.close()

# Interpret scatterplot: relationship between income and dependents
print("\n2. Interpretation of the scatterplot:")

# The scatterplot shows the relationship between income and dependents.
# The best-fit line helps visualize the trend. We'll analyze the correlation
# and statistical significance next.

# Calculate correlation between income and dependents; test significance
print("\n3. Correlation Analysis:")

# Calculate the correlation coefficient between income and dependents
correlation = train_df['income'].corr(train_df['dependents'])

# Print the correlation coefficient
print(f"Correlation coefficient: {correlation:.4f}")

# Determine strength
if abs(correlation) < 0.3:
    strength = "weak"
elif abs(correlation) < 0.7:
    strength = "moderate"
else:
    strength = "strong"

print(f"Strength: {strength}")

# Test for significance
n = len(train_df)

t_stat = correlation * np.sqrt(n - 2) / np.sqrt(1 - correlation**2)
p_value = 2 * (1 - stats.t.cdf(abs(t_stat), n - 2))

print(f"\nCorrelation significance test:")
print(f"t-statistic: {t_stat:.4f}")
print(f"p-value: {p_value:.6f}")

if p_value < 0.05:
    print("The correlation is statistically significant (p < 0.05)")
else:
    print("The correlation is NOT statistically significant (p >= 0.05)")

# Build simple linear regression: income ~ dependents
print("\n4. Simple Linear Regression Model:")
print("Model: Income = β₀ + β₁ * Dependents")

# Using statsmodels for detailed output
X = train_df[['dependents']]
X = sm.add_constant(X)  # Add intercept
y = train_df['income']

model = sm.OLS(y, X).fit()
print("\nModel Summary:")
print(model.summary())

# Extract coefficients
intercept = model.params['const']
slope = model.params['dependents']
print(f"\nIntercept (β₀): {intercept:.4f}")
print(f"Slope (β₁): {slope:.4f}")
print(f"R-squared: {model.rsquared:.4f}")

# Find minimum and maximum residual values
print("\n5. Residual Analysis:")
y_pred = model.predict(X)
residuals = y - y_pred

min_residual = residuals.min()
max_residual = residuals.max()

print(f"Minimum (most negative) residual: {min_residual:.4f}")
print(f"Maximum (most positive) residual: {max_residual:.4f}")

# Identify observation with highest residual; show actual vs predicted income
print("\n6. Observation with Highest Residual:")
max_residual_idx = residuals.idxmax()
max_residual_row = train_df.loc[max_residual_idx]
actual_income_max = max_residual_row['income']
predicted_income_max = y_pred[max_residual_idx]
residual_max = residuals[max_residual_idx]

print(f"Index: {max_residual_idx}")
print(f"Actual income: {actual_income_max:.4f}")
print(f"Predicted income: {predicted_income_max:.4f}")
print(f"Residual: {residual_max:.4f}")
print(
    f"Calculation: Residual = Actual - Predicted = {actual_income_max:.4f} - {predicted_income_max:.4f} = {residual_max:.4f}")

# Identify observation with lowest (most negative) residual; show actual vs predicted
print("\n7. Observation with Lowest (Most Negative) Residual:")
min_residual_idx = residuals.idxmin()
min_residual_row = train_df.loc[min_residual_idx]
actual_income_min = min_residual_row['income']
predicted_income_min = y_pred[min_residual_idx]
residual_min = residuals[min_residual_idx]

print(f"Index: {min_residual_idx}")
print(f"Actual income: {actual_income_min:.4f}")
print(f"Predicted income: {predicted_income_min:.4f}")
print(f"Residual: {residual_min:.4f}")
print(
    f"Calculation: Residual = Actual - Predicted = {actual_income_min:.4f} - {predicted_income_min:.4f} = {residual_min:.4f}")

# Discuss limitations: why dependents alone may not perfectly predict income
print("\n8. Why Dependents May Not Perfectly Predict Income:")
print("""
Dependents alone is likely insufficient to perfectly predict income because:

1. Income is influenced by many factors beyond dependents, including:
   - Education level and field of study
   - Occupation and industry
   - Years of experience
   - Geographic location
   - Career choices and opportunities

2. The relationship may be non-linear - having more dependents might motivate
   some to earn more, but could also limit career flexibility or require one
   parent to stay home, reducing household income.

3. Dependents is a count variable with limited range, while income has much
   greater variability. The model can only capture linear relationships.

4. There may be confounding variables - for example, age (which correlates
   with both dependents and income) or self-employment status.

5. The correlation we observed is relatively weak, suggesting dependents
   explains only a small portion of income variance.

A better model would include multiple predictors such as age, education,
occupation, location, and other relevant factors.
""")


# PART II: MULTIPLE LINEAR REGRESSION
print("\nPART II: MULTIPLE LINEAR REGRESSION")

# Build correlation matrix for all numerical predictor variables
print("\n1. Correlation Matrix for Numerical Variables:")

# Select numerical variables (exclude rownames and cat egorical variables)
numerical_vars = ['reports', 'age', 'income', 'share', 'expenditure',
                  'dependents', 'months', 'majorcards', 'active']

corr_matrix = train_df[numerical_vars].corr()

print("\nCorrelation Matrix:")
print(corr_matrix.round(4))

# Visualize correlation matrix
plt.figure(figsize=(12, 10))

sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm',
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})

plt.title('Correlation Matrix of Numerical Variables (Training Set)',
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('output/correlation_matrix.png', dpi=300, bbox_inches='tight')
print("\nCorrelation heatmap saved as 'output/correlation_matrix.png'")
plt.close()

# Check for multicollinearity issues (correlations > 0.7 or < -0.7)
print("\n2. Multicollinearity Analysis:")
print("Checking for correlations > 0.7 or < -0.7...")

high_corr_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        corr_val = corr_matrix.iloc[i, j]
        if abs(corr_val) > 0.7:
            high_corr_pairs.append((
                corr_matrix.columns[i],
                corr_matrix.columns[j],
                corr_val
            ))

if high_corr_pairs:
    print("\nHighly correlated variable pairs found:")
    for var1, var2, corr_val in high_corr_pairs:
        print(f"  {var1} <-> {var2}: {corr_val:.4f}")
else:
    print("No highly correlated pairs found (threshold: |r| > 0.7)")

# Remove highly correlated variables to prevent multicollinearity
print("\n3. Variable Removal Decision:")
print("Analyzing which variables to remove...")

# Check specific relationships
# share = expenditure / income, so these are mathematically related
if 'share' in numerical_vars and 'expenditure' in numerical_vars:
    share_expenditure_corr = train_df['share'].corr(train_df['expenditure'])
    print(f"\nshare vs expenditure correlation: {share_expenditure_corr:.4f}")

    # share is derived from expenditure and income, so we should remove it
    # to avoid multicollinearity
    if abs(share_expenditure_corr) > 0.7:
        print("Removing 'share' because it's derived from expenditure and income")
        numerical_vars.remove('share')
        removed_vars = ['share']
    else:
        removed_vars = []
else:
    removed_vars = []

# Check other high correlations
for var1, var2, corr_val in high_corr_pairs:
    if var1 not in removed_vars and var2 not in removed_vars:
        # Decide which to remove - typically remove the one with more missing
        # or less interpretable, or keep the more fundamental variable
        if var1 == 'share' or var2 == 'share':
            if 'share' not in removed_vars:
                print(f"Removing 'share' (derived variable)")
                if 'share' in numerical_vars:
                    numerical_vars.remove('share')
                removed_vars.append('share')
        elif var1 == 'expenditure' and var2 == 'income':
            # Keep income (our target), remove expenditure if it's highly correlated
            if 'expenditure' in numerical_vars:
                print(f"Removing 'expenditure' (highly correlated with income)")
                numerical_vars.remove('expenditure')
                removed_vars.append('expenditure')

if not removed_vars:
    print("No variables removed - no severe multicollinearity detected")
else:
    print(f"\nRemoved variables: {removed_vars}")
    print(
        f"Remaining predictor variables: {[v for v in numerical_vars if v != 'income']}")

# Explain rationale for variable removal decisions
print("\n4. Variable Removal Rationale:")
if removed_vars:
    print(f"""
Variables removed: {removed_vars}
Reasoning:
- 'share' is mathematically derived from expenditure and income (share = expenditure/income)
- Including derived variables creates perfect or near-perfect multicollinearity
- We keep the original variables (expenditure, income) as they are more interpretable
- Removing share prevents redundancy and improves model stability
""")
else:
    print("""
No variables were removed because:
- All correlations were below the 0.7 threshold
- Variables are sufficiently independent
- Each variable may contribute unique information to the model
""")

# Build multiple regression using backward elimination (automated function)
print("\n5. Backward Elimination Process:")
print("Building multiple regression model with backward elimination...")

# Prepare data - exclude income from predictors (it's our target)
predictor_vars = [v for v in numerical_vars if v != 'income']
print(f"Starting with predictors: {predictor_vars}")


def backward_elimination(X, y, significance_level=0.05):
    """
    Perform backward elimination to remove non-significant variables.

    Parameters:
    X: DataFrame with predictor variables
    y: Series with target variable
    significance_level: p-value threshold (default 0.05)

    Returns:
    Final model with only significant predictors
    """
    X_with_const = sm.add_constant(X)

    while True:
        model = sm.OLS(y, X_with_const).fit()

        # Get p-values (exclude intercept)
        p_values = model.pvalues.drop('const')

        # Find the highest p-value
        max_p_value = p_values.max()
        max_p_var = p_values.idxmax()

        if max_p_value > significance_level:
            print(
                f"  Removing '{max_p_var}' (p-value: {max_p_value:.4f} > {significance_level})")
            X = X.drop(columns=[max_p_var])
            X_with_const = sm.add_constant(X)
        else:
            print(
                f"  All remaining variables are significant (p < {significance_level})")
            break

    return model, X.columns.tolist()


# Prepare training data
X_train = train_df[predictor_vars].copy()
y_train = train_df['income'].copy()

print("\nBackward elimination steps:")
final_model, final_predictors = backward_elimination(X_train, y_train)

print(f"\nFinal predictors: {final_predictors}")

# Display summary of final multiple linear regression model
print("\n6. Final Multiple Linear Regression Model Summary:")

print(final_model.summary())

print("ANALYSIS COMPLETE")
