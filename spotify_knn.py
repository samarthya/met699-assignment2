"""
Spotify KNN Classification Analysis - Assignment 2 (MET699)

This script uses K-Nearest Neighbors (KNN) classification to predict whether
a person named "George" will like a particular song based on its audio features.

The analysis workflow includes:

1. Data Loading and Selection
   - Loads the spotify_2023.csv dataset (953 most streamed songs in 2023)
   - Allows user to select a song of interest
   - Extracts audio features for the selected song

2. Data Preparation
   - Loads the spotify.csv dataset containing George's song preferences
   - Converts target variable to categorical (0 = not liked, 1 = liked)
   - Handles missing values by replacing with median
   - Converts percentage values to decimal format
   - Standardizes column names between datasets

3. Variable Selection
   - Partitions data into training (60%) and validation (40%) sets
   - Performs two-sample t-tests to identify variables that significantly
     differ between liked and not-liked songs
   - Removes non-significant variables to improve KNN performance

4. KNN Classification
   - Normalizes features using StandardScaler
   - Trains KNN model with k=7 to make initial prediction
   - Identifies k nearest neighbors and their outcomes
   - Finds optimal k-value using validation set accuracy
   - Re-runs prediction with optimal k-value

5. Results and Analysis
   - Displays prediction results and nearest neighbors
   - Creates visualization of k-value vs accuracy
   - Discusses limitations of using numeric features for music preference prediction

All visualizations are saved to the 'output' folder.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from scipy import stats

# Create output directory if it doesn't exist
os.makedirs('output', exist_ok=True)

print("SPOTIFY KNN CLASSIFICATION ANALYSIS")

# Read spotify_2023.csv dataset
print("\n1. Reading spotify_2023.csv...")

# Try different encodings
try:
    spotify_2023 = pd.read_csv('data/spotify_2023.csv', encoding='utf-8')
except UnicodeDecodeError:
    try:
        spotify_2023 = pd.read_csv('data/spotify_2023.csv', encoding='latin-1')
    except:
        spotify_2023 = pd.read_csv('data/spotify_2023.csv', encoding='iso-8859-1')
print(f"Dataset loaded: {len(spotify_2023)} songs")


# Browse and select a song from the dataset
print("\n2. Browsing songs in spotify_2023...")
print("\nFirst 20 songs:")

print(spotify_2023[['track_name', 'artist(s)_name']].head(20))

# Let's pick "Flowers" by Miley Cyrus (a popular song from 2023)
selected_song_name = "Flowers"
selected_artist = "Miley Cyrus"

# Report selected song and reason for selection
print(f"\n3. Selected Song: '{selected_song_name}' by {selected_artist}")
print("Reason: This is a well-known hit song from 2023 that many people enjoy.")

# Extract song characteristics: danceability, energy, speechiness, acousticness, liveness, valence, BPM
selected_song_row = spotify_2023[
    (spotify_2023['track_name'] == selected_song_name) &
    (spotify_2023['artist(s)_name'] == selected_artist)
]

if len(selected_song_row) == 0:
    # Try to find it with partial match
    selected_song_row = spotify_2023[
        spotify_2023['track_name'].str.contains(selected_song_name, case=False, na=False)
    ]
    if len(selected_song_row) > 0:
        selected_song_name = selected_song_row.iloc[0]['track_name']
        selected_artist = selected_song_row.iloc[0]['artist(s)_name']
        print(f"\nFound similar song: '{selected_song_name}' by {selected_artist}")

print("\n4. Song Characteristics:")
if len(selected_song_row) > 0:
    song_data = selected_song_row.iloc[0]
    print(f"  Danceability: {song_data['danceability_%']}%")
    print(f"  Energy: {song_data['energy_%']}%")
    print(f"  Speechiness: {song_data['speechiness_%']}%")
    print(f"  Acousticness: {song_data['acousticness_%']}%")
    print(f"  Liveness: {song_data['liveness_%']}%")
    print(f"  Valence: {song_data['valence_%']}%")
    print(f"  BPM: {song_data['bpm']}")
else:
    print("Song not found, selecting first song as example")
    selected_song_row = spotify_2023.head(1)
    song_data = selected_song_row.iloc[0]
    selected_song_name = song_data['track_name']
    selected_artist = song_data['artist(s)_name']
    print(f"\nUsing: '{selected_song_name}' by {selected_artist}")
    print(f"  Danceability: {song_data['danceability_%']}%")
    print(f"  Energy: {song_data['energy_%']}%")
    print(f"  Speechiness: {song_data['speechiness_%']}%")
    print(f"  Acousticness: {song_data['acousticness_%']}%")
    print(f"  Liveness: {song_data['liveness_%']}%")
    print(f"  Valence: {song_data['valence_%']}%")
    print(f"  BPM: {song_data['bpm']}")

# Extract song row and verify it's stored as a dataframe
print("\n5. Extracting selected song as dataframe...")
my_song_df = selected_song_row.copy()
print(f"Shape: {my_song_df.shape}")
print(f"Type: {type(my_song_df)}")
print("Song dataframe created successfully!")

# Read spotify.csv and display dataset description
print("\n6. Reading spotify.csv...")
# Try different encodings
try:
    spotify = pd.read_csv('data/spotify.csv', encoding='utf-8')
except UnicodeDecodeError:
    try:
        spotify = pd.read_csv('data/spotify.csv', encoding='latin-1')
    except:
        spotify = pd.read_csv('data/spotify.csv', encoding='iso-8859-1')
print(f"Dataset loaded: {len(spotify)} songs")

print("\nDataset Description:")
print(spotify.describe())

# Check target variable type and convert to categorical if needed
print("\n7. Examining target variable...")
print(f"Target variable type: {spotify['target'].dtype}")
print(f"Unique values: {spotify['target'].unique()}")

# Convert to categorical
spotify['target'] = spotify['target'].astype('category')
print(f"After conversion - Target variable type: {spotify['target'].dtype}")
print("Target is now categorical (0 = George did not like, 1 = George liked)")

# Count records for each unique target value
print("\n8. Target variable value counts:")
target_counts = spotify['target'].value_counts().sort_index()
for value, count in target_counts.items():
    print(f"  Target = {value}: {count} records")

# Check for missing values (NAs) and replace with median if found
print("\n9. Checking for missing values (NAs)...")
na_counts = spotify.isnull().sum()
print("\nMissing values per column:")
print(na_counts[na_counts > 0])

if na_counts.sum() > 0:
    print("\nReplacing NAs with median values...")
    for col in spotify.select_dtypes(include=[np.number]).columns:
        if spotify[col].isnull().sum() > 0:
            median_val = spotify[col].median()
            spotify[col].fillna(median_val, inplace=True)
            print(f"  {col}: replaced {na_counts[col]} NAs with median {median_val:.4f}")

    # Verify no NAs remain
    remaining_nas = spotify.isnull().sum().sum()
    print(f"\nRemaining NAs: {remaining_nas}")
else:
    print("No missing values found!")

# Convert percentage values to decimals (danceability, energy, speechiness, valence, acousticness, liveness)
print("\n10-11. Data Engineering: Converting percentages to decimals")

# For my_song_df (from spotify_2023)
print("\nConverting my_song_df percentages to decimals...")
percentage_cols_2023 = ['danceability_%', 'energy_%', 'speechiness_%',
                        'valence_%', 'acousticness_%', 'liveness_%']

for col in percentage_cols_2023:
    if col in my_song_df.columns:
        new_col = col.replace('_%', '')
        # Remove old percentage column and create decimal version
        my_song_df[new_col] = my_song_df[col] / 100.0
        my_song_df = my_song_df.drop(columns=[col])
        print(f"  {col} -> {new_col} (divided by 100)")

# Check spotify.csv - these should already be decimals, but let's verify
print("\nChecking spotify.csv format...")
spotify_sample = spotify[['danceability', 'energy', 'speechiness',
                          'valence', 'acousticness', 'liveness']].head()
print("Sample values (should be 0-1 range):")
print(spotify_sample)

# If any values are > 1, they need conversion
for col in ['danceability', 'energy', 'speechiness', 'valence', 'acousticness', 'liveness']:
    if col in spotify.columns:
        max_val = spotify[col].max()
        if max_val > 1:
            print(f"\nConverting {col} from percentage to decimal...")
            spotify[col] = spotify[col] / 100.0

# Rename columns to match spotify.csv format (bpm -> tempo, remove _% suffixes)
print("\n12. Renaming columns to match spotify.csv format...")

# Rename BPM to tempo in my_song_df
if 'bpm' in my_song_df.columns:
    my_song_df = my_song_df.rename(columns={'bpm': 'tempo'})
    print("  bpm -> tempo")

# Remove any duplicate columns (keep first occurrence)
my_song_df = my_song_df.loc[:, ~my_song_df.columns.duplicated()]

print("\nFinal my_song_df columns:", my_song_df.columns.tolist())
print("spotify.csv columns:", [col for col in spotify.columns if col in
      ['danceability', 'energy', 'speechiness', 'valence', 'acousticness', 'liveness', 'tempo']])

# Partition dataset: 60% training, 40% validation
print("\n13. Partitioning spotify.csv dataset")

# Use same seed as before (750)
train_df, val_df = train_test_split(spotify, test_size=0.4, random_state=750)

print(f"Training set: {len(train_df)} rows ({len(train_df)/len(spotify)*100:.1f}%)")
print(f"Validation set: {len(val_df)} rows ({len(val_df)/len(spotify)*100:.1f}%)")

# Perform two-sample t-tests: compare liked vs not-liked songs for 7 variables
print("\n14. Performing two-sample t-tests")

variables_to_test = ['danceability', 'tempo', 'energy', 'speechiness',
                     'valence', 'acousticness', 'liveness']

significant_vars = []
non_significant_vars = []

print("\nT-test results (comparing liked vs not liked):")
print("-" * 80)

for var in variables_to_test:
    if var not in train_df.columns:
        print(f"{var}: NOT FOUND in dataset")
        continue

    # Split into liked (1) and not liked (0)
    liked = train_df[train_df['target'] == 1][var]
    not_liked = train_df[train_df['target'] == 0][var]

    # Perform t-test
    t_stat, p_value = stats.ttest_ind(liked, not_liked)

    mean_liked = liked.mean()
    mean_not_liked = not_liked.mean()

    is_significant = p_value < 0.05
    significance_marker = "***" if is_significant else ""

    print(f"{var:15s}: t={t_stat:7.4f}, p={p_value:.6f} {significance_marker}")
    print(f"  Mean (liked=1): {mean_liked:.4f}, Mean (liked=0): {mean_not_liked:.4f}")

    if is_significant:
        significant_vars.append(var)
    else:
        non_significant_vars.append(var)


# Remove non-significant variables (p >= 0.05) from the dataset
print("\n15. Variable Selection Results")
print(f"Significant variables (p < 0.05): {significant_vars}")
print(f"Non-significant variables (will be removed): {non_significant_vars}")

# Explain why removing non-significant variables improves KNN performance
print("\n16. Why remove non-significant variables from KNN?")
print("""
In KNN classification, we measure distances between data points. If a variable
shows no significant difference between the two classes (liked vs not liked),
it adds noise to the distance calculation without providing useful information
for classification. This can actually hurt model performance by allowing
irrelevant features to influence the nearest neighbor selection. Removing
these variables helps the model focus on features that actually distinguish
between classes, leading to better predictions.
""")

# Normalize features using StandardScaler
print("\n17. Normalizing data using StandardScaler")


# Prepare features (only significant variables)
X_train = train_df[significant_vars].copy()
X_val = val_df[significant_vars].copy()
y_train = train_df['target'].copy()
y_val = val_df['target'].copy()

# Fit scaler on training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_train_scaled = pd.DataFrame(X_train_scaled, columns=significant_vars, index=X_train.index)

# Transform validation data
X_val_scaled = scaler.transform(X_val)
X_val_scaled = pd.DataFrame(X_val_scaled, columns=significant_vars, index=X_val.index)

print("Data normalized successfully!")
print(f"Training set shape: {X_train_scaled.shape}")
print(f"Validation set shape: {X_val_scaled.shape}")

# Predict song classification with k=7; identify 7 nearest neighbors
print("\n18. KNN Classification with k=7")


# Prepare my song data
my_song_features = []
for var in significant_vars:
    if var in my_song_df.columns:
        my_song_features.append(float(my_song_df[var].iloc[0]))
    else:
        # If missing, use median from training set
        median_val = float(train_df[var].median())
        my_song_features.append(median_val)
        print(f"Warning: {var} not found in my_song_df, using median: {median_val}")

my_song_array = np.array(my_song_features).reshape(1, -1)
my_song_scaled = scaler.transform(my_song_array)

# Train KNN with k=7
knn7 = KNeighborsClassifier(n_neighbors=7)
knn7.fit(X_train_scaled, y_train)

# Predict for my song
prediction_7 = knn7.predict(my_song_scaled)[0]
prediction_proba_7 = knn7.predict_proba(my_song_scaled)[0]

print(f"\nPrediction for '{selected_song_name}' by {selected_artist}:")
print(f"  Predicted outcome: {prediction_7} ({'George will LIKE it' if prediction_7 == 1 else 'George will NOT like it'})")
print(f"  Probability (liked): {prediction_proba_7[1]:.4f}")
print(f"  Probability (not liked): {prediction_proba_7[0]:.4f}")

# Find 7 nearest neighbors
distances, indices = knn7.kneighbors(my_song_scaled, n_neighbors=7)
nearest_neighbors = train_df.iloc[indices[0]]

print("\n7 Nearest Neighbors:")
print("-" * 80)
for i, (idx, neighbor) in enumerate(nearest_neighbors.iterrows(), 1):
    title = neighbor.get('song_title', 'N/A')
    artist = neighbor.get('artist', 'N/A')
    outcome = neighbor['target']
    outcome_text = "LIKED" if outcome == 1 else "NOT LIKED"
    distance = distances[0][i-1]
    print(f"{i}. {title} by {artist}")
    print(f"   Outcome: {outcome} ({outcome_text}), Distance: {distance:.4f}")

# Find optimal k-value using validation set accuracy
print("\n19. Finding optimal k-value using validation set")

k_values = range(1, 51)  # Test k from 1 to 50
accuracies = []

print("Testing k values from 1 to 50...")
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_val_scaled)
    accuracy = accuracy_score(y_val, y_pred)
    accuracies.append(accuracy)
    if k % 10 == 0 or k <= 5:
        print(f"  k={k:2d}: Accuracy = {accuracy:.4f}")

optimal_k = k_values[np.argmax(accuracies)]
optimal_accuracy = max(accuracies)

print(f"\nOptimal k: {optimal_k} (Accuracy: {optimal_accuracy:.4f})")

# Create scatterplot: k-values (x-axis) vs accuracy (y-axis)
print("\n20. Creating scatterplot: k-value vs Accuracy")
plt.figure(figsize=(12, 6))
plt.plot(k_values, accuracies, marker='o', linestyle='-', markersize=4)
plt.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal k={optimal_k}')
plt.xlabel('k-value', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('KNN Model Accuracy vs k-value (Validation Set)', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('output/knn_accuracy_plot.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'output/knn_accuracy_plot.png'")
plt.close()

# Re-run KNN with optimal k; compare results and list k-nearest neighbors
print("\n21. Re-running KNN with optimal k-value")

knn_optimal = KNeighborsClassifier(n_neighbors=optimal_k)
knn_optimal.fit(X_train_scaled, y_train)

prediction_optimal = knn_optimal.predict(my_song_scaled)[0]
prediction_proba_optimal = knn_optimal.predict_proba(my_song_scaled)[0]

print(f"\nPrediction for '{selected_song_name}' by {selected_artist} (k={optimal_k}):")
print(f"  Predicted outcome: {prediction_optimal} ({'George will LIKE it' if prediction_optimal == 1 else 'George will NOT like it'})")
print(f"  Probability (liked): {prediction_proba_optimal[1]:.4f}")
print(f"  Probability (not liked): {prediction_proba_optimal[0]:.4f}")

if prediction_optimal != prediction_7:
    print(f"\n  *** Result DIFFERENT from k=7 prediction! ***")
    print(f"  k=7 prediction: {prediction_7}")
    print(f"  k={optimal_k} prediction: {prediction_optimal}")
else:
    print(f"\n  Result is the SAME as k=7 prediction")

# Find optimal_k nearest neighbors
distances_opt, indices_opt = knn_optimal.kneighbors(my_song_scaled, n_neighbors=optimal_k)
nearest_neighbors_opt = train_df.iloc[indices_opt[0]]

print(f"\n{optimal_k} Nearest Neighbors (with optimal k):")
print("-" * 80)
for i, (idx, neighbor) in enumerate(nearest_neighbors_opt.iterrows(), 1):
    title = neighbor.get('song_title', 'N/A')
    artist = neighbor.get('artist', 'N/A')
    outcome = neighbor['target']
    outcome_text = "LIKED" if outcome == 1 else "NOT LIKED"
    distance = distances_opt[0][i-1]
    print(f"{i}. {title} by {artist}")
    print(f"   Outcome: {outcome} ({outcome_text}), Distance: {distance:.4f}")


# Discuss limitations of using numeric attributes for music preference prediction
print("\n22. Limitations of this Model")

print("""
Limitations of using numeric attributes to predict song preferences:

1. **Musical taste is subjective and complex**: Numeric features like danceability,
   energy, and tempo capture only technical aspects of music. They don't account
   for cultural context, personal memories, emotional associations, or the
   intangible "feel" of a song that often drives preferences.

2. **Missing contextual factors**: The model ignores important factors like:
   - Genre preferences (someone might love rock but hate country, regardless
     of numeric similarity)
   - Lyrical content and themes
   - Artist reputation and personal connections
   - Time period and nostalgia
   - Social influences and trends

3. **Over-reliance on technical features**: Two songs with similar numeric
   profiles might be completely different genres (e.g., electronic dance music
   vs. acoustic folk), and a person's preference for one doesn't guarantee
   preference for the other.

4. **Individual variation**: George's preferences are based on his unique
   taste, which may not generalize. The model assumes that songs with similar
   numeric features will have similar appeal, but this may not hold for
   individual listeners with specific preferences.

5. **Static model**: Musical tastes evolve over time, and the model doesn't
   account for changing preferences or mood-dependent choices.
""")


print("ANALYSIS COMPLETE")
