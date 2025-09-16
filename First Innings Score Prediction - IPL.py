import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

# --- Load dataset ---
df = pd.read_csv('deliveries.csv')

# --- Data Cleaning ---
# Keeping only consistent teams
consistent_teams = [
    'Kolkata Knight Riders', 'Chennai Super Kings', 'Rajasthan Royals',
    'Mumbai Indians', 'Kings XI Punjab', 'Royal Challengers Bangalore',
    'Delhi Daredevils', 'Sunrisers Hyderabad'
]
df = df[(df['batting_team'].isin(consistent_teams)) & (df['bowling_team'].isin(consistent_teams))]

# Remove first 5 overs
df = df[df['overs'] >= 5]

# --- Feature Engineering ---
# Create cumulative runs and wickets per match-innings
df['runs'] = df.groupby(['match_id','inning'])['total_runs'].cumsum()
df['wickets'] = df.groupby(['match_id','inning'])['is_wicket'].cumsum()

# Runs & wickets in last 5 overs
df['runs_last_5'] = df.groupby(['match_id','inning'])['total_runs'].apply(lambda x: x.rolling(30, min_periods=1).sum())
df['wickets_in_prev_5'] = df.groupby(['match_id','inning'])['is_wicket'].apply(lambda x: x.rolling(30, min_periods=1).sum())

# Innings total (target variable)
innings_total = df.groupby(['match_id','inning'])['total_runs'].sum().reset_index().rename(columns={'total_runs':'total'})

# Merge back
merged_df = pd.merge(df, innings_total, on=['match_id','inning'])

# --- Encoding teams ---
encoded_df = pd.get_dummies(merged_df, columns=['batting_team','bowling_team'])

# Select features
features = [
    'batting_team_Chennai Super Kings', 'batting_team_Delhi Daredevils',
    'batting_team_Kings XI Punjab', 'batting_team_Kolkata Knight Riders',
    'batting_team_Mumbai Indians', 'batting_team_Rajasthan Royals',
    'batting_team_Royal Challengers Bangalore', 'batting_team_Sunrisers Hyderabad',
    'bowling_team_Chennai Super Kings', 'bowling_team_Delhi Daredevils',
    'bowling_team_Kings XI Punjab', 'bowling_team_Kolkata Knight Riders',
    'bowling_team_Mumbai Indians', 'bowling_team_Rajasthan Royals',
    'bowling_team_Royal Challengers Bangalore', 'bowling_team_Sunrisers Hyderabad',
    'overs','runs','wickets','runs_last_5','wickets_in_prev_5'
]

X = encoded_df[features]
y = encoded_df['total']

# --- Train-Test Split ---
# Since no date column, simple 80-20 split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Model Training ---
regressor = LinearRegression()
regressor.fit(X_train, y_train)

# --- Save Model ---
filename = 'first-innings-score-lr-model.pkl'
pickle.dump(regressor, open(filename, 'wb'))

print(f"✅ Model trained and saved as {filename}")
