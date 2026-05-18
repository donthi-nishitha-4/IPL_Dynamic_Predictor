import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

print("Loading IPL data...")
df = pd.read_csv("ipl_data.csv")

# Dropping categorical text data columns so the inputs remain strictly numeric
irrelevant = ['mid', 'date', 'venue', 'batting_team', 'bowling_team', 'batsman', 'bowler', 'striker', 'non-striker']
df.drop(irrelevant, axis=1, inplace=True)

X = df.drop('total', axis=1)
y = df['total']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=21)

print("Training Linear Regression model...")
lr = LinearRegression()
lr.fit(X_train, y_train)

print("Training Random ForestRegressor...")
# added n_jobs=-1 to utilize all CPU cores and speed up training drastically
rf = RandomForestRegressor(n_estimators=75, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

print("Training XGBoost (Extreme Gradient Boosting)...")
xgb = XGBRegressor(n_estimators=120, random_state=27)
xgb.fit(X_train, y_train)

print("Saving models to disk...")
with open('lr.pkl', 'wb') as f:
    pickle.dump(lr, f)

with open('rf.pkl', 'wb') as f:
    pickle.dump(rf, f)

with open('xgb.pkl', 'wb') as f:
    pickle.dump(xgb, f)

print("All models successfully trained and saved!")