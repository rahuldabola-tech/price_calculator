import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

df = pd.read_csv("synthetic_dataset.csv")

# normalize columns
df.columns = df.columns.str.lower()

# remove missing target
df = df.dropna(subset=["price"])

x = df.drop(columns=["price"])
y = df["price"]

# Split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Column types
categorical_cols = x.select_dtypes(include=["object"]).columns.tolist()
numerical_cols = x.select_dtypes(include=["number"]).columns.tolist()

# Pipelines
numerical_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="mean")),
    ("scale", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
])

# Preprocessing
preprocessing = ColumnTransformer(
    transformers=[
        ("numbers", numerical_pipeline, numerical_cols),
        ("category", categorical_pipeline, categorical_cols)
    ]
)

# Model
regression = RandomForestRegressor(n_jobs=-1)

# Final pipeline
final_pipeline = make_pipeline(
    preprocessing,
    regression
)

# Train
final_pipeline.fit(x_train, y_train)

# Predict
y_predict = final_pipeline.predict(x_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_predict))
print("MSE:", mean_squared_error(y_test, y_predict))
print("R2:", r2_score(y_test, y_predict))
print(df.columns)
# Save model
joblib.dump(final_pipeline, "price_model.pkl")

print("Model trained and saved!")