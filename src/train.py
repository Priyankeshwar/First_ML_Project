"""
Train a tiny model with a Small Sample size
Pipeline: 
CSV data -> train/test split -> Linear Regression -> R2 Scores -> Saved Model File
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Salary.csv"
MODEL_PATH = ROOT / "models" / "salary_model.joblib"


def load_data(path: Path | str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    features = df[["Year_of_Experience"]]
    target = df["Salary"]
    return features, target


def split_data(features: pd.DataFrame, target: pd.Series):
    return train_test_split(
        features,
        target,
        test_size=0.4,
        random_state=42,
    )


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate(model: LinearRegression, X: pd.DataFrame, y: pd.Series) -> float:
    predictions = model.predict(X)
    return float(r2_score(y, predictions))


def save_model(model: LinearRegression, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def print_report(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model: LinearRegression,
    train_r2: float,
    test_r2: float,
) -> None:
    print("=" * 60)
    print("Step 1 : Model Building")
    print("=" * 60)
    print("What Happened : ")
    print("1. Loaded a tiny CSV: Years of Experience -> Salary")
    print("2. Split into train (learn) and test (unseen check)")
    print("3. Fitted LinearRegression: salary = slope * years + intercept")
    print("4. Measured R2 on train and test")
    print("5. Saved the trained model to disk")
    print()
    print("Train Rows:")
    print(pd.concat([X_train, y_train], axis=1).sort_index().to_string(index=False))
    print()
    print("Test Rows (Model did not train on these):")
    print(pd.concat([X_test, y_test], axis=1).sort_index().to_string(index=False))
    print()
    print(f"Learned equation: Salary = {model.coef_[0]:.2f} * years + {model.intercept_:.2f}")
    print()
    print(f"Train R2 : {train_r2:.4f}")
    print(f"Test R2  : {test_r2:.4f}")
    print()
    print("R2 Meaning : ")
    print(" 1.0 = predictions match actual values perfectly")
    print(" 0.0 = Model is no better than predicting the mean")
    print("< 0.0 = Model is worse than predicting the mean")
    print()

    # Fixed: column name matches the fitted DataFrame
    sample_years = 8
    sample = pd.DataFrame({"Year_of_Experience": [sample_years]})
    predicted = model.predict(sample)[0]
    print(f"Sample prediction : {sample_years} years -> {predicted:.2f}")
    print()
    print(f"Saved Model : {MODEL_PATH}")
    print("=" * 60)


def main():
    features, target = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(features, target)
    model = train_model(X_train, y_train)
    train_r2 = evaluate(model, X_train, y_train)
    test_r2 = evaluate(model, X_test, y_test)
    save_model(model, MODEL_PATH)
    print_report(X_train, y_train, X_test, y_test, model, train_r2, test_r2)


if __name__ == "__main__":
    main()