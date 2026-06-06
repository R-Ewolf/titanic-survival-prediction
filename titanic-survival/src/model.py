import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report, confusion_matrix

def load_data(path):
    df = pd.read_csv(path)
    print(f"Данные загружены: {df.shape[0]} строк, {df.shape[1]} столбцов.")
    return df

def prepare_features(df):
    df = df.drop(columns = ['PassengerId', 'Name', 'Ticket', 'Cabin'])

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    features = ["Pclass", "Sex", "Age", "Fare", "FamilySize", "IsAlone", "Embarked_Q", "Embarked_S"]

    X = df[features]
    y = df["Survived"]

    print(f"Признаки готовы: {X.shape[1]} столбцов, пропусков: {X.isnull().sum().sum()}")
    return X, y


def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size = 0.2, random_state = 42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)
    print("Модель обучена!")

    return model, X_train, X_test, y_train, y_test

def evalute_model(model, X, y, X_test, y_test):
    cv_scores = cross_val_score(model, X, y, cv=5)

    print(f"Accuracy  по каждому фолду: {cv_scores.round(3)}")
    print(f"Среднее: {cv_scores.mean():.2%}")
    print(f"Разброс: ±{cv_scores.std():.2%}")

    y_pred = model.predict(X_test)
    print(f"\подсчёт на тестовой выборке:")
    print(classification_report(y_test, y_pred,
                                target_names=['Погиб', 'Выжил']))

def plot_cofusion_matrix(model, X_test, y_test):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=['Погиб', 'Выжил'],
                yticklabels=['Погиб', 'Выжил'])

    plt.xlabel('Предсказано')
    plt.ylabel('Реально')
    plt.title('Матрица ошибок')
    plt.show()
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.show()
    print("График сохранён: confusion_matrix.png")

def plot_feature_importance(model, X):
    importances = pd.Series(
        model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=True)

    importances.plot(kind="barh", color="steelblue")
    plt.title("Важность признаков")
    plt.xlabel("Важность")
    plt.show()
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.show()
    print("График сохранён: feature_importance.png")

def predict_passenger(model):
    print("\n🚢 Предсказание выживаемости пассажира")
    print("─" * 40)

    # ── Вводим данные вручную ──────────────────
    pclass = int(input("Класс каюты (1, 2 или 3): "))
    sex    = input("Пол (male / female): ").strip().lower()
    age    = float(input("Возраст: "))
    fare   = float(input("Стоимость билета: "))
    sibsp  = int(input("Братья/сёстры/супруги на борту (0, 1, 2...): "))
    parch  = int(input("Родители/дети на борту (0, 1, 2...): "))
    embarked = input("Порт посадки (C, Q или S): ").strip().upper()

    # ── Кодируем так же как в prepare_features ─
    sex_encoded = 1 if sex == 'female' else 0

    family_size = sibsp + parch + 1
    is_alone    = 1 if family_size == 1 else 0

    embarked_q = 1 if embarked == 'Q' else 0
    embarked_s = 1 if embarked == 'S' else 0

    # ── Собираем в DataFrame ───────────────────
    passenger = pd.DataFrame([{
        'Pclass':     pclass,
        'Sex':        sex_encoded,
        'Age':        age,
        'Fare':       fare,
        'FamilySize': family_size,
        'IsAlone':    is_alone,
        'Embarked_Q': embarked_q,
        'Embarked_S': embarked_s
    }])

    prediction   = model.predict(passenger)[0]
    probability  = model.predict_proba(passenger)[0]

    print("\n📊 Результат:")
    print(f"  Вероятность выжить:  {probability[1]:.1%}")
    print(f"  Вероятность погибнуть: {probability[0]:.1%}")

    if prediction == 1:
        print(f"\n✅ Предсказание: ВЫЖИЛ")
    else:
        print(f"\n❌ Предсказание: ПОГИБ")


if __name__ == "__main__":

    df = load_data("../data/train.csv")

    X, y = prepare_features(df)

    model, X_train, X_test, y_train, y_test =  train_model(X, y)

    predict_passenger(model)

    evalute_model(model, X, y, X_test, y_test)

    plot_cofusion_matrix(model, X_test, y_test)
    plot_feature_importance(model, X)




















