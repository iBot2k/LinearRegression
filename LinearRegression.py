import pandas as pd
import numpy as np
import scipy.stats as stats


def linear_regression(X, y):
    X = np.hstack([np.ones((X.shape[0], 1)), X])  # Добавляем единичный столбец
    beta = np.linalg.pinv(X.T @ X) @ X.T @ y  # Решаем уравнение с псевдообратной

    y_pred = X @ beta  # Предсказания
    residuals = y - y_pred  # Остатки
    sigma_squared = (residuals.T @ residuals) / (X.shape[0] - X.shape[1])
    var_beta = np.diag(sigma_squared * np.linalg.inv(X.T @ X + np.eye(X.shape[1]) * 1e-10))
    se_beta = np.sqrt(var_beta)
    t_values = beta / se_beta
    p_values = [2 * (1 - stats.t.cdf(abs(tv), df=(X.shape[0] - X.shape[1]))) for tv in t_values]

    return beta, p_values


def check_excel_regression(file_path, sheet_name):
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    df = df.apply(pd.to_numeric, errors="coerce").dropna()

    y = df.iloc[:, 0].values  # Первая колонка - зависимая переменная
    X = df.iloc[:, 1:].values  # Остальные - независимые

    beta, p_values = linear_regression(X, y)

    print("Оценённые коэффициенты:")
    print(beta)
    print("p-values:")
    print(p_values)


# Укажи правильное имя листа
check_excel_regression("Регрессия.xlsx", sheet_name="TEST")