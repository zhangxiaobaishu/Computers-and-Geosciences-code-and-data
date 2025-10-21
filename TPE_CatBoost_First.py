import pandas as pd
import optuna
import shap
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# 读取数据
data = pd.read_excel('First-order River.xlsx')
features = ['Chla', 'CODMn', 'TP', 'RIV_LEN', 'RIV_ORD', 'DIS_ESTR', 'PAL', 'RIV_BR']
target = 'Turb'
X = data[features]
y = data[target]

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 指定分类特征（这里假设 'RIV_BR' 和 'RIV_ORD' 是分类变量）
categorical_features = ['RIV_BR', 'RIV_ORD']

def objective(trial):
    # 定义 CatBoostRegressor 的超参数搜索空间
    iterations = trial.suggest_int('iterations', 100, 1000)
    depth = trial.suggest_int('depth', 4, 10)
    learning_rate = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
    l2_leaf_reg = trial.suggest_float('l2_leaf_reg', 1, 10, log=True)
    
    # 构建 CatBoost 回归模型
    model = CatBoostRegressor(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        random_seed=42,
        verbose=0
    )
    
    # 在训练集上训练模型，指定分类特征
    model.fit(X_train, y_train, cat_features=categorical_features)
    # 在测试集上进行预测，并计算 R²
    y_pred = model.predict(X_test)
    return r2_score(y_test, y_pred)

# 创建Optuna调优对象，目标为“最大化” R²
study = optuna.create_study(direction='maximize')
# 进行100次试验（可根据需要调整试验次数）
study.optimize(objective, n_trials=100)

# 输出最佳试验结果和对应的超参数组合
print("最佳试验结果：")
best_trial = study.best_trial
print(f"  最大 R²: {best_trial.value:.4f}")
print("  最佳超参数组合:")
for key, value in best_trial.params.items():
    print(f"    {key}: {value}")

# 使用最佳超参数重新训练模型，并指定分类变量
best_model = CatBoostRegressor(
    iterations=best_trial.params['iterations'],
    depth=best_trial.params['depth'],
    learning_rate=best_trial.params['learning_rate'],
    l2_leaf_reg=best_trial.params['l2_leaf_reg'],
    random_seed=42,
    verbose=0
)
best_model.fit(X_train, y_train, cat_features=categorical_features)
y_pred = best_model.predict(X_test)

# 计算 R² 和 Adjusted R²
r2_val = r2_score(y_test, y_pred)
n = len(y_test)       # 测试集样本数
p = len(features)     # 自变量个数，此处为8
adj_r2 = 1 - (1 - r2_val) * (n - 1) / (n - p - 1)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\n最终模型在测试集上的 R²: {r2_val:.4f}")
print(f"最终模型在测试集上的 Adjusted R²: {adj_r2:.4f}")
print(f"最终模型在测试集上的 RMSE: {rmse:.4f}")

# 计算训练集上的 SHAP 值
explainer = shap.Explainer(best_model)  # 使用 CatBoost 自带的 SHAP Explainer
shap_values = explainer(X_train)

# 绘制 SHAP beeswarm 图
shap.plots.beeswarm(shap_values)

# 绘制 Bar 图
shap.plots.bar(shap_values)