import pandas as pd
import optuna
import shap
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# 读取数据
data = pd.read_excel('Higher-order River.xlsx')
mini_data = data.loc[:, ['CODMn', 'TP', 'T', 'ARSD', 'PAL', 'DIS_ESTR', 'RIV_LEN', 'HYD', 'RIV_ORD', 'Turb']]
features = ['CODMn', 'TP', 'T', 'ARSD', 'PAL', 'DIS_ESTR', 'RIV_LEN', 'HYD', 'RIV_ORD']
target = 'Turb'
X = data[features]
y = data[target]

# 划分训练集和测试集（单一固定划分）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 指定分类特征（'HYD' 和 'RIV_ORD' 为分类变量）
categorical_features = ['HYD', 'RIV_ORD']

def objective(trial):
    # 定义 CatBoostRegressor 的超参数搜索空间
    iterations = trial.suggest_int('iterations', 100, 500)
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
    
    # 在训练集上训练模型，并指定分类特征
    model.fit(X_train, y_train, cat_features=categorical_features)
    # 在测试集上进行预测，并计算 R²
    y_pred = model.predict(X_test)
    return r2_score(y_test, y_pred)

# 创建Optuna调优对象，目标为“最大化” R²
study = optuna.create_study(direction='maximize')
# 进行100次试验
study.optimize(objective, n_trials=100)

# 输出最佳试验结果和对应的超参数组合
print("最佳试验结果：")
best_trial = study.best_trial
print(f"  最大 R²: {best_trial.value:.4f}")
print("  最佳超参数组合:")
for key, value in best_trial.params.items():
    print(f"    {key}: {value}")

# 使用最佳超参数重新训练模型，并在测试集上进行最终评估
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
# 计算 R²
r2_val = r2_score(y_test, y_pred)
# 计算 Adjusted R²
n = len(y_test)       # 测试集样本数
p = len(features)     # 自变量个数
adj_r2 = 1 - (1 - r2_val) * (n - 1) / (n - p - 1)
# 计算RMSE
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

# 绘制 SHAP 散点图
shap.plots.scatter(shap_values[:, "CODMn"], dot_size=60, alpha=0, show=False)
# 获取散点数据并手动添加框线 CODMn
plt.scatter(
    shap_values[:, "CODMn"].data,  # x 数据
    shap_values[:, "CODMn"].values,  # y 数据
    s=320,  # 点的大小
    edgecolor="#404040",  # 边框颜色
    linewidth=0.7,  # 边框宽度
    facecolor="#0080FF",  # 点的填充颜色
    alpha=1  # 设置点的透明度（0=完全透明，1=完全不透明）
)
# 设置横纵坐标标签字体和大小
plt.xlabel("CODMn", fontsize=22, fontname="Times New Roman")  # 横坐标标签字体和大小
# 设置坐标轴数字字体和大小
plt.tick_params(axis='both', which='major', labelsize=22)  # 坐标轴数字字体大小
for label in plt.gca().get_xticklabels():  # 设置横坐标数字字体
    label.set_fontname("Times New Roman")
for label in plt.gca().get_yticklabels():  # 设置纵坐标数字字体
    label.set_fontname("Times New Roman")
#  显示图形
plt.show()

# 绘制 SHAP 散点图
shap.plots.scatter(shap_values[:, "TP"], dot_size=60, alpha=0, show=False)
# 获取散点数据并手动添加框线 TP
plt.scatter(
    shap_values[:, "TP"].data,  # x 数据
    shap_values[:, "TP"].values,  # y 数据
    s=320,  # 点的大小
    edgecolor="#404040",  # 边框颜色
    linewidth=0.7,  # 边框宽度
    facecolor="#0080FF",  # 点的填充颜色
    alpha=1  # 设置点的透明度（0=完全透明，1=完全不透明）
)
# 设置横纵坐标标签字体和大小
plt.xlabel("TP", fontsize=22, fontname="Times New Roman")  # 横坐标标签字体和大小
# 设置坐标轴数字字体和大小
plt.tick_params(axis='both', which='major', labelsize=22)  # 坐标轴数字字体大小
for label in plt.gca().get_xticklabels():  # 设置横坐标数字字体
    label.set_fontname("Times New Roman")
for label in plt.gca().get_yticklabels():  # 设置纵坐标数字字体
    label.set_fontname("Times New Roman")
#  显示图形
plt.show()


# 绘制 SHAP 散点图
shap.plots.scatter(shap_values[:, "T"], dot_size=60, alpha=0, show=False)
# 获取散点数据并手动添加框线 T
plt.scatter(
    shap_values[:, "T"].data,  # x 数据
    shap_values[:, "T"].values,  # y 数据
    s=320,  # 点的大小
    edgecolor="#404040",  # 边框颜色
    linewidth=0.7,  # 边框宽度
    facecolor="#0080FF",  # 点的填充颜色
    alpha=1  # 设置点的透明度（0=完全透明，1=完全不透明）
)
# 设置横纵坐标标签字体和大小
plt.xlabel("T", fontsize=22, fontname="Times New Roman")  # 横坐标标签字体和大小
# 设置坐标轴数字字体和大小
plt.tick_params(axis='both', which='major', labelsize=22)  # 坐标轴数字字体大小
for label in plt.gca().get_xticklabels():  # 设置横坐标数字字体
    label.set_fontname("Times New Roman")
for label in plt.gca().get_yticklabels():  # 设置纵坐标数字字体
    label.set_fontname("Times New Roman")
#  显示图形
plt.show()



# 绘制 SHAP 散点图
shap.plots.scatter(shap_values[:, "ARSD"], dot_size=60, alpha=0, show=False)
# 获取散点数据并手动添加框线 ARSD
plt.scatter(
    shap_values[:, "ARSD"].data,  # x 数据
    shap_values[:, "ARSD"].values,  # y 数据
    s=320,  # 点的大小
    edgecolor="#404040",  # 边框颜色
    linewidth=0.7,  # 边框宽度
    facecolor="#0080FF",  # 点的填充颜色
    alpha=1  # 设置点的透明度（0=完全透明，1=完全不透明）
)
# 设置横纵坐标标签字体和大小
plt.xlabel("ARSD", fontsize=22, fontname="Times New Roman")  # 横坐标标签字体和大小
# 设置坐标轴数字字体和大小
plt.tick_params(axis='both', which='major', labelsize=22)  # 坐标轴数字字体大小
for label in plt.gca().get_xticklabels():  # 设置横坐标数字字体
    label.set_fontname("Times New Roman")
for label in plt.gca().get_yticklabels():  # 设置纵坐标数字字体
    label.set_fontname("Times New Roman")
#  显示图形
plt.show()


# 绘制 SHAP 散点图
shap.plots.scatter(shap_values[:, "PAL"], dot_size=60, alpha=0, show=False)
# 获取散点数据并手动添加框线 NH3
plt.scatter(
    shap_values[:, "PAL"].data,  # x 数据
    shap_values[:, "PAL"].values,  # y 数据
    s=320,  # 点的大小
    edgecolor="#404040",  # 边框颜色
    linewidth=0.7,  # 边框宽度
    facecolor="#0080FF",  # 点的填充颜色
    alpha=1  # 设置点的透明度（0=完全透明，1=完全不透明）
)
# 设置横纵坐标标签字体和大小
plt.xlabel("PAL", fontsize=22, fontname="Times New Roman")  # 横坐标标签字体和大小
# 设置坐标轴数字字体和大小
plt.tick_params(axis='both', which='major', labelsize=22)  # 坐标轴数字字体大小
for label in plt.gca().get_xticklabels():  # 设置横坐标数字字体
    label.set_fontname("Times New Roman")
for label in plt.gca().get_yticklabels():  # 设置纵坐标数字字体
    label.set_fontname("Times New Roman")
#  显示图形
plt.show()


# 绘制 SHAP 散点图
shap.plots.scatter(shap_values[:, "DIS_ESTR"], dot_size=60, alpha=0, show=False)
# 获取散点数据并手动添加框线 DIS_ESTR
plt.scatter(
    shap_values[:, "DIS_ESTR"].data,  # x 数据
    shap_values[:, "DIS_ESTR"].values,  # y 数据
    s=320,  # 点的大小
    edgecolor="#404040",  # 边框颜色
    linewidth=0.7,  # 边框宽度
    facecolor="#0080FF",  # 点的填充颜色
    alpha=1  # 设置点的透明度（0=完全透明，1=完全不透明）
)
# 设置横纵坐标标签字体和大小
plt.xlabel("DIS_ESTR", fontsize=22, fontname="Times New Roman")  # 横坐标标签字体和大小
# 设置坐标轴数字字体和大小
plt.tick_params(axis='both', which='major', labelsize=22)  # 坐标轴数字字体大小
for label in plt.gca().get_xticklabels():  # 设置横坐标数字字体
    label.set_fontname("Times New Roman")
for label in plt.gca().get_yticklabels():  # 设置纵坐标数字字体
    label.set_fontname("Times New Roman")
#  显示图形
plt.show()


# 绘制 SHAP 散点图
shap.plots.scatter(shap_values[:, "RIV_LEN"], dot_size=60, alpha=0, show=False)
# 获取散点数据并手动添加框线 RIV_LEN
plt.scatter(
    shap_values[:, "RIV_LEN"].data,  # x 数据
    shap_values[:, "RIV_LEN"].values,  # y 数据
    s=320,  # 点的大小
    edgecolor="#404040",  # 边框颜色
    linewidth=0.7,  # 边框宽度
    facecolor="#0080FF",  # 点的填充颜色
    alpha=1  # 设置点的透明度（0=完全透明，1=完全不透明）
)
# 设置横纵坐标标签字体和大小
plt.xlabel("RIV_LEN", fontsize=22, fontname="Times New Roman")  # 横坐标标签字体和大小
# 设置坐标轴数字字体和大小
plt.tick_params(axis='both', which='major', labelsize=22)  # 坐标轴数字字体大小
for label in plt.gca().get_xticklabels():  # 设置横坐标数字字体
    label.set_fontname("Times New Roman")
for label in plt.gca().get_yticklabels():  # 设置纵坐标数字字体
    label.set_fontname("Times New Roman")
#  显示图形
plt.show()



# 绘制 SHAP 散点图
shap.plots.scatter(shap_values[:, "HYD"], dot_size=60, alpha=0, show=False)
# 获取散点数据并手动添加框线 T
plt.scatter(
    shap_values[:, "HYD"].data,  # x 数据
    shap_values[:, "HYD"].values,  # y 数据
    s=320,  # 点的大小
    edgecolor="#404040",  # 边框颜色
    linewidth=0.7,  # 边框宽度
    facecolor="#0080FF",  # 点的填充颜色
    alpha=1  # 设置点的透明度（0=完全透明，1=完全不透明）
)
# 设置横纵坐标标签字体和大小
plt.xlabel("HYD", fontsize=22, fontname="Times New Roman")  # 横坐标标签字体和大小
# 设置坐标轴数字字体和大小
plt.tick_params(axis='both', which='major', labelsize=22)  # 坐标轴数字字体大小
for label in plt.gca().get_xticklabels():  # 设置横坐标数字字体
    label.set_fontname("Times New Roman")
for label in plt.gca().get_yticklabels():  # 设置纵坐标数字字体
    label.set_fontname("Times New Roman")
#  显示图形
plt.show()



# 绘制 SHAP 散点图
shap.plots.scatter(shap_values[:, "RIV_ORD"], dot_size=60, alpha=0, show=False)
# 获取散点数据并手动添加框线 RIV_ORD
plt.scatter(
    shap_values[:, "RIV_ORD"].data,  # x 数据
    shap_values[:, "RIV_ORD"].values,  # y 数据
    s=320,  # 点的大小
    edgecolor="#404040",  # 边框颜色
    linewidth=0.7,  # 边框宽度
    facecolor="#0080FF",  # 点的填充颜色
    alpha=1  # 设置点的透明度（0=完全透明，1=完全不透明）
)
# 设置横纵坐标标签字体和大小
plt.xlabel("RIV_ORD", fontsize=22, fontname="Times New Roman")  # 横坐标标签字体和大小
# 设置坐标轴数字字体和大小
plt.tick_params(axis='both', which='major', labelsize=22)  # 坐标轴数字字体大小
for label in plt.gca().get_xticklabels():  # 设置横坐标数字字体
    label.set_fontname("Times New Roman")
for label in plt.gca().get_yticklabels():  # 设置纵坐标数字字体
    label.set_fontname("Times New Roman")
#  显示图形
plt.show()
