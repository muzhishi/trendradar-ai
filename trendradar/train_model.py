"""
train_model.py
--------------------------------------------------
TrendRadar AI 的机器学习模型训练脚本。

功能：
1. 读取 generate_data.py 生成的 hotspot_data.csv。
2. 对 theme_type 主题类型进行独热编码。
3. 使用 LogisticRegression 逻辑回归模型预测“热点是否会成为爆款”。
4. 输出 Accuracy、混淆矩阵、分类报告。
5. 绘制并保存 ROC 曲线。
6. 将训练好的模型、标准化器、字段列表保存为 trend_model.pkl。

运行方式：
    python train_model.py
"""

import pickle

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_FILE = "hotspot_data.csv"
MODEL_FILE = "trend_model.pkl"
ROC_FILE = "roc_curve.png"


FEATURE_COLUMNS = [
    "theme_type",
    "initial_heat_weibo",
    "initial_heat_douyin",
    "sentiment_score",
    "mainstream_media_weight",
    "publish_hour",
    "interaction_rate",
]

TARGET_COLUMN = "is_explosive"


def set_chinese_font():
    """
    设置 matplotlib 中文字体。

    不同电脑安装的中文字体不同，因此这里提供多个候选字体。
    如果某个字体不存在，matplotlib 会自动尝试下一个字体。
    """
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Heiti TC",
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def load_and_encode_data():
    """
    读取数据并完成特征编码。

    机器学习模型不能直接识别“传统文化”“AI科技”这样的中文类别，
    所以需要使用 pd.get_dummies 将主题类型转换成 0/1 数值字段。
    """
    df = pd.read_csv(DATA_FILE)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # 独热编码示例：
    # theme_type=AI科技 会变成 theme_type_AI科技=1，其他主题字段为 0。
    X_encoded = pd.get_dummies(X, columns=["theme_type"])

    # 统一转换为 float，方便标准化和模型训练。
    X_encoded = X_encoded.astype(float)

    return X_encoded, y


def draw_roc_curve(y_test, y_score):
    """
    绘制 ROC 曲线。

    ROC 曲线用于观察模型在不同阈值下的分类能力。
    AUC 越接近 1，说明模型区分爆款与非爆款的能力越强。
    """
    fpr, tpr, _ = roc_curve(y_test, y_score)
    auc_value = roc_auc_score(y_test, y_score)

    plt.figure(figsize=(8, 6), facecolor="#07111f")
    ax = plt.gca()
    ax.set_facecolor("#07111f")
    ax.plot(fpr, tpr, color="#00d4ff", linewidth=2.5, label=f"AUC = {auc_value:.3f}")
    ax.plot([0, 1], [0, 1], color="#ffb000", linestyle="--", linewidth=1.5, label="随机预测")
    ax.set_title("TrendRadar AI 爆款预测 ROC 曲线", fontsize=15, color="white")
    ax.set_xlabel("假阳性率 FPR", color="white")
    ax.set_ylabel("真正率 TPR", color="white")
    ax.tick_params(colors="white")
    ax.grid(color="#1f3b57", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.legend()

    plt.tight_layout()
    plt.savefig(ROC_FILE, dpi=180, facecolor="#07111f")
    plt.close()

    print(f"ROC 曲线已保存为：{ROC_FILE}")


def main():
    """训练逻辑回归模型并保存结果。"""
    set_chinese_font()

    X, y = load_and_encode_data()

    # stratify=y 可以让训练集和测试集中的爆款比例基本一致。
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 逻辑回归对不同量纲比较敏感，因此对数值特征进行标准化。
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # LogisticRegression 是经典二分类模型，适合新手理解，也适合本项目 Demo。
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_score = model.predict_proba(X_test_scaled)[:, 1]

    print("模型训练完成")
    print("-" * 50)
    print(f"Accuracy：{accuracy_score(y_test, y_pred):.4f}")
    print("-" * 50)
    print("Confusion Matrix：")
    print(confusion_matrix(y_test, y_pred))
    print("-" * 50)
    print("Classification Report：")
    print(classification_report(y_test, y_pred, digits=4))

    draw_roc_curve(y_test, y_score)

    # 保存模型时，不只保存 model，也保存 scaler 和字段顺序。
    # 这样 app.py 做预测时，可以保证输入字段与训练时完全一致。
    model_bundle = {
        "model": model,
        "scaler": scaler,
        "feature_columns": list(X.columns),
    }

    with open(MODEL_FILE, "wb") as file:
        pickle.dump(model_bundle, file)

    print(f"模型已保存为：{MODEL_FILE}")


if __name__ == "__main__":
    main()
