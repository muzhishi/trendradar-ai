# TrendRadar AI

基于 AI 与数据分析的热点趋势预测平台。

本项目面向“中国国际大学生创新大赛（互联网+）”校赛 Demo 展示，定位为帮助自媒体创作者、融媒体运营人员进行热点发现、趋势分析、传播预测和内容创作辅助的 AI 数据分析平台。

## 一、项目简介

TrendRadar AI 不使用真实爬虫，而是通过模拟数据构建完整的数据分析流程：

1. 生成热点传播模拟数据。
2. 训练机器学习模型预测热点是否可能成为爆款。
3. 使用 Streamlit 搭建可视化网页。
4. 展示爆款概率、趋势曲线、情绪分析、传播建议、关键词排行。
5. 使用模板模拟 AI 生成短视频爆款标题。

## 二、安装方法

建议使用 Python 3.9 或更高版本。

```bash
pip install -r requirements.txt
```

## 三、运行方法

第一步：生成模拟数据。

```bash
python generate_data.py
```

第二步：训练机器学习模型。

```bash
python train_model.py
```

第三步：启动网页应用。

```bash
streamlit run app.py
```

浏览器打开 Streamlit 显示的本地地址，即可进入 TrendRadar AI 页面。

## 四、项目结构

```text
trendradar/
│
├── generate_data.py      # 生成 1000 条模拟热点数据
├── train_model.py        # 训练爆款预测模型并保存模型文件
├── app.py                # Streamlit 网页应用主程序
├── hotspot_data.csv      # 模拟热点数据，由 generate_data.py 自动生成
├── trend_model.pkl       # 训练后的模型文件，由 train_model.py 自动生成
├── requirements.txt      # 项目依赖库
├── README.md             # 项目说明文档
```

运行 `train_model.py` 后还会额外生成 `roc_curve.png`，用于查看模型 ROC 曲线。

## 五、功能介绍

### 1. 模拟数据生成

`generate_data.py` 会生成 1000 条热点数据，字段包括：

- `topic_id`：热点编号
- `theme_type`：主题类型
- `initial_heat_weibo`：微博初始热度
- `initial_heat_douyin`：抖音初始热度
- `sentiment_score`：情绪值
- `mainstream_media_weight`：主流媒体关注度
- `publish_hour`：发布时间
- `interaction_rate`：互动率
- `is_explosive`：是否爆款

### 2. 机器学习预测

`train_model.py` 使用 `LogisticRegression` 逻辑回归模型预测热点是否会成为爆款，并输出：

- Accuracy
- Confusion Matrix
- Classification Report
- ROC 曲线

### 3. Streamlit 可视化网页

`app.py` 提供蓝黑科技风网页界面，支持：

- 用户输入热点主题
- 爆款概率预测
- 热点趋势曲线
- 情绪分析结果
- 推荐发布时间
- AI 传播建议
- 热门关键词排行榜
- 柱状图、折线图、饼图等数据可视化

### 4. AI 爆款标题生成

项目不调用真实 API，而是通过模板组合模拟 AI 标题生成，输出：

- 情绪型标题
- 悬念型标题
- 冲突型标题

## 六、技术栈介绍

- Python：项目主语言，适合快速开发数据分析 Demo。
- pandas：用于数据生成、读取、清洗和统计分析。
- matplotlib：用于绘制柱状图、折线图、饼图和 ROC 曲线。
- scikit-learn：用于训练逻辑回归爆款预测模型。
- streamlit：用于快速搭建交互式数据分析网页。

## 七、适合比赛展示的亮点

- 项目结构简单，适合新手理解和二次修改。
- 数据、模型、网页、图表形成完整闭环。
- 不依赖真实爬虫和外部 API，答辩现场运行更稳定。
- 页面具有科技感，适合互联网+校赛路演展示。
