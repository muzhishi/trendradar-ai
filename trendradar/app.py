"""
app.py
--------------------------------------------------
TrendRadar AI Streamlit 网页应用。

页面功能：
1. 用户输入热点主题。
2. 系统加载训练好的模型 trend_model.pkl。
3. 根据模拟特征预测该热点成为爆款的概率。
4. 展示趋势分析、情绪分析、推荐发布时间、传播建议。
5. 展示柱状图、折线图、饼图等数据可视化。
6. 使用模板模拟 AI 生成短视频爆款标题。

运行方式：
    streamlit run app.py
"""

import math
import os
import pickle
import random

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


DATA_FILE = "hotspot_data.csv"
MODEL_FILE = "trend_model.pkl"

THEME_TYPES = ["传统文化", "科技创新", "社会民生", "青年成长", "教育学习", "AI科技"]

THEME_KEYWORDS = {
    "传统文化": ["国潮", "非遗", "文化自信", "传统节日", "东方美学", "博物馆"],
    "科技创新": ["硬科技", "机器人", "新能源", "智能制造", "产业升级", "未来生活"],
    "社会民生": ["城市服务", "公共议题", "就业", "消费", "健康", "社区"],
    "青年成长": ["大学生", "成长", "实习", "创业", "自我提升", "校园"],
    "教育学习": ["学习方法", "考试", "课程", "知识分享", "效率", "升学"],
    "AI科技": ["人工智能", "AIGC", "大模型", "AI工具", "智能体", "效率革命"],
}

RECOMMEND_HOURS = {
    "传统文化": [10, 19, 20],
    "科技创新": [9, 14, 20],
    "社会民生": [8, 12, 21],
    "青年成长": [12, 19, 22],
    "教育学习": [7, 19, 22],
    "AI科技": [9, 20, 21],
}


def set_page_style():
    """
    设置 Streamlit 页面样式。

    Streamlit 默认风格比较朴素，这里通过 CSS 调整为蓝黑科技风，
    更适合互联网+比赛现场展示。
    """
    st.set_page_config(
        page_title="TrendRadar AI",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 12% 12%, rgba(0, 212, 255, 0.18), transparent 28%),
                radial-gradient(circle at 88% 18%, rgba(38, 230, 128, 0.12), transparent 25%),
                linear-gradient(135deg, #050914 0%, #07111f 48%, #091827 100%);
            color: #eaf6ff;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #07111f 0%, #0a1b2d 100%);
            border-right: 1px solid rgba(0, 212, 255, 0.22);
        }
        [data-testid="stMetric"] {
            background: rgba(8, 24, 42, 0.82);
            border: 1px solid rgba(0, 212, 255, 0.22);
            border-radius: 8px;
            padding: 16px;
            box-shadow: 0 0 24px rgba(0, 212, 255, 0.08);
        }
        div.stButton > button {
            width: 100%;
            border: 1px solid rgba(0, 212, 255, 0.55);
            background: linear-gradient(90deg, #00a9ff 0%, #18d38d 100%);
            color: #02111f;
            font-weight: 700;
            border-radius: 8px;
            min-height: 44px;
        }
        div.stProgress > div > div > div > div {
            background: linear-gradient(90deg, #00d4ff 0%, #26e680 60%, #ffb000 100%);
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .section-title {
            color: #7ee7ff;
            font-size: 1.08rem;
            font-weight: 700;
            margin-top: 0.6rem;
            margin-bottom: 0.4rem;
        }
        .analysis-box {
            background: rgba(8, 24, 42, 0.72);
            border: 1px solid rgba(126, 231, 255, 0.2);
            border-radius: 8px;
            padding: 14px 16px;
            margin-bottom: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def set_chinese_font():
    """设置 matplotlib 中文字体，保证图表标题和坐标轴能正常显示中文。"""
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Heiti TC",
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
    ]
    plt.rcParams["axes.unicode_minus"] = False


@st.cache_data
def load_data():
    """读取模拟热点数据。使用缓存可以减少页面刷新时的重复读取。"""
    return pd.read_csv(DATA_FILE)


@st.cache_resource
def load_model():
    """加载训练好的模型文件。模型属于资源对象，因此使用 cache_resource。"""
    with open(MODEL_FILE, "rb") as file:
        return pickle.load(file)


def infer_theme_type(user_topic):
    """
    根据用户输入的文字推断主题类型。

    为了让 Demo 更自然，用户既可以输入“AI科技”，也可以输入
    “人工智能学习”“非遗文化传播”等更口语化的热点主题。
    """
    topic = user_topic.strip()

    for theme in THEME_TYPES:
        if theme in topic:
            return theme

    keyword_rules = {
        "AI科技": ["AI", "ai", "人工智能", "AIGC", "大模型", "智能体"],
        "传统文化": ["传统", "文化", "非遗", "国潮", "汉服", "博物馆"],
        "教育学习": ["教育", "学习", "考试", "课程", "考研", "高考"],
        "科技创新": ["科技", "创新", "机器人", "新能源", "芯片", "制造"],
        "社会民生": ["社会", "民生", "就业", "消费", "健康", "城市"],
        "青年成长": ["青年", "大学生", "成长", "创业", "校园", "实习"],
    }

    for theme, keywords in keyword_rules.items():
        if any(keyword in topic for keyword in keywords):
            return theme

    # 如果无法识别，默认归为 AI科技，便于比赛演示时突出项目主题。
    return "AI科技"


def limit_value(value, min_value, max_value):
    """将数值限制在指定范围内，避免生成超出业务含义的预测输入。"""
    return max(min_value, min(value, max_value))


def build_prediction_sample(df, user_topic, theme_type):
    """
    根据历史模拟数据和用户输入，构造一条用于模型预测的热点样本。

    真实业务中，这些字段会来自平台数据、舆情数据和内容互动数据。
    本 Demo 不做真实爬虫，因此使用同类主题的均值加少量随机扰动来模拟。
    """
    theme_df = df[df["theme_type"] == theme_type]
    avg = theme_df.mean(numeric_only=True)

    # 使用用户输入生成固定随机种子，让同一个主题多次预测结果相对稳定。
    seed = sum(ord(char) for char in user_topic) + THEME_TYPES.index(theme_type) * 100
    rng = random.Random(seed)

    keyword_boost = 0
    if any(word in user_topic for word in ["AI", "人工智能", "大模型", "科技", "创新"]):
        keyword_boost += 8
    if any(word in user_topic for word in ["国潮", "非遗", "文化", "校园", "学习"]):
        keyword_boost += 4

    sample = {
        "theme_type": theme_type,
        "initial_heat_weibo": limit_value(avg["initial_heat_weibo"] + rng.uniform(-5, 16) + keyword_boost, 0, 100),
        "initial_heat_douyin": limit_value(avg["initial_heat_douyin"] + rng.uniform(-4, 18) + keyword_boost, 0, 100),
        "sentiment_score": limit_value(avg["sentiment_score"] + rng.uniform(-0.12, 0.22), -1, 1),
        "mainstream_media_weight": limit_value(avg["mainstream_media_weight"] + rng.uniform(-6, 14), 0, 100),
        "publish_hour": rng.choice(RECOMMEND_HOURS[theme_type]),
        "interaction_rate": limit_value(avg["interaction_rate"] + rng.uniform(0.02, 0.18), 0, 1),
    }

    return sample


def predict_explosive_probability(model_bundle, sample):
    """
    调用训练好的模型预测爆款概率。

    注意：预测时的字段顺序必须与训练时一致，所以需要使用保存下来的
    feature_columns 对输入数据重新排列。
    """
    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    feature_columns = model_bundle["feature_columns"]

    sample_df = pd.DataFrame([sample])
    sample_encoded = pd.get_dummies(sample_df, columns=["theme_type"]).astype(float)
    sample_encoded = sample_encoded.reindex(columns=feature_columns, fill_value=0)

    sample_scaled = scaler.transform(sample_encoded)
    probability = model.predict_proba(sample_scaled)[0][1]

    return probability


def get_sentiment_text(sentiment_score):
    """把情绪分数转换成更容易理解的中文分析结论。"""
    if sentiment_score >= 0.35:
        return "积极扩散", "用户情绪偏正向，适合强调价值感、获得感和行动建议。"
    if sentiment_score <= -0.15:
        return "存在争议", "话题带有争议情绪，传播时需要避免绝对化表达。"
    return "中性偏热", "话题讨论空间较大，适合用数据、案例和对比增强说服力。"


def generate_advice(theme_type, probability, sentiment_score):
    """
    根据主题、概率和情绪生成传播建议。

    这里使用规则模板模拟 AI 分析，不调用任何真实 API。
    """
    advice = []

    if probability >= 0.75:
        advice.append("优先制作短视频首发内容，并在 2 小时内连续发布图文补充。")
    elif probability >= 0.5:
        advice.append("建议先用轻量内容测试互动，再根据评论区反馈加推深度内容。")
    else:
        advice.append("当前爆发概率一般，适合优化标题、封面和发布时间后再发布。")

    if sentiment_score < -0.15:
        advice.append("评论区需要设置理性讨论引导，减少争议失控风险。")
    else:
        advice.append("文案可突出共鸣点，引导用户点赞、收藏、转发。")

    theme_advice = {
        "传统文化": "内容表达可结合国潮视觉、节日场景和年轻化语言。",
        "科技创新": "建议使用案例化表达，把技术价值转化为生活场景。",
        "社会民生": "建议补充权威信息来源，增强可信度与公共价值。",
        "青年成长": "建议使用第一人称故事，提高校园和青年群体共鸣。",
        "教育学习": "建议加入清单、步骤、方法论，提升收藏率。",
        "AI科技": "建议加入工具演示、效率对比和可复制的使用场景。",
    }
    advice.append(theme_advice[theme_type])

    return advice


def generate_titles(user_topic):
    """
    模拟 AI 爆款标题生成。

    不调用真实大模型 API，只使用模板组合，便于离线演示和新手理解。
    """
    topic = user_topic.strip() or "AI科技"

    emotion_templates = [
        "看完{topic}才明白，年轻人真正需要的是什么",
        "{topic}正在改变普通人的生活，这一点太真实了",
        "越来越多人关注{topic}，背后是一次新的机会",
    ]
    suspense_templates = [
        "{topic}突然火了，背后的原因可能和你有关",
        "为什么{topic}会成为下一个流量入口？",
        "{topic}热度飙升，真正的关键不只是表面看到的这些",
    ]
    conflict_templates = [
        "有人追捧有人质疑，{topic}到底值不值得关注？",
        "{topic}爆火之后，普通人和专业人士的看法完全不同",
        "支持与反对同时出现，{topic}为什么引发热议？",
    ]

    return {
        "情绪型标题": random.choice(emotion_templates).format(topic=topic),
        "悬念型标题": random.choice(suspense_templates).format(topic=topic),
        "冲突型标题": random.choice(conflict_templates).format(topic=topic),
    }


def build_keyword_ranking(user_topic, theme_type):
    """生成热门关键词排行榜，用于展示内容运营中的选题方向。"""
    rng = random.Random(sum(ord(char) for char in user_topic) + 2026)
    base_keywords = THEME_KEYWORDS[theme_type] + ["短视频", "热搜", "传播", "共鸣"]

    rows = []
    for keyword in base_keywords:
        rows.append(
            {
                "关键词": keyword,
                "热度指数": rng.randint(65, 99),
            }
        )

    keyword_df = pd.DataFrame(rows).sort_values("热度指数", ascending=False).head(8)
    return keyword_df.reset_index(drop=True)


def build_trend_curve(sample, probability):
    """
    构造 24 小时热点趋势曲线。

    曲线最高点围绕推荐发布时间出现，模拟热点从预热到爆发再回落的过程。
    """
    base_heat = (sample["initial_heat_weibo"] + sample["initial_heat_douyin"]) / 2
    peak_hour = sample["publish_hour"]
    rows = []

    for hour in range(24):
        distance = min(abs(hour - peak_hour), 24 - abs(hour - peak_hour))
        peak_effect = math.exp(-(distance**2) / 18)
        heat = base_heat * (0.55 + 0.55 * peak_effect) + probability * 22
        heat = limit_value(heat, 0, 100)
        rows.append({"时间": f"{hour}:00", "预测热度": round(heat, 2)})

    return pd.DataFrame(rows)


def create_theme_count_fig(df):
    """绘制不同主题数量柱状图。"""
    count_data = df["theme_type"].value_counts().reindex(THEME_TYPES)

    fig, ax = plt.subplots(figsize=(8, 4), facecolor="#07111f")
    ax.set_facecolor("#07111f")
    colors = ["#00d4ff", "#18d38d", "#ffb000", "#7a8cff", "#ff6b8a", "#4dd8ff"]
    ax.bar(count_data.index, count_data.values, color=colors, width=0.62)
    ax.set_title("不同主题热点数量分布", color="white", fontsize=14)
    ax.set_ylabel("数量", color="white")
    ax.tick_params(axis="x", colors="white", labelrotation=20)
    ax.tick_params(axis="y", colors="white")
    ax.grid(axis="y", color="#1f3b57", linestyle="--", alpha=0.7)
    plt.tight_layout()
    return fig


def create_avg_heat_fig(df):
    """绘制不同主题平均热度折线图。"""
    heat_df = df.copy()
    heat_df["综合热度"] = (heat_df["initial_heat_weibo"] + heat_df["initial_heat_douyin"]) / 2
    avg_heat = heat_df.groupby("theme_type")["综合热度"].mean().reindex(THEME_TYPES)

    fig, ax = plt.subplots(figsize=(8, 4), facecolor="#07111f")
    ax.set_facecolor("#07111f")
    ax.plot(avg_heat.index, avg_heat.values, color="#00d4ff", marker="o", linewidth=2.6)
    ax.fill_between(avg_heat.index, avg_heat.values, color="#00d4ff", alpha=0.15)
    ax.set_title("不同主题平均热度趋势", color="white", fontsize=14)
    ax.set_ylabel("平均热度", color="white")
    ax.tick_params(axis="x", colors="white", labelrotation=20)
    ax.tick_params(axis="y", colors="white")
    ax.grid(color="#1f3b57", linestyle="--", alpha=0.7)
    plt.tight_layout()
    return fig


def create_interaction_fig(df):
    """绘制不同主题平均互动率柱状图。"""
    interaction = df.groupby("theme_type")["interaction_rate"].mean().reindex(THEME_TYPES)

    fig, ax = plt.subplots(figsize=(8, 4), facecolor="#07111f")
    ax.set_facecolor("#07111f")
    ax.bar(interaction.index, interaction.values, color="#18d38d", width=0.62)
    ax.set_title("不同主题平均互动率", color="white", fontsize=14)
    ax.set_ylabel("互动率", color="white")
    ax.tick_params(axis="x", colors="white", labelrotation=20)
    ax.tick_params(axis="y", colors="white")
    ax.grid(axis="y", color="#1f3b57", linestyle="--", alpha=0.7)
    plt.tight_layout()
    return fig


def create_theme_pie_fig(df):
    """绘制主题占比饼图。"""
    count_data = df["theme_type"].value_counts().reindex(THEME_TYPES)

    fig, ax = plt.subplots(figsize=(7, 4), facecolor="#07111f")
    ax.set_facecolor("#07111f")
    colors = ["#00d4ff", "#18d38d", "#ffb000", "#7a8cff", "#ff6b8a", "#4dd8ff"]
    wedges, texts, autotexts = ax.pie(
        count_data.values,
        labels=count_data.index,
        autopct="%1.1f%%",
        colors=colors,
        startangle=120,
        textprops={"color": "white"},
    )
    for autotext in autotexts:
        autotext.set_color("#07111f")
        autotext.set_fontweight("bold")
    ax.set_title("热点主题占比", color="white", fontsize=14)
    plt.tight_layout()
    return fig


def render_title():
    """渲染项目标题区域。"""
    st.title("TrendRadar AI")
    st.markdown("### 基于AI与数据分析的热点趋势预测平台")
    st.markdown(
        "<div class='analysis-box'>面向自媒体创作者与融媒体运营人员，展示热点发现、趋势预测、传播建议和爆款标题生成能力。</div>",
        unsafe_allow_html=True,
    )


def render_sidebar():
    """渲染左侧输入栏。"""
    st.sidebar.title("TrendRadar AI")
    st.sidebar.markdown("基于模拟数据的热点预测 Demo")

    user_topic = st.sidebar.text_input(
        "输入热点主题",
        value="AI科技",
        placeholder="例如：AI科技、传统文化、教育学习",
    )

    analyze_button = st.sidebar.button("开始分析")

    st.sidebar.markdown("---")
    st.sidebar.markdown("演示主题示例")
    st.sidebar.write("AI科技 / 传统文化 / 教育学习")

    return user_topic, analyze_button


def render_prediction_result(df, model_bundle, user_topic):
    """渲染一次完整的热点预测分析结果。"""
    theme_type = infer_theme_type(user_topic)
    sample = build_prediction_sample(df, user_topic, theme_type)
    probability = predict_explosive_probability(model_bundle, sample)
    percent = probability * 100
    sentiment_label, sentiment_detail = get_sentiment_text(sample["sentiment_score"])
    trend_curve = build_trend_curve(sample, probability)
    keyword_df = build_keyword_ranking(user_topic, theme_type)
    advice_list = generate_advice(theme_type, probability, sample["sentiment_score"])
    titles = generate_titles(user_topic)

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("爆款概率预测", f"{percent:.1f}%")
    metric_col2.metric("识别主题类型", theme_type)
    metric_col3.metric("推荐发布时间", f"{sample['publish_hour']}:00")
    metric_col4.metric("情绪分析结果", sentiment_label)

    st.progress(int(percent))

    tab1, tab2, tab3 = st.tabs(["趋势预测", "数据可视化", "AI标题生成"])

    with tab1:
        left_col, right_col = st.columns([1.35, 1])

        with left_col:
            st.markdown("<div class='section-title'>热点趋势分析</div>", unsafe_allow_html=True)
            st.line_chart(trend_curve.set_index("时间"), height=320)

        with right_col:
            st.markdown("<div class='section-title'>情绪与传播判断</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='analysis-box'>{sentiment_detail}</div>",
                unsafe_allow_html=True,
            )

            st.markdown("<div class='section-title'>AI传播建议</div>", unsafe_allow_html=True)
            for index, advice in enumerate(advice_list, start=1):
                st.markdown(
                    f"<div class='analysis-box'>{index}. {advice}</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("<div class='section-title'>热门关键词排行榜</div>", unsafe_allow_html=True)
        st.bar_chart(keyword_df.set_index("关键词"), height=280)

    with tab2:
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.pyplot(create_theme_count_fig(df), use_container_width=True)
            st.pyplot(create_interaction_fig(df), use_container_width=True)
        with chart_col2:
            st.pyplot(create_avg_heat_fig(df), use_container_width=True)
            st.pyplot(create_theme_pie_fig(df), use_container_width=True)

    with tab3:
        title_col1, title_col2, title_col3 = st.columns(3)
        title_items = list(titles.items())

        for column, (title_type, title_text) in zip(
            [title_col1, title_col2, title_col3],
            title_items,
        ):
            with column:
                st.markdown(f"<div class='section-title'>{title_type}</div>", unsafe_allow_html=True)
                st.markdown(
                    f"<div class='analysis-box'>{title_text}</div>",
                    unsafe_allow_html=True,
                )


def main():
    """Streamlit 应用入口函数。"""
    set_page_style()
    set_chinese_font()
    render_title()

    if not os.path.exists(DATA_FILE):
        st.error("未找到 hotspot_data.csv，请先运行：python generate_data.py")
        return

    if not os.path.exists(MODEL_FILE):
        st.error("未找到 trend_model.pkl，请先运行：python train_model.py")
        return

    df = load_data()
    model_bundle = load_model()
    user_topic, analyze_button = render_sidebar()

    if analyze_button:
        render_prediction_result(df, model_bundle, user_topic)
    else:
        overview_col1, overview_col2, overview_col3 = st.columns(3)
        overview_col1.metric("模拟热点数据", f"{len(df)} 条")
        overview_col2.metric("主题类型数量", f"{df['theme_type'].nunique()} 类")
        overview_col3.metric("历史爆款比例", f"{df['is_explosive'].mean() * 100:.1f}%")

        st.markdown("<div class='section-title'>全局热点数据概览</div>", unsafe_allow_html=True)
        overview_left, overview_right = st.columns(2)
        with overview_left:
            st.pyplot(create_theme_count_fig(df), use_container_width=True)
        with overview_right:
            st.pyplot(create_avg_heat_fig(df), use_container_width=True)


if __name__ == "__main__":
    main()
