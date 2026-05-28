"""
generate_data.py
--------------------------------------------------
TrendRadar AI 项目的模拟数据生成脚本。

本项目用于“中国国际大学生创新大赛（互联网+）”校赛 Demo 展示，
不做真实爬虫，而是通过随机数模拟短视频、微博、主流媒体等平台中的
热点传播数据。

运行方式：
    python generate_data.py

运行结果：
    在当前项目目录下生成 hotspot_data.csv，共 1000 条模拟热点数据。
"""

import random

import pandas as pd


# 为了让每次生成的数据基本一致，设置随机种子，方便教学、演示和复现实验结果。
random.seed(42)


# 六类适合互联网+校赛展示的热点主题。
THEME_TYPES = ["传统文化", "科技创新", "社会民生", "青年成长", "教育学习", "AI科技"]


def limit_value(value, min_value, max_value):
    """
    将数值限制在指定范围内。

    例如热度必须在 0 到 100 之间，情绪值必须在 -1 到 1 之间。
    """
    return max(min_value, min(value, max_value))


def create_publish_hour(theme_type):
    """
    根据不同主题模拟更容易发布的时间段。

    真实的新媒体传播中，早高峰、午休、晚间休闲时间通常更容易获得流量。
    这里使用简单规则模拟这种现象，方便新手理解。
    """
    if theme_type in ["AI科技", "科技创新"]:
        peak_hours = [9, 10, 14, 20, 21]
    elif theme_type in ["教育学习", "青年成长"]:
        peak_hours = [7, 8, 12, 19, 22]
    elif theme_type == "传统文化":
        peak_hours = [10, 11, 15, 19, 20]
    else:
        peak_hours = [8, 12, 18, 20, 21]

    # 70% 概率落在高峰时段，30% 概率随机发布，模拟真实分布。
    if random.random() < 0.7:
        return random.choice(peak_hours)
    return random.randint(0, 23)


def create_one_record(topic_id):
    """
    生成一条模拟热点数据。

    数据设计思路：
    1. 微博热度和抖音热度代表两个平台的初始传播基础。
    2. 情绪值越积极，内容越容易被分享，但极端争议也可能带来流量。
    3. 主流媒体关注度越高，说明话题更容易被二次传播。
    4. 互动率越高，说明用户愿意点赞、评论、转发。
    5. is_explosive 不是完全随机，而是由多个因素加权计算后得到。
    """
    theme_type = random.choice(THEME_TYPES)

    # 不同主题有不同的初始热度基础，使数据更接近真实业务场景。
    theme_base_heat = {
        "传统文化": 56,
        "科技创新": 62,
        "社会民生": 65,
        "青年成长": 54,
        "教育学习": 50,
        "AI科技": 70,
    }

    # 主流媒体关注度也与主题相关，例如社会民生、科技创新更容易被媒体报道。
    media_base_weight = {
        "传统文化": 58,
        "科技创新": 66,
        "社会民生": 72,
        "青年成长": 52,
        "教育学习": 55,
        "AI科技": 68,
    }

    base_heat = theme_base_heat[theme_type]

    # gauss 表示正态分布，比完全随机更符合“多数数据集中在平均值附近”的真实情况。
    initial_heat_weibo = limit_value(random.gauss(base_heat, 18), 0, 100)
    initial_heat_douyin = limit_value(random.gauss(base_heat + random.randint(-5, 8), 17), 0, 100)

    # 情绪值范围为 -1 到 1。大多数内容偏中性或正向。
    sentiment_score = limit_value(random.gauss(0.22, 0.42), -1, 1)

    mainstream_media_weight = limit_value(
        random.gauss(media_base_weight[theme_type], 16),
        0,
        100,
    )

    publish_hour = create_publish_hour(theme_type)

    # 互动率通常不会特别高，因此使用 beta 分布模拟“大部分较低，少数较高”的特点。
    interaction_rate = limit_value(random.betavariate(2.2, 6.0), 0, 1)

    # 发布时间加成：黄金时段更容易爆发。
    if publish_hour in [8, 12, 19, 20, 21, 22]:
        time_bonus = 10
    elif publish_hour in [9, 10, 14, 18]:
        time_bonus = 6
    else:
        time_bonus = 0

    # 不同主题的传播环境不同，给少量主题加成，让模型能学到主题差异。
    theme_bonus = {
        "传统文化": 3,
        "科技创新": 7,
        "社会民生": 6,
        "青年成长": 2,
        "教育学习": 1,
        "AI科技": 9,
    }[theme_type]

    # 爆款得分由多个字段综合计算，再加入少量噪声，避免标签过于机械。
    explosive_score = (
        initial_heat_weibo * 0.26
        + initial_heat_douyin * 0.28
        + mainstream_media_weight * 0.18
        + sentiment_score * 14
        + interaction_rate * 115
        + time_bonus
        + theme_bonus
        + random.gauss(0, 8)
    )

    # 得分超过阈值则认为可能成为爆款。
    is_explosive = 1 if explosive_score >= 92 else 0

    return {
        "topic_id": topic_id,
        "theme_type": theme_type,
        "initial_heat_weibo": round(initial_heat_weibo, 2),
        "initial_heat_douyin": round(initial_heat_douyin, 2),
        "sentiment_score": round(sentiment_score, 3),
        "mainstream_media_weight": round(mainstream_media_weight, 2),
        "publish_hour": publish_hour,
        "interaction_rate": round(interaction_rate, 3),
        "is_explosive": is_explosive,
    }


def main():
    """生成 1000 条热点模拟数据，并保存为 CSV 文件。"""
    data = []

    for topic_id in range(1, 1001):
        data.append(create_one_record(topic_id))

    df = pd.DataFrame(data)
    df.to_csv("hotspot_data.csv", index=False, encoding="utf-8-sig")

    print("数据生成成功")
    print("文件已保存为：hotspot_data.csv")
    print(f"共生成数据：{len(df)} 条")
    print(f"爆款样本数量：{df['is_explosive'].sum()} 条")


if __name__ == "__main__":
    main()
