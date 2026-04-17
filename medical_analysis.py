import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import Patch
from matplotlib.font_manager import FontProperties
import os

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'DejaVu Sans']
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 10

font_paths = [
    r'C:\Windows\Fonts\msyh.ttc',
    r'C:\Windows\Fonts\simhei.ttf',
    r'C:\Windows\Fonts\simsun.ttc',
    r'C:\Windows\Fonts\simkai.ttf'
]

font_path = None
for fp in font_paths:
    if os.path.exists(fp):
        font_path = fp
        break

if font_path:
    cn_font = FontProperties(fname=font_path, size=12)
    title_font = FontProperties(fname=font_path, size=14)
    label_font = FontProperties(fname=font_path, size=12)
    tick_font = FontProperties(fname=font_path, size=10)
else:
    cn_font = FontProperties(size=12)
    title_font = FontProperties(size=14)
    label_font = FontProperties(size=12)
    tick_font = FontProperties(size=10)

plt.style.use('seaborn-v0_8-whitegrid')

COLORS = ['#2E86C1', '#E74C3C', '#27AE60', '#F39C12', '#8E44AD', '#16A085']


def generate_data(n_samples=20000):
    np.random.seed(42)
    
    departments = ['内科', '外科', '儿科', '妇产科', '骨科', '心血管科', '神经内科', '急诊科']
    diseases = {
        '内科': ['高血压', '糖尿病', '感冒', '胃炎', '支气管炎'],
        '外科': ['阑尾炎', '胆囊炎', '疝气', '肠梗阻', '骨折'],
        '儿科': ['肺炎', '腹泻', '扁桃体炎', '中耳炎', '湿疹'],
        '妇产科': ['剖腹产', '子宫肌瘤', '宫外孕', '卵巢囊肿', '阴道炎'],
        '骨科': ['骨折', '腰椎间盘突出', '关节炎', '骨质疏松', '扭伤'],
        '心血管科': ['冠心病', '心肌梗死', '心律失常', '心力衰竭', '高血压'],
        '神经内科': ['脑梗塞', '头痛', '癫痫', '帕金森', '眩晕'],
        '急诊科': ['创伤', '中毒', '心梗', '脑卒中', '休克']
    }
    
    data = []
    for i in range(1, n_samples + 1):
        patient_id = f'P{i:06d}'
        
        age_prob = np.array([0.05, 0.15, 0.25, 0.30, 0.20, 0.05])
        age_group = np.random.choice([0, 1, 2, 3, 4, 5], p=age_prob/age_prob.sum())
        age = np.random.randint(0, 18) if age_group == 0 else \
              np.random.randint(18, 30) if age_group == 1 else \
              np.random.randint(30, 45) if age_group == 2 else \
              np.random.randint(45, 60) if age_group == 3 else \
              np.random.randint(60, 75) if age_group == 4 else \
              np.random.randint(75, 100)
        
        gender = np.random.choice(['男', '女'], p=[0.52, 0.48])
        
        dept_probs = [0.20, 0.15, 0.12, 0.10, 0.12, 0.13, 0.08, 0.10]
        department = np.random.choice(departments, p=dept_probs)
        
        disease = np.random.choice(diseases[department])
        
        base_cost = {'内科': 5000, '外科': 12000, '儿科': 3000, '妇产科': 8000,
                     '骨科': 15000, '心血管科': 18000, '神经内科': 10000, '急诊科': 20000}
        treatment_cost = int(np.random.normal(base_cost[department], base_cost[department] * 0.3))
        treatment_cost = max(500, treatment_cost)
        
        base_days = {'内科': 7, '外科': 10, '儿科': 5, '妇产科': 6,
                     '骨科': 14, '心血管科': 12, '神经内科': 9, '急诊科': 8}
        hospital_days = int(np.random.normal(base_days[department], 3))
        hospital_days = max(1, hospital_days)
        
        cure_prob = 0.85 if hospital_days > 3 else 0.6
        cured = np.random.choice(['是', '否'], p=[cure_prob, 1 - cure_prob])
        
        month = np.random.randint(1, 13)
        visit_date = f'2025-{month:02d}-{np.random.randint(1, 29):02d}'
        
        data.append([patient_id, age, gender, department, disease,
                    treatment_cost, hospital_days, cured, visit_date])
    
    df = pd.DataFrame(data, columns=[
        '患者ID', '年龄', '性别', '就诊科室', '疾病诊断',
        '治疗费用', '住院天数', '治愈状态', '就诊日期'
    ])
    
    mask = np.random.choice([True, False], size=n_samples, p=[0.02, 0.98])
    df.loc[mask, '治疗费用'] = np.nan
    df.loc[np.random.choice(df.index, 50), '住院天数'] = np.random.randint(400, 500, 50)
    
    return df


def clean_data(df):
    print('=' * 50)
    print('数据清洗前统计信息:')
    print(f'总记录数: {len(df)}')
    print(f'缺失值数量:\n{df.isnull().sum()}')
    print(f'住院天数>365的记录数: {(df["住院天数"] > 365).sum()}')
    
    df['治疗费用'] = df.groupby(['就诊科室', '疾病诊断'])['治疗费用'].transform(
        lambda x: x.fillna(x.median())
    )
    
    df = df[df['住院天数'] <= 365].copy()
    
    median_days = df.groupby('疾病诊断')['住院天数'].median()
    for disease in median_days.index:
        mask = (df['疾病诊断'] == disease) & (df['治愈状态'] == '是') & (df['住院天数'] < 1)
        df.loc[mask, '住院天数'] = int(max(1, median_days[disease] * 0.5))
    
    print('\n数据清洗后统计信息:')
    print(f'总记录数: {len(df)}')
    print(f'缺失值数量:\n{df.isnull().sum()}')
    print(f'住院天数>365的记录数: {(df["住院天数"] > 365).sum()}')
    print('=' * 50)
    
    return df


def statistical_analysis(df):
    print('\n' + '=' * 50)
    print('统计分析结果')
    print('=' * 50)
    
    print('\n1. 患者年龄分布:')
    age_bins = [0, 18, 30, 45, 60, 75, 100]
    age_labels = ['0-18岁', '18-30岁', '30-45岁', '45-60岁', '60-75岁', '75岁以上']
    df['年龄段'] = pd.cut(df['年龄'], bins=age_bins, labels=age_labels, right=False)
    print(df['年龄段'].value_counts().sort_index())
    
    print('\n2. 性别占比:')
    print(df['性别'].value_counts(normalize=True).round(4) * 100)
    
    print('\n3. 各科室就诊量与平均治疗费用:')
    dept_stats = df.groupby('就诊科室').agg({
        '患者ID': 'count',
        '治疗费用': 'mean'
    }).round(2).rename(columns={'患者ID': '就诊量', '治疗费用': '平均费用'})
    print(dept_stats.sort_values('就诊量', ascending=False))
    
    print('\n4. 不同疾病治愈率对比(Top10):')
    df['治愈_flag'] = (df['治愈状态'] == '是').astype(int)
    disease_cure = df.groupby('疾病诊断').agg({
        '患者ID': 'count',
        '治愈_flag': 'mean'
    }).rename(columns={'患者ID': '就诊量', '治愈_flag': '治愈率'})
    disease_cure['治愈率'] = (disease_cure['治愈率'] * 100).round(2)
    print(disease_cure.sort_values('就诊量', ascending=False).head(10))
    
    print('\n5. 治疗费用与住院天数的相关性:')
    corr = df[['治疗费用', '住院天数']].corr().iloc[0, 1].round(4)
    print(f'Pearson相关系数: {corr}')
    
    print('\n6. 月度就诊量趋势:')
    df['月份'] = df['就诊日期'].str.slice(5, 7).astype(int)
    monthly = df.groupby('月份').size()
    print(monthly)
    
    return df


def plot_age_distribution(df):
    fig, ax = plt.subplots(figsize=(12, 6))
    
    male_ages = df[df['性别'] == '男']['年龄']
    female_ages = df[df['性别'] == '女']['年龄']
    
    ax.hist([male_ages, female_ages], bins=20, label=['男', '女'],
            color=[COLORS[0], COLORS[1]], alpha=0.7, edgecolor='white')
    
    ax.set_title('患者年龄分布（按性别分组）', fontproperties=title_font, pad=20)
    ax.set_xlabel('年龄', fontproperties=label_font)
    ax.set_ylabel('人数', fontproperties=label_font)
    ax.legend(prop=cn_font)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('age_distribution.png', dpi=300, bbox_inches='tight')
    print('已保存: age_distribution.png')


def plot_cost_boxplot(df):
    fig, ax = plt.subplots(figsize=(14, 8))
    
    dept_data = []
    dept_names = df['就诊科室'].unique()
    for dept in dept_names:
        dept_data.append(df[df['就诊科室'] == dept]['治疗费用'].values)
    
    box = ax.boxplot(dept_data, patch_artist=True,
                     showfliers=True, flierprops={'marker': 'o', 'markerfacecolor': COLORS[1], 'markersize': 4})
    
    for patch, color in zip(box['boxes'], COLORS[:len(dept_names)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_xticklabels(dept_names, fontproperties=tick_font)
    ax.set_title('各科室治疗费用分布', fontproperties=title_font, pad=20)
    ax.set_ylabel('治疗费用（元）', fontproperties=label_font)
    ax.set_xlabel('就诊科室', fontproperties=label_font)
    plt.xticks(rotation=45)
    plt.yticks(fontproperties=tick_font)
    
    legend_elements = [Patch(facecolor=COLORS[1], label='异常值')]
    ax.legend(handles=legend_elements, loc='upper right', prop=cn_font)
    
    plt.tight_layout()
    plt.savefig('cost_boxplot.png', dpi=300, bbox_inches='tight')
    print('已保存: cost_boxplot.png')


def plot_monthly_trend(df):
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    monthly_stats = df.groupby('月份').agg({
        '患者ID': 'count',
        '住院天数': 'mean'
    }).round(1)
    
    months = range(1, 13)
    visits = monthly_stats['患者ID'].reindex(months, fill_value=0)
    avg_days = monthly_stats['住院天数'].reindex(months, fill_value=0)
    
    line1 = ax1.plot(months, visits, color=COLORS[0], marker='o', linewidth=2, label='就诊量')
    ax1.set_xlabel('月份', fontproperties=label_font)
    ax1.set_ylabel('就诊量', fontproperties=label_font, color=COLORS[0])
    ax1.tick_params(axis='y', labelcolor=COLORS[0])
    ax1.set_xticks(months)
    for label in ax1.get_xticklabels() + ax1.get_yticklabels():
        label.set_fontproperties(tick_font)
    
    ax2 = ax1.twinx()
    line2 = ax2.plot(months, avg_days, color=COLORS[2], marker='s', linewidth=2, label='平均住院天数')
    ax2.set_ylabel('平均住院天数', fontproperties=label_font, color=COLORS[2])
    ax2.tick_params(axis='y', labelcolor=COLORS[2])
    for label in ax2.get_yticklabels():
        label.set_fontproperties(tick_font)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', prop=cn_font)
    
    ax1.set_title('月度就诊量与平均住院天数趋势', fontproperties=title_font, pad=20)
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('monthly_trend.png', dpi=300, bbox_inches='tight')
    print('已保存: monthly_trend.png')


def plot_disease_radar(df):
    top_diseases = df['疾病诊断'].value_counts().head(6).index.tolist()
    
    metrics = df.groupby('疾病诊断').agg({
        '患者ID': 'count',
        '治疗费用': 'mean',
        '治愈_flag': 'mean',
        '住院天数': 'mean'
    })
    metrics.columns = ['就诊量', '平均费用', '治愈率', '平均住院天数']
    metrics = metrics.loc[top_diseases]
    
    for col in metrics.columns:
        metrics[col] = (metrics[col] - metrics[col].min()) / (metrics[col].max() - metrics[col].min())
    
    labels = ['就诊量', '平均费用', '治愈率', '平均住院天数']
    num_vars = len(labels)
    angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    for i, disease in enumerate(top_diseases):
        values = metrics.loc[disease].values.tolist()
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=disease, color=COLORS[i])
        ax.fill(angles, values, alpha=0.25, color=COLORS[i])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontproperties=label_font)
    for label in ax.get_yticklabels():
        label.set_fontproperties(tick_font)
    ax.set_ylim(0, 1.1)
    ax.set_title('不同疾病多维对比（归一化）', fontproperties=title_font, pad=30)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), prop=cn_font)
    
    plt.tight_layout()
    plt.savefig('disease_radar.png', dpi=300, bbox_inches='tight')
    print('已保存: disease_radar.png')


def main():
    print('医院患者就诊数据分析系统')
    print('=' * 50)
    
    print('\n[1/5] 生成模拟数据...')
    df = generate_data(20000)
    print(f'生成数据完成，共{len(df)}条记录')
    
    print('\n[2/5] 数据清洗...')
    df = clean_data(df)
    
    print('\n[3/5] 统计分析...')
    df = statistical_analysis(df)
    
    print('\n[4/5] 生成可视化图表...')
    plot_age_distribution(df)
    plot_cost_boxplot(df)
    plot_monthly_trend(df)
    plot_disease_radar(df)
    
    print('\n[5/5] 分析完成！')
    print('=' * 50)
    print('输出文件:')
    print('- medical_analysis.py (分析脚本)')
    print('- age_distribution.png (年龄分布直方图)')
    print('- cost_boxplot.png (科室费用箱线图)')
    print('- monthly_trend.png (月度趋势折线图)')
    print('- disease_radar.png (疾病多维雷达图)')


if __name__ == '__main__':
    main()
