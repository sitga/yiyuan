# -*- coding: utf-8 -*-
"""
医院就诊数据分析系统
模拟某医院近1年的患者就诊数据，分析患者特征、疾病分布、治疗效果
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class MedicalDataGenerator:
    """医疗数据生成器"""
    
    def __init__(self, seed=42):
        np.random.seed(seed)
        self.departments = ['内科', '外科', '儿科', '妇产科', '骨科', '神经科', '心血管科', '呼吸科']
        self.diseases = {
            '内科': ['高血压', '糖尿病', '胃炎', '肺炎', '支气管炎'],
            '外科': ['阑尾炎', '疝气', '胆结石', '骨折', '外伤'],
            '儿科': ['感冒', '发烧', '腹泻', '肺炎', '支气管炎'],
            '妇产科': ['妊娠检查', '阴道炎', '子宫肌瘤', '卵巢囊肿', '产后检查'],
            '骨科': ['骨折', '腰椎间盘突出', '关节炎', '骨质疏松', '韧带损伤'],
            '神经科': ['偏头痛', '脑梗塞', '面瘫', '癫痫', '神经衰弱'],
            '心血管科': ['冠心病', '心律失常', '心力衰竭', '心肌炎', '高血压'],
            '呼吸科': ['肺炎', '哮喘', '慢性支气管炎', '肺气肿', '肺结核']
        }
        self.cure_rates = {
            '高血压': 0.3, '糖尿病': 0.2, '胃炎': 0.85, '肺炎': 0.9, '支气管炎': 0.8,
            '阑尾炎': 0.95, '疝气': 0.9, '胆结石': 0.85, '骨折': 0.9, '外伤': 0.95,
            '感冒': 0.98, '发烧': 0.95, '腹泻': 0.92, '妊娠检查': 1.0, '阴道炎': 0.85,
            '子宫肌瘤': 0.7, '卵巢囊肿': 0.75, '产后检查': 1.0, '腰椎间盘突出': 0.6,
            '关节炎': 0.5, '骨质疏松': 0.3, '韧带损伤': 0.85, '偏头痛': 0.6,
            '脑梗塞': 0.4, '面瘫': 0.75, '癫痫': 0.3, '神经衰弱': 0.5,
            '冠心病': 0.35, '心律失常': 0.6, '心力衰竭': 0.25, '心肌炎': 0.7,
            '哮喘': 0.4, '慢性支气管炎': 0.35, '肺气肿': 0.2, '肺结核': 0.8
        }
        
    def generate_data(self, n_records=20000):
        """生成就诊数据"""
        data = []
        base_date = datetime(2024, 1, 1)
        
        for i in range(n_records):
            patient_id = f'P{str(i+1).zfill(6)}'
            age = self._generate_age()
            gender = np.random.choice(['男', '女'], p=[0.45, 0.55])
            department = np.random.choice(self.departments)
            disease = np.random.choice(self.diseases[department])
            
            days_offset = np.random.randint(0, 365)
            visit_date = base_date + timedelta(days=days_offset)
            
            hospital_days, cost = self._generate_hospital_data(disease, age)
            
            cure_status = self._generate_cure_status(disease, hospital_days)
            
            data.append({
                '患者ID': patient_id,
                '年龄': age,
                '性别': gender,
                '就诊日期': visit_date,
                '就诊科室': department,
                '疾病诊断': disease,
                '治疗费用': round(cost, 2),
                '住院天数': hospital_days,
                '治愈状态': cure_status
            })
        
        df = pd.DataFrame(data)
        df = self._add_missing_values(df)
        df = self._add_outliers(df)
        df = self._add_logic_errors(df)
        
        return df
    
    def _generate_age(self):
        age_groups = [(0, 14, 0.15), (15, 35, 0.25), (36, 55, 0.3), (56, 75, 0.2), (76, 95, 0.1)]
        group = np.random.choice(len(age_groups), p=[g[2] for g in age_groups])
        return np.random.randint(age_groups[group][0], age_groups[group][1] + 1)
    
    def _generate_hospital_data(self, disease, age):
        base_days = np.random.exponential(5) + 1
        age_factor = 1 + (age - 40) * 0.01 if age > 40 else 1
        hospital_days = int(base_days * age_factor)
        hospital_days = min(max(hospital_days, 1), 60)
        
        base_cost = hospital_days * np.random.uniform(300, 800)
        disease_cost_factor = np.random.uniform(0.8, 1.5)
        cost = base_cost * disease_cost_factor + np.random.uniform(500, 3000)
        
        return hospital_days, cost
    
    def _generate_cure_status(self, disease, hospital_days):
        base_cure_rate = self.cure_rates.get(disease, 0.5)
        if hospital_days > 30:
            base_cure_rate *= 0.7
        if np.random.random() < base_cure_rate:
            return '治愈'
        elif np.random.random() < 0.7:
            return '好转'
        else:
            return '未愈'
    
    def _add_missing_values(self, df):
        missing_indices = np.random.choice(df.index, size=int(len(df) * 0.02), replace=False)
        for idx in missing_indices[:len(missing_indices)//3]:
            df.loc[idx, '治疗费用'] = np.nan
        for idx in missing_indices[len(missing_indices)//3:2*len(missing_indices)//3]:
            df.loc[idx, '住院天数'] = np.nan
        for idx in missing_indices[2*len(missing_indices)//3:]:
            df.loc[idx, '治愈状态'] = np.nan
        return df
    
    def _add_outliers(self, df):
        outlier_indices = np.random.choice(df.index, size=int(len(df) * 0.005), replace=False)
        for idx in outlier_indices[:len(outlier_indices)//2]:
            df.loc[idx, '住院天数'] = np.random.randint(400, 500)
        for idx in outlier_indices[len(outlier_indices)//2:]:
            df.loc[idx, '治疗费用'] = np.random.uniform(100000, 500000)
        return df
    
    def _add_logic_errors(self, df):
        error_indices = np.random.choice(df.index, size=int(len(df) * 0.01), replace=False)
        for idx in error_indices:
            df.loc[idx, '治愈状态'] = '治愈'
            df.loc[idx, '住院天数'] = np.random.randint(1, 3)
        return df


class DataCleaner:
    """数据清洗器"""
    
    def __init__(self):
        self.clean_log = []
    
    def clean_data(self, df):
        """执行数据清洗"""
        df_clean = df.copy()
        original_count = len(df_clean)
        
        df_clean = self._handle_missing_values(df_clean)
        df_clean = self._handle_outliers(df_clean)
        df_clean = self._handle_logic_errors(df_clean)
        
        self.clean_log.append(f'原始数据: {original_count} 条')
        self.clean_log.append(f'清洗后数据: {len(df_clean)} 条')
        self.clean_log.append(f'删除记录: {original_count - len(df_clean)} 条')
        
        return df_clean
    
    def _handle_missing_values(self, df):
        df['治疗费用'] = df['治疗费用'].fillna(df.groupby('疾病诊断')['治疗费用'].transform('mean'))
        df['住院天数'] = df['住院天数'].fillna(df.groupby('疾病诊断')['住院天数'].transform('median'))
        df['住院天数'] = df['住院天数'].fillna(df['住院天数'].median())
        df['治愈状态'] = df['治愈状态'].fillna('好转')
        df['治疗费用'] = df['治疗费用'].fillna(df['治疗费用'].median())
        return df
    
    def _handle_outliers(self, df):
        df = df[df['住院天数'] <= 365]
        q1 = df['治疗费用'].quantile(0.25)
        q3 = df['治疗费用'].quantile(0.75)
        iqr = q3 - q1
        upper_bound = q3 + 3 * iqr
        df = df[df['治疗费用'] <= upper_bound]
        return df
    
    def _handle_logic_errors(self, df):
        disease_min_days = df.groupby('疾病诊断')['住院天数'].agg(lambda x: x.quantile(0.1))
        
        def check_logic(row):
            disease = row['疾病诊断']
            days = row['住院天数']
            cure = row['治愈状态']
            if disease in disease_min_days.index:
                min_days = disease_min_days[disease]
                if cure == '治愈' and days < min_days * 0.5:
                    return False
            return True
        
        df = df[df.apply(check_logic, axis=1)]
        return df
    
    def get_clean_log(self):
        return self.clean_log


class StatisticalAnalyzer:
    """统计分析器"""
    
    def __init__(self, df):
        self.df = df
    
    def analyze_age_distribution(self):
        """分析年龄分布"""
        stats = {
            '平均年龄': self.df['年龄'].mean(),
            '年龄标准差': self.df['年龄'].std(),
            '最小年龄': self.df['年龄'].min(),
            '最大年龄': self.df['年龄'].max(),
            '年龄中位数': self.df['年龄'].median()
        }
        return stats
    
    def analyze_gender_distribution(self):
        """分析性别分布"""
        gender_counts = self.df['性别'].value_counts()
        gender_ratio = self.df['性别'].value_counts(normalize=True) * 100
        return {
            'counts': gender_counts,
            'ratio': gender_ratio
        }
    
    def analyze_department_stats(self):
        """分析科室统计"""
        dept_stats = self.df.groupby('就诊科室').agg({
            '患者ID': 'count',
            '治疗费用': 'mean',
            '住院天数': 'mean'
        }).round(2)
        dept_stats.columns = ['就诊量', '平均费用', '平均住院天数']
        dept_stats = dept_stats.sort_values('就诊量', ascending=False)
        return dept_stats
    
    def analyze_disease_cure_rate(self):
        """分析疾病治愈率"""
        cure_stats = self.df.groupby('疾病诊断').agg({
            '患者ID': 'count',
            '治愈状态': lambda x: (x == '治愈').sum()
        })
        cure_stats.columns = ['就诊量', '治愈数']
        cure_stats['治愈率'] = (cure_stats['治愈数'] / cure_stats['就诊量'] * 100).round(2)
        cure_stats = cure_stats.sort_values('治愈率', ascending=False)
        return cure_stats
    
    def analyze_cost_days_correlation(self):
        """分析治疗费用与住院天数的相关性"""
        correlation = self.df['治疗费用'].corr(self.df['住院天数'])
        return correlation
    
    def analyze_monthly_trend(self):
        """分析月度就诊趋势"""
        self.df['月份'] = self.df['就诊日期'].dt.month
        monthly_stats = self.df.groupby('月份').agg({
            '患者ID': 'count',
            '住院天数': 'mean'
        }).round(2)
        monthly_stats.columns = ['就诊量', '平均住院天数']
        return monthly_stats
    
    def analyze_disease_multi_dimension(self):
        """疾病多维度分析"""
        disease_stats = self.df.groupby('疾病诊断').agg({
            '患者ID': 'count',
            '治疗费用': 'mean',
            '住院天数': 'mean',
            '治愈状态': lambda x: (x == '治愈').mean() * 100
        }).round(2)
        disease_stats.columns = ['就诊量', '平均费用', '平均住院天数', '治愈率']
        top_diseases = disease_stats.nlargest(8, '就诊量')
        return top_diseases


class Visualizer:
    """可视化器"""
    
    def __init__(self, df):
        self.df = df
        self.colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', 
                       '#1abc9c', '#34495e', '#e67e22']
    
    def plot_age_distribution(self):
        """绘制年龄分布直方图（按性别分组）"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        male_ages = self.df[self.df['性别'] == '男']['年龄']
        female_ages = self.df[self.df['性别'] == '女']['年龄']
        
        bins = range(0, 101, 5)
        
        ax.hist(male_ages, bins=bins, alpha=0.6, label='男', color='#3498db', edgecolor='white')
        ax.hist(female_ages, bins=bins, alpha=0.6, label='女', color='#e74c3c', edgecolor='white')
        
        ax.set_xlabel('年龄', fontsize=12)
        ax.set_ylabel('人数', fontsize=12)
        ax.set_title('患者年龄分布（按性别分组）', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_department_cost_boxplot(self):
        """绘制各科室治疗费用箱线图"""
        fig, ax = plt.subplots(figsize=(14, 7))
        
        departments = self.df['就诊科室'].unique()
        data_by_dept = [self.df[self.df['就诊科室'] == dept]['治疗费用'].values for dept in departments]
        
        bp = ax.boxplot(data_by_dept, labels=departments, patch_artist=True, showfliers=True)
        
        for patch, color in zip(bp['boxes'], self.colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        for median in bp['medians']:
            median.set_color('black')
            median.set_linewidth(2)
        
        q1 = self.df.groupby('就诊科室')['治疗费用'].quantile(0.25)
        q3 = self.df.groupby('就诊科室')['治疗费用'].quantile(0.75)
        iqr = q3 - q1
        upper_bound = q3 + 1.5 * iqr
        
        for i, dept in enumerate(departments):
            outliers = self.df[(self.df['就诊科室'] == dept) & 
                              (self.df['治疗费用'] > upper_bound[dept])]['治疗费用']
            if len(outliers) > 0:
                ax.scatter([i+1]*len(outliers), outliers, color='red', s=20, alpha=0.5, zorder=5)
        
        ax.set_xlabel('就诊科室', fontsize=12)
        ax.set_ylabel('治疗费用（元）', fontsize=12)
        ax.set_title('各科室治疗费用分布（箱线图）', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_monthly_trend(self):
        """绘制月度就诊量和平均住院天数双趋势折线图"""
        fig, ax1 = plt.subplots(figsize=(12, 6))
        
        self.df['月份'] = self.df['就诊日期'].dt.month
        monthly_stats = self.df.groupby('月份').agg({
            '患者ID': 'count',
            '住院天数': 'mean'
        })
        
        months = range(1, 13)
        visits = [monthly_stats.loc[m, '患者ID'] if m in monthly_stats.index else 0 for m in months]
        avg_days = [monthly_stats.loc[m, '住院天数'] if m in monthly_stats.index else 0 for m in months]
        
        color1 = '#3498db'
        ax1.set_xlabel('月份', fontsize=12)
        ax1.set_ylabel('就诊量', color=color1, fontsize=12)
        line1 = ax1.plot(months, visits, color=color1, marker='o', linewidth=2, markersize=8, label='就诊量')
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.set_xticks(months)
        
        ax2 = ax1.twinx()
        color2 = '#e74c3c'
        ax2.set_ylabel('平均住院天数', color=color2, fontsize=12)
        line2 = ax2.plot(months, avg_days, color=color2, marker='s', linewidth=2, markersize=8, label='平均住院天数')
        ax2.tick_params(axis='y', labelcolor=color2)
        
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper left', fontsize=11)
        
        ax1.set_title('月度就诊量与平均住院天数趋势', fontsize=14, fontweight='bold')
        ax1.grid(axis='both', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_disease_radar(self):
        """绘制疾病多维度雷达图"""
        disease_stats = self.df.groupby('疾病诊断').agg({
            '患者ID': 'count',
            '治疗费用': 'mean',
            '住院天数': 'mean',
            '治愈状态': lambda x: (x == '治愈').mean() * 100
        }).round(2)
        disease_stats.columns = ['就诊量', '平均费用', '平均住院天数', '治愈率']
        
        top_diseases = disease_stats.nlargest(6, '就诊量')
        
        normalized_stats = top_diseases.copy()
        for col in normalized_stats.columns:
            max_val = normalized_stats[col].max()
            if max_val > 0:
                normalized_stats[col] = normalized_stats[col] / max_val
        
        categories = ['就诊量', '平均费用', '平均住院天数', '治愈率']
        N = len(categories)
        
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        
        for i, (disease, row) in enumerate(normalized_stats.iterrows()):
            values = row.values.flatten().tolist()
            values += values[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=disease, color=self.colors[i])
            ax.fill(angles, values, alpha=0.15, color=self.colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=12)
        ax.set_ylim(0, 1.1)
        
        ax.set_title('不同疾病多维度对比（雷达图）', fontsize=14, fontweight='bold', y=1.08)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
        
        plt.tight_layout()
        return fig
    
    def save_all_figures(self, output_dir='./'):
        """保存所有图表"""
        figures = {
            'age_distribution': self.plot_age_distribution(),
            'department_cost_boxplot': self.plot_department_cost_boxplot(),
            'monthly_trend': self.plot_monthly_trend(),
            'disease_radar': self.plot_disease_radar()
        }
        
        for name, fig in figures.items():
            filepath = f'{output_dir}{name}.png'
            fig.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f'已保存图表: {filepath}')
            plt.close(fig)


def print_statistics(analyzer):
    """打印统计分析结果"""
    print('\n' + '='*60)
    print('统计分析报告')
    print('='*60)
    
    print('\n【年龄分布统计】')
    age_stats = analyzer.analyze_age_distribution()
    for key, value in age_stats.items():
        print(f'  {key}: {value:.2f}')
    
    print('\n【性别分布】')
    gender_stats = analyzer.analyze_gender_distribution()
    print(f'  男性: {gender_stats["counts"]["男"]}人 ({gender_stats["ratio"]["男"]:.2f}%)')
    print(f'  女性: {gender_stats["counts"]["女"]}人 ({gender_stats["ratio"]["女"]:.2f}%)')
    
    print('\n【科室就诊统计】')
    dept_stats = analyzer.analyze_department_stats()
    print(dept_stats.to_string())
    
    print('\n【疾病治愈率TOP10】')
    cure_stats = analyzer.analyze_disease_cure_rate().head(10)
    print(cure_stats.to_string())
    
    print('\n【治疗费用与住院天数相关性】')
    correlation = analyzer.analyze_cost_days_correlation()
    print(f'  相关系数: {correlation:.4f}')
    
    print('\n【月度就诊趋势】')
    monthly_stats = analyzer.analyze_monthly_trend()
    print(monthly_stats.to_string())


def main():
    """主函数"""
    print('开始生成医疗数据...')
    generator = MedicalDataGenerator(seed=42)
    df_raw = generator.generate_data(n_records=20000)
    print(f'已生成 {len(df_raw)} 条原始就诊数据')
    
    print('\n开始数据清洗...')
    cleaner = DataCleaner()
    df_clean = cleaner.clean_data(df_raw)
    for log in cleaner.get_clean_log():
        print(f'  {log}')
    
    print('\n执行统计分析...')
    analyzer = StatisticalAnalyzer(df_clean)
    print_statistics(analyzer)
    
    print('\n生成可视化图表...')
    visualizer = Visualizer(df_clean)
    visualizer.save_all_figures()
    
    print('\n分析完成！')
    
    return df_clean


if __name__ == '__main__':
    df = main()
