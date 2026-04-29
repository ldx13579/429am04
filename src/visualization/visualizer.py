import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class Visualizer:
    """
    可视化器类，用于绘制HMM相关的图表
    """
    
    def __init__(self, figsize: Tuple[int, int] = (14, 8), style: str = 'seaborn-v0_8'):
        """
        初始化可视化器
        
        参数:
            figsize: 图表大小
            style: 绘图风格
        """
        self.figsize = figsize
        self.style = style
        plt.style.use(style)
        
        # 状态颜色映射
        self.state_colors = {
            0: '#2ECC71',  # 平稳 - 绿色
            1: '#F39C12',  # 震荡 - 橙色
            2: '#E74C3C',  # 暴跌 - 红色
        }
        self.state_labels_colors = {
            '平稳': '#2ECC71',
            '震荡': '#F39C12',
            '暴跌': '#E74C3C',
            '高波动': '#9B59B6',
        }
    
    def plot_states(
        self,
        states: np.ndarray,
        prices: pd.Series = None,
        returns: pd.Series = None,
        state_labels: Dict[int, str] = None,
        title: str = 'HMM状态分割结果'
    ) -> plt.Figure:
        """
        绘制状态分割结果
        
        参数:
            states: 状态序列
            prices: 价格序列（可选）
            returns: 收益率序列（可选）
            state_labels: 状态标签映射
            title: 图表标题
            
        返回:
            matplotlib Figure对象
        """
        n_samples = len(states)
        
        # 创建时间索引
        if prices is not None:
            index = prices.index
        elif returns is not None:
            index = returns.index
        else:
            index = pd.RangeIndex(n_samples)
        
        n_plots = 1
        if prices is not None:
            n_plots += 1
        if returns is not None:
            n_plots += 1
        
        fig, axes = plt.subplots(n_plots, 1, figsize=self.figsize, sharex=True)
        if n_plots == 1:
            axes = [axes]
        
        plot_idx = 0
        
        # 绘制价格
        if prices is not None:
            ax = axes[plot_idx]
            ax.plot(index, prices.values, 'b-', linewidth=1, alpha=0.7, label='价格')
            
            # 用颜色标记不同状态
            unique_states = np.unique(states)
            for state in unique_states:
                mask = (states == state)
                if np.sum(mask) > 0:
                    state_prices = prices.copy()
                    state_prices[~mask] = np.nan
                    color = self.state_colors.get(state, f'C{state}')
                    label = state_labels.get(state, f'状态{state}') if state_labels else f'状态{state}'
                    ax.plot(index, state_prices.values, color=color, linewidth=2, label=label, alpha=0.8)
            
            ax.set_ylabel('价格')
            ax.set_title(title, fontsize=14, fontweight='bold')
            ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
            ax.grid(True, alpha=0.3)
            plot_idx += 1
        
        # 绘制收益率
        if returns is not None:
            ax = axes[plot_idx]
            ax.bar(index, returns.values, alpha=0.6, color='steelblue', width=0.8)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax.set_ylabel('收益率')
            ax.grid(True, alpha=0.3)
            plot_idx += 1
        
        # 绘制状态
        ax = axes[plot_idx]
        
        # 创建颜色映射
        cmap = plt.cm.get_cmap('RdYlGn_r', len(np.unique(states)))
        
        # 绘制状态条
        for i in range(n_samples - 1):
            state = states[i]
            color = self.state_colors.get(state, cmap(state))
            ax.axvspan(index[i], index[i+1], color=color, alpha=0.7)
        
        ax.set_yticks([])
        ax.set_ylabel('状态')
        ax.set_xlabel('时间')
        
        # 添加状态图例
        from matplotlib.patches import Patch
        legend_elements = []
        for state in np.unique(states):
            label = state_labels.get(state, f'状态{state}') if state_labels else f'状态{state}'
            color = self.state_colors.get(state, cmap(state))
            legend_elements.append(Patch(facecolor=color, label=label))
        
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1))
        
        plt.tight_layout()
        return fig
    
    def plot_transition_matrix(
        self,
        transition_matrix: np.ndarray,
        state_labels: Dict[int, str] = None,
        title: str = '状态转移概率矩阵'
    ) -> plt.Figure:
        """
        绘制转移概率矩阵热力图
        
        参数:
            transition_matrix: 转移概率矩阵
            state_labels: 状态标签映射
            title: 图表标题
            
        返回:
            matplotlib Figure对象
        """
        n_states = transition_matrix.shape[0]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 绘制热力图
        im = ax.imshow(transition_matrix, cmap='YlOrRd', vmin=0, vmax=1)
        
        # 设置标签
        if state_labels:
            labels = [state_labels.get(i, f'状态{i}') for i in range(n_states)]
        else:
            labels = [f'状态{i}' for i in range(n_states)]
        
        ax.set_xticks(range(n_states))
        ax.set_yticks(range(n_states))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)
        
        ax.set_xlabel('目标状态')
        ax.set_ylabel('源状态')
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # 添加数值标签
        for i in range(n_states):
            for j in range(n_states):
                text = ax.text(j, i, f'{transition_matrix[i, j]:.3f}',
                             ha='center', va='center',
                             color='white' if transition_matrix[i, j] > 0.5 else 'black')
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('转移概率')
        
        plt.tight_layout()
        return fig
    
    def plot_state_statistics(
        self,
        state_statistics: Dict,
        state_labels: Dict[int, str] = None,
        title: str = '状态统计信息'
    ) -> plt.Figure:
        """
        绘制状态统计信息
        
        参数:
            state_statistics: 状态统计信息字典
            state_labels: 状态标签映射
            title: 图表标题
            
        返回:
            matplotlib Figure对象
        """
        n_states = len(state_statistics)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(title, fontsize=14, fontweight='bold')
        
        # 准备数据
        states = list(state_statistics.keys())
        if state_labels:
            labels = [state_labels.get(s, f'状态{s}') for s in states]
        else:
            labels = [f'状态{s}' for s in states]
        
        colors = [self.state_colors.get(s, f'C{i}') for i, s in enumerate(states)]
        
        # 1. 状态占比
        ax = axes[0, 0]
        percentages = [state_statistics[s]['percentage'] for s in states]
        bars = ax.bar(labels, percentages, color=colors, alpha=0.7)
        ax.set_ylabel('占比(%)')
        ax.set_title('各状态样本占比')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom')
        
        # 2. 收益率均值
        ax = axes[0, 1]
        return_means = [state_statistics[s]['return_mean'] * 100 for s in states]  # 转换为百分比
        bars = ax.bar(labels, return_means, color=colors, alpha=0.7)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_ylabel('平均收益率(%)')
        ax.set_title('各状态平均收益率')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}%', ha='center', va='bottom' if height >= 0 else 'top')
        
        # 3. 收益率标准差（波动率）
        ax = axes[1, 0]
        volatilities = [state_statistics[s]['return_std'] * 100 for s in states]
        bars = ax.bar(labels, volatilities, color=colors, alpha=0.7)
        ax.set_ylabel('收益率标准差(%)')
        ax.set_title('各状态波动率')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}%', ha='center', va='bottom')
        
        # 4. 波动率特征均值
        ax = axes[1, 1]
        if 'volatility_mean' in state_statistics[states[0]]:
            vol_features = [state_statistics[s]['volatility_mean'] for s in states]
            bars = ax.bar(labels, vol_features, color=colors, alpha=0.7)
            ax.set_ylabel('波动率特征均值')
            ax.set_title('各状态波动率特征')
            ax.grid(True, alpha=0.3, axis='y')
            
            # 添加数值标签
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}', ha='center', va='bottom')
        else:
            ax.text(0.5, 0.5, '无波动率特征数据', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('波动率特征')
        
        plt.tight_layout()
        return fig
    
    def plot_duration_distribution(
        self,
        state_durations: Dict,
        state_labels: Dict[int, str] = None,
        title: str = '状态持续时间分布'
    ) -> plt.Figure:
        """
        绘制状态持续时间分布
        
        参数:
            state_durations: 状态持续时间字典
            state_labels: 状态标签映射
            title: 图表标题
            
        返回:
            matplotlib Figure对象
        """
        n_states = len(state_durations)
        
        fig, axes = plt.subplots(n_states, 1, figsize=(12, 4 * n_states), sharex=True)
        if n_states == 1:
            axes = [axes]
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        
        for idx, (state, stats) in enumerate(state_durations.items()):
            ax = axes[idx]
            
            durations = stats['durations']
            label = state_labels.get(state, f'状态{state}') if state_labels else f'状态{state}'
            color = self.state_colors.get(state, f'C{idx}')
            
            # 绘制直方图
            ax.hist(durations, bins=20, color=color, alpha=0.7, edgecolor='black')
            
            # 添加统计信息
            mean_dur = stats['mean']
            std_dur = stats['std']
            ax.axvline(x=mean_dur, color='red', linestyle='--', linewidth=2,
                      label=f'均值: {mean_dur:.2f}')
            ax.axvline(x=mean_dur + std_dur, color='orange', linestyle='--', linewidth=1.5,
                      label=f'+1σ: {mean_dur + std_dur:.2f}')
            ax.axvline(x=mean_dur - std_dur, color='orange', linestyle='--', linewidth=1.5,
                      label=f'-1σ: {max(0, mean_dur - std_dur):.2f}')
            
            ax.set_ylabel('频数')
            ax.set_title(f'{label} - 持续时间分布 (共{len(durations)}段)', fontsize=12)
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
        
        axes[-1].set_xlabel('持续时间 (5分钟间隔数)')
        plt.tight_layout()
        return fig
    
    def plot_model_comparison(
        self,
        comparison_results: pd.DataFrame,
        title: str = '不同状态数模型比较'
    ) -> plt.Figure:
        """
        绘制不同状态数模型的比较图
        
        参数:
            comparison_results: 比较结果DataFrame
            title: 图表标题
            
        返回:
            matplotlib Figure对象
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(title, fontsize=14, fontweight='bold')
        
        n_states = comparison_results['状态数'].values
        
        # 1. 对数似然值
        ax = axes[0, 0]
        train_likelihood = comparison_results['训练集对数似然'].values
        ax.plot(n_states, train_likelihood, 'o-', linewidth=2, markersize=8, label='训练集')
        
        if '测试集对数似然' in comparison_results.columns:
            test_likelihood = comparison_results['测试集对数似然'].values
            ax.plot(n_states, test_likelihood, 's-', linewidth=2, markersize=8, label='测试集')
        
        ax.set_xlabel('状态数')
        ax.set_ylabel('对数似然值')
        ax.set_title('对数似然值 vs 状态数')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xticks(n_states)
        
        # 2. AIC
        ax = axes[0, 1]
        aic = comparison_results['AIC'].values
        ax.plot(n_states, aic, 'o-', linewidth=2, markersize=8, color='orange')
        ax.set_xlabel('状态数')
        ax.set_ylabel('AIC')
        ax.set_title('AIC准则 vs 状态数 (越小越好)')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(n_states)
        
        # 标记最小值
        min_aic_idx = np.argmin(aic)
        ax.scatter([n_states[min_aic_idx]], [aic[min_aic_idx]], 
                  color='red', s=200, zorder=5, label=f'最优: {n_states[min_aic_idx]}状态')
        ax.legend()
        
        # 3. BIC
        ax = axes[1, 0]
        bic = comparison_results['BIC'].values
        ax.plot(n_states, bic, 'o-', linewidth=2, markersize=8, color='green')
        ax.set_xlabel('状态数')
        ax.set_ylabel('BIC')
        ax.set_title('BIC准则 vs 状态数 (越小越好)')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(n_states)
        
        # 标记最小值
        min_bic_idx = np.argmin(bic)
        ax.scatter([n_states[min_bic_idx]], [bic[min_bic_idx]], 
                  color='red', s=200, zorder=5, label=f'最优: {n_states[min_bic_idx]}状态')
        ax.legend()
        
        # 4. 参数数量
        ax = axes[1, 1]
        n_params = comparison_results['参数数量'].values
        ax.bar(n_states.astype(str), n_params, color='purple', alpha=0.7)
        ax.set_xlabel('状态数')
        ax.set_ylabel('参数数量')
        ax.set_title('模型复杂度 (参数数量)')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for i, v in enumerate(n_params):
            ax.text(i, v, str(v), ha='center', va='bottom')
        
        plt.tight_layout()
        return fig
    
    def plot_strategy_performance(
        self,
        equity_curve: pd.Series,
        benchmark_prices: pd.Series = None,
        positions: pd.Series = None,
        title: str = '策略回测结果'
    ) -> plt.Figure:
        """
        绘制策略绩效图
        
        参数:
            equity_curve: 权益曲线
            benchmark_prices: 基准价格序列（可选）
            positions: 仓位序列（可选）
            title: 图表标题
            
        返回:
            matplotlib Figure对象
        """
        n_plots = 2
        if positions is not None:
            n_plots += 1
        
        fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4 * n_plots), sharex=True)
        if n_plots == 1:
            axes = [axes]
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plot_idx = 0
        
        # 1. 权益曲线
        ax = axes[plot_idx]
        
        # 计算归一化的权益曲线
        equity_norm = equity_curve / equity_curve.iloc[0] * 100
        ax.plot(equity_curve.index, equity_norm.values, 'b-', linewidth=2, label='策略净值')
        
        if benchmark_prices is not None:
            # 对齐时间索引
            benchmark_aligned = benchmark_prices.reindex(equity_curve.index).fillna(method='ffill')
            benchmark_norm = benchmark_aligned / benchmark_aligned.iloc[0] * 100
            ax.plot(benchmark_aligned.index, benchmark_norm.values, 'r--', linewidth=1.5, alpha=0.7, label='买入持有')
        
        ax.set_ylabel('净值 (初始=100)')
        ax.set_title('权益曲线')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        plot_idx += 1
        
        # 2. 回撤
        ax = axes[plot_idx]
        returns = equity_curve.pct_change().dropna()
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max * 100
        
        ax.fill_between(drawdown.index, drawdown.values, 0, color='red', alpha=0.3)
        ax.plot(drawdown.index, drawdown.values, 'r-', linewidth=1)
        ax.set_ylabel('回撤(%)')
        ax.set_title(f'最大回撤: {drawdown.min():.2f}%')
        ax.grid(True, alpha=0.3)
        plot_idx += 1
        
        # 3. 仓位
        if positions is not None:
            ax = axes[plot_idx]
            
            # 绘制仓位变化
            ax.plot(positions.index, positions.values, 'g-', linewidth=1.5, drawstyle='steps-post')
            
            # 用颜色标记不同仓位
            for i in range(len(positions) - 1):
                pos = positions.iloc[i]
                if pos > 0:
                    color = 'green'
                elif pos < 0:
                    color = 'red'
                else:
                    color = 'gray'
                ax.axvspan(positions.index[i], positions.index[i+1], 
                          color=color, alpha=0.1)
            
            ax.set_yticks([-1, 0, 1])
            ax.set_yticklabels(['空头', '空仓', '多头'])
            ax.set_ylabel('仓位')
            ax.set_xlabel('时间')
            ax.set_title('仓位变化')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_sharpe_comparison(
        self,
        sharpe_ratios: Dict[int, float],
        log_likelihoods: Dict[int, float] = None,
        title: str = '不同状态数的夏普比率对比'
    ) -> plt.Figure:
        """
        绘制不同状态数的夏普比率对比
        
        参数:
            sharpe_ratios: 状态数到夏普比率的映射
            log_likelihoods: 状态数到对数似然值的映射（可选）
            title: 图表标题
            
        返回:
            matplotlib Figure对象
        """
        n_states_list = sorted(sharpe_ratios.keys())
        sharpes = [sharpe_ratios[s] for s in n_states_list]
        
        fig, ax1 = plt.subplots(figsize=(12, 6))
        
        # 绘制夏普比率
        color = 'tab:blue'
        ax1.set_xlabel('状态数')
        ax1.set_ylabel('夏普比率', color=color)
        bars = ax1.bar([str(s) for s in n_states_list], sharpes, color=color, alpha=0.7)
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom' if height >= 0 else 'top')
        
        # 标记最佳夏普比率
        best_idx = np.argmax(sharpes)
        bars[best_idx].set_color('gold')
        bars[best_idx].set_edgecolor('black')
        bars[best_idx].set_linewidth(2)
        
        # 如果有对数似然值，绘制双轴图
        if log_likelihoods is not None:
            ax2 = ax1.twinx()
            color = 'tab:red'
            ax2.set_ylabel('对数似然值', color=color)
            likelihoods = [log_likelihoods[s] for s in n_states_list]
            ax2.plot([str(s) for s in n_states_list], likelihoods, 'o-', color=color, 
                    linewidth=2, markersize=8, label='对数似然值')
            ax2.tick_params(axis='y', labelcolor=color)
        
        ax1.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def save_figure(self, fig: plt.Figure, filename: str, dpi: int = 150):
        """
        保存图表到文件
        
        参数:
            fig: matplotlib Figure对象
            filename: 文件名
            dpi: 分辨率
        """
        fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        print(f"图表已保存到: {filename}")
