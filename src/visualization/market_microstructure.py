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


class MarketMicrostructure:
    """
    市场微观结构分析类，用于分析状态切换前后的市场变化
    """
    
    def __init__(self, window_before: int = 20, window_after: int = 20):
        """
        初始化市场微观结构分析器
        
        参数:
            window_before: 切换前观察窗口大小
            window_after: 切换后观察窗口大小
        """
        self.window_before = window_before
        self.window_after = window_after
    
    def detect_state_transitions(
        self,
        states: np.ndarray
    ) -> List[Tuple[int, int, int]]:
        """
        检测状态转换点
        
        参数:
            states: 状态序列
            
        返回:
            转换点列表，每个元素为 (转换索引, 源状态, 目标状态)
        """
        transitions = []
        for i in range(1, len(states)):
            if states[i] != states[i-1]:
                transitions.append((i, states[i-1], states[i]))
        return transitions
    
    def extract_transition_windows(
        self,
        transitions: List[Tuple[int, int, int]],
        returns: np.ndarray,
        volatility: np.ndarray = None,
        volume: np.ndarray = None
    ) -> Dict[Tuple[int, int], Dict]:
        """
        提取状态转换前后的窗口数据
        
        参数:
            transitions: 转换点列表
            returns: 收益率序列
            volatility: 波动率序列（可选）
            volume: 成交量序列（可选）
            
        返回:
            按转换类型分组的窗口数据
        """
        transition_data = {}
        
        for idx, from_state, to_state in transitions:
            # 确定窗口范围
            start_idx = max(0, idx - self.window_before)
            end_idx = min(len(returns), idx + self.window_after)
            
            # 提取数据
            window_returns = returns[start_idx:end_idx]
            
            # 对齐时间轴（以转换点为0点）
            relative_time = np.arange(start_idx - idx, end_idx - idx)
            
            # 构建数据字典
            key = (from_state, to_state)
            if key not in transition_data:
                transition_data[key] = {
                    'returns': [],
                    'volatility': [],
                    'volume': [],
                    'relative_time': [],
                    'count': 0
                }
            
            transition_data[key]['returns'].append(window_returns)
            transition_data[key]['relative_time'].append(relative_time)
            transition_data[key]['count'] += 1
            
            if volatility is not None:
                window_vol = volatility[start_idx:end_idx]
                transition_data[key]['volatility'].append(window_vol)
            
            if volume is not None:
                window_vol = volume[start_idx:end_idx]
                transition_data[key]['volume'].append(window_vol)
        
        return transition_data
    
    def calculate_transition_profiles(
        self,
        transition_data: Dict[Tuple[int, int], Dict]
    ) -> Dict[Tuple[int, int], Dict]:
        """
        计算转换轮廓（平均变化）
        
        参数:
            transition_data: 转换窗口数据
            
        返回:
            转换轮廓数据
        """
        profiles = {}
        
        for (from_state, to_state), data in transition_data.items():
            if data['count'] == 0:
                continue
            
            # 对齐所有窗口到相同的时间轴
            # 找到最常见的时间轴范围
            all_returns = []
            all_volatility = []
            all_volume = []
            
            for i in range(data['count']):
                returns = data['returns'][i]
                rel_time = data['relative_time'][i]
                
                # 创建以0为中心的时间轴
                time_idx = np.where(rel_time == 0)[0]
                if len(time_idx) > 0:
                    zero_pos = time_idx[0]
                    
                    # 提取转换前后的数据
                    before_returns = returns[:zero_pos][-self.window_before:]
                    after_returns = returns[zero_pos:][:self.window_after]
                    
                    # 填充到固定长度
                    before_padded = np.pad(before_returns, 
                                          (self.window_before - len(before_returns), 0),
                                          mode='constant', constant_values=np.nan)
                    after_padded = np.pad(after_returns,
                                         (0, self.window_after - len(after_returns)),
                                         mode='constant', constant_values=np.nan)
                    
                    all_returns.append(np.concatenate([before_padded, after_padded]))
                    
                    if data['volatility']:
                        vol = data['volatility'][i]
                        before_vol = vol[:zero_pos][-self.window_before:]
                        after_vol = vol[zero_pos:][:self.window_after]
                        before_vol_padded = np.pad(before_vol,
                                                   (self.window_before - len(before_vol), 0),
                                                   mode='constant', constant_values=np.nan)
                        after_vol_padded = np.pad(after_vol,
                                                  (0, self.window_after - len(after_vol)),
                                                  mode='constant', constant_values=np.nan)
                        all_volatility.append(np.concatenate([before_vol_padded, after_vol_padded]))
                    
                    if data['volume']:
                        vol_data = data['volume'][i]
                        before_vol_data = vol_data[:zero_pos][-self.window_before:]
                        after_vol_data = vol_data[zero_pos:][:self.window_after]
                        before_vol_padded = np.pad(before_vol_data,
                                                   (self.window_before - len(before_vol_data), 0),
                                                   mode='constant', constant_values=np.nan)
                        after_vol_padded = np.pad(after_vol_data,
                                                  (0, self.window_after - len(after_vol_data)),
                                                  mode='constant', constant_values=np.nan)
                        all_volume.append(np.concatenate([before_vol_padded, after_vol_padded]))
            
            if all_returns:
                returns_array = np.array(all_returns)
                
                # 计算统计值（忽略NaN）
                mean_returns = np.nanmean(returns_array, axis=0)
                std_returns = np.nanstd(returns_array, axis=0)
                cum_returns = np.nancumsum(returns_array, axis=1)
                mean_cum_returns = np.nanmean(cum_returns, axis=0)
                
                profiles[(from_state, to_state)] = {
                    'count': data['count'],
                    'relative_time': np.arange(-self.window_before, self.window_after),
                    'mean_returns': mean_returns,
                    'std_returns': std_returns,
                    'mean_cumulative_returns': mean_cum_returns,
                }
                
                if all_volatility:
                    vol_array = np.array(all_volatility)
                    profiles[(from_state, to_state)]['mean_volatility'] = np.nanmean(vol_array, axis=0)
                    profiles[(from_state, to_state)]['std_volatility'] = np.nanstd(vol_array, axis=0)
                
                if all_volume:
                    vol_array = np.array(all_volume)
                    profiles[(from_state, to_state)]['mean_volume'] = np.nanmean(vol_array, axis=0)
        
        return profiles
    
    def plot_transition_profile(
        self,
        profiles: Dict[Tuple[int, int], Dict],
        from_state: int,
        to_state: int,
        state_labels: Dict[int, str] = None,
        title: str = None
    ) -> plt.Figure:
        """
        绘制状态转换轮廓图
        
        参数:
            profiles: 转换轮廓数据
            from_state: 源状态
            to_state: 目标状态
            state_labels: 状态标签映射
            title: 图表标题
            
        返回:
            matplotlib Figure对象
        """
        key = (from_state, to_state)
        if key not in profiles:
            print(f"没有找到从状态{from_state}到状态{to_state}的转换数据")
            return None
        
        profile = profiles[key]
        
        from_label = state_labels.get(from_state, f'状态{from_state}') if state_labels else f'状态{from_state}'
        to_label = state_labels.get(to_state, f'状态{to_state}') if state_labels else f'状态{to_state}'
        
        n_plots = 2
        if 'mean_volatility' in profile:
            n_plots += 1
        if 'mean_volume' in profile:
            n_plots += 1
        
        fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4 * n_plots), sharex=True)
        if n_plots == 1:
            axes = [axes]
        
        if title is None:
            title = f'状态转换: {from_label} → {to_label} (共{profile["count"]}次转换)'
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plot_idx = 0
        
        rel_time = profile['relative_time']
        
        # 1. 累计收益率
        ax = axes[plot_idx]
        mean_cum = profile['mean_cumulative_returns']
        
        # 只绘制有数据的部分
        valid_mask = ~np.isnan(mean_cum)
        ax.plot(rel_time[valid_mask], mean_cum[valid_mask] * 100, 'b-', linewidth=2, label='平均累计收益率')
        
        # 标记转换点
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='转换点')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        # 标记转换前后区域
        ax.axvspan(-self.window_before, 0, color='lightblue', alpha=0.3, label='转换前')
        ax.axvspan(0, self.window_after, color='lightgreen', alpha=0.3, label='转换后')
        
        ax.set_ylabel('累计收益率(%)')
        ax.set_title('转换前后累计收益率变化')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        plot_idx += 1
        
        # 2. 收益率变化
        ax = axes[plot_idx]
        mean_ret = profile['mean_returns']
        std_ret = profile['std_returns']
        
        valid_mask = ~np.isnan(mean_ret)
        ax.bar(rel_time[valid_mask], mean_ret[valid_mask] * 100, alpha=0.7, color='steelblue', width=0.8)
        
        # 添加标准差带
        ax.fill_between(rel_time[valid_mask],
                       (mean_ret[valid_mask] - std_ret[valid_mask]) * 100,
                       (mean_ret[valid_mask] + std_ret[valid_mask]) * 100,
                       alpha=0.3, color='orange', label='±1标准差')
        
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        ax.set_ylabel('收益率(%)')
        ax.set_title('转换前后收益率变化')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        plot_idx += 1
        
        # 3. 波动率变化（如果有）
        if 'mean_volatility' in profile:
            ax = axes[plot_idx]
            mean_vol = profile['mean_volatility']
            std_vol = profile['std_volatility']
            
            valid_mask = ~np.isnan(mean_vol)
            ax.plot(rel_time[valid_mask], mean_vol[valid_mask], 'g-', linewidth=2, label='平均波动率')
            ax.fill_between(rel_time[valid_mask],
                           mean_vol[valid_mask] - std_vol[valid_mask],
                           mean_vol[valid_mask] + std_vol[valid_mask],
                           alpha=0.3, color='green')
            
            ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
            ax.set_ylabel('波动率')
            ax.set_title('转换前后波动率变化')
            ax.legend(loc='upper left')
            ax.grid(True, alpha=0.3)
            plot_idx += 1
        
        # 4. 成交量变化（如果有）
        if 'mean_volume' in profile:
            ax = axes[plot_idx]
            mean_vol = profile['mean_volume']
            
            valid_mask = ~np.isnan(mean_vol)
            ax.bar(rel_time[valid_mask], mean_vol[valid_mask], alpha=0.7, color='purple', width=0.8)
            
            ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
            ax.set_ylabel('成交量')
            ax.set_title('转换前后成交量变化')
            ax.grid(True, alpha=0.3)
            plot_idx += 1
        
        axes[-1].set_xlabel('相对时间 (转换点=0)')
        plt.tight_layout()
        return fig
    
    def plot_all_transitions(
        self,
        profiles: Dict[Tuple[int, int], Dict],
        state_labels: Dict[int, str] = None
    ) -> Dict[Tuple[int, int], plt.Figure]:
        """
        绘制所有状态转换的轮廓图
        
        参数:
            profiles: 转换轮廓数据
            state_labels: 状态标签映射
            
        返回:
            转换类型到图表的映射
        """
        figures = {}
        
        for (from_state, to_state), profile in profiles.items():
            fig = self.plot_transition_profile(
                profiles, from_state, to_state, state_labels
            )
            if fig is not None:
                figures[(from_state, to_state)] = fig
        
        return figures
    
    def analyze_transition_impact(
        self,
        profiles: Dict[Tuple[int, int], Dict],
        state_labels: Dict[int, int] = None
    ) -> pd.DataFrame:
        """
        分析状态转换的影响
        
        参数:
            profiles: 转换轮廓数据
            state_labels: 状态标签映射
            
        返回:
            转换影响分析DataFrame
        """
        results = []
        
        for (from_state, to_state), profile in profiles.items():
            rel_time = profile['relative_time']
            mean_ret = profile['mean_returns']
            mean_cum = profile['mean_cumulative_returns']
            
            # 找到转换点位置
            zero_idx = np.where(rel_time == 0)[0][0] if len(np.where(rel_time == 0)[0]) > 0 else len(rel_time) // 2
            
            # 计算转换前后的统计
            before_mask = rel_time < 0
            after_mask = rel_time >= 0
            
            # 收益率统计
            before_returns = mean_ret[before_mask]
            after_returns = mean_ret[after_mask]
            
            # 累计收益率
            before_cum = mean_cum[before_mask]
            after_cum = mean_cum[after_mask]
            
            # 计算变化
            from_label = state_labels.get(from_state, f'状态{from_state}') if state_labels else f'状态{from_state}'
            to_label = state_labels.get(to_state, f'状态{to_state}') if state_labels else f'状态{to_state}'
            
            result = {
                '转换类型': f'{from_label} → {to_label}',
                '转换次数': profile['count'],
                '转换前平均收益率(%)': np.nanmean(before_returns) * 100 if len(before_returns) > 0 else np.nan,
                '转换后平均收益率(%)': np.nanmean(after_returns) * 100 if len(after_returns) > 0 else np.nan,
                '收益率变化(%)': (np.nanmean(after_returns) - np.nanmean(before_returns)) * 100 if len(before_returns) > 0 and len(after_returns) > 0 else np.nan,
                '转换前累计收益率(%)': before_cum[-1] * 100 if len(before_cum) > 0 else np.nan,
                '转换后累计收益率(%)': after_cum[-1] * 100 if len(after_cum) > 0 else np.nan,
            }
            
            if 'mean_volatility' in profile:
                mean_vol = profile['mean_volatility']
                before_vol = mean_vol[before_mask]
                after_vol = mean_vol[after_mask]
                
                result['转换前平均波动率'] = np.nanmean(before_vol) if len(before_vol) > 0 else np.nan
                result['转换后平均波动率'] = np.nanmean(after_vol) if len(after_vol) > 0 else np.nan
                result['波动率变化'] = (np.nanmean(after_vol) - np.nanmean(before_vol)) if len(before_vol) > 0 and len(after_vol) > 0 else np.nan
            
            results.append(result)
        
        return pd.DataFrame(results)
    
    def plot_transition_heatmap(
        self,
        transitions: List[Tuple[int, int, int]],
        n_states: int,
        state_labels: Dict[int, str] = None,
        title: str = '状态转换热力图'
    ) -> plt.Figure:
        """
        绘制状态转换热力图
        
        参数:
            transitions: 转换点列表
            n_states: 状态数量
            state_labels: 状态标签映射
            title: 图表标题
            
        返回:
            matplotlib Figure对象
        """
        # 统计转换次数
        transition_counts = np.zeros((n_states, n_states), dtype=int)
        
        for idx, from_state, to_state in transitions:
            transition_counts[from_state, to_state] += 1
        
        # 计算转换概率
        transition_probs = transition_counts.astype(float)
        row_sums = transition_counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        transition_probs = transition_probs / row_sums
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # 1. 转换次数热力图
        ax = axes[0]
        im = ax.imshow(transition_counts, cmap='YlOrRd', aspect='auto')
        
        labels = [state_labels.get(i, f'状态{i}') for i in range(n_states)] if state_labels else [f'状态{i}' for i in range(n_states)]
        
        ax.set_xticks(range(n_states))
        ax.set_yticks(range(n_states))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)
        ax.set_xlabel('目标状态')
        ax.set_ylabel('源状态')
        ax.set_title('状态转换次数', fontsize=12, fontweight='bold')
        
        # 添加数值标签
        for i in range(n_states):
            for j in range(n_states):
                ax.text(j, i, str(transition_counts[i, j]),
                       ha='center', va='center',
                       color='white' if transition_counts[i, j] > transition_counts.max()/2 else 'black')
        
        plt.colorbar(im, ax=ax, label='次数')
        
        # 2. 转换概率热力图
        ax = axes[1]
        im = ax.imshow(transition_probs, cmap='Blues', aspect='auto', vmin=0, vmax=1)
        
        ax.set_xticks(range(n_states))
        ax.set_yticks(range(n_states))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)
        ax.set_xlabel('目标状态')
        ax.set_ylabel('源状态')
        ax.set_title('状态转换概率', fontsize=12, fontweight='bold')
        
        # 添加数值标签
        for i in range(n_states):
            for j in range(n_states):
                ax.text(j, i, f'{transition_probs[i, j]:.3f}',
                       ha='center', va='center',
                       color='white' if transition_probs[i, j] > 0.5 else 'black')
        
        plt.colorbar(im, ax=ax, label='概率')
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
