"""
贝叶斯非参数隐马尔可夫模型（Dirichlet Process HMM）
==============================================

DP-HMM使用Dirichlet过程作为先验，允许模型自动从数据中学习最佳状态数量。
与固定状态数的HMM不同，DP-HMM的状态数可以随着数据量增加而增长。

主要方法：
1. 中餐馆过程(CRP)先验用于状态分配
2. Gibbs采样进行后验推断
3. 无限状态，但实际中会被数据截断

参考文献：
- Teh, Y. W., et al. (2006). "Hierarchical Dirichlet Processes".
- Fox, E. B., et al. (2011). "A Sticky HDP-HMM with Application to Speaker Diarization".
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.stats import multivariate_normal, invwishart, norm, gamma
from scipy.special import logsumexp
import warnings
warnings.filterwarnings('ignore')


@dataclass
class DPHMMResult:
    """DP-HMM结果数据类"""
    states: np.ndarray
    n_active_states: int
    transition_counts: np.ndarray
    state_usage: np.ndarray
    means: np.ndarray
    covars: np.ndarray
    log_likelihood: float
    state_labels: Dict[int, str] = None


class DirichletProcessHMM:
    """
    Dirichlet过程隐马尔可夫模型（DP-HMM）
    
    使用中餐馆过程(CRP)作为状态先验，允许无限状态数。
    实际推断中使用截断的Dirichlet过程或通过Gibbs采样探索状态空间。
    """
    
    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 1.0,
        kappa: float = 0.0,
        max_states: int = 20,
        n_iter: int = 500,
        burn_in: int = 200,
        random_state: int = 42,
        verbose: bool = False
    ):
        """
        初始化DP-HMM
        
        参数:
            alpha: CRP集中参数（控制新状态的生成概率）
            gamma: HDP层次集中参数
            kappa: 自转移增强参数（Sticky HDP-HMM）
            max_states: 最大状态数截断
            n_iter: Gibbs采样迭代次数
            burn_in: 预热期（丢弃前burn_in个样本）
            random_state: 随机种子
            verbose: 是否打印训练信息
        """
        self.alpha = alpha
        self.gamma = gamma
        self.kappa = kappa
        self.max_states = max_states
        self.n_iter = n_iter
        self.burn_in = burn_in
        self.random_state = random_state
        self.verbose = verbose
        
        # 超参数
        self.prior_mean = None
        self.prior_cov = None
        self.prior_df = None
        self.prior_scale = None
        
        # 学习到的参数
        self.states = None
        self.means = None
        self.covars = None
        self.transition_counts = None
        self.state_usage = None
        self.n_active_states = 0
        
        # 采样历史
        self.samples = []
        
        np.random.seed(random_state)
    
    def _initialize_priors(self, data: np.ndarray):
        """
        初始化先验参数
        
        使用数据驱动的先验：
        - 均值先验：数据均值
        - 协方差先验：数据协方差
        """
        n_samples, n_features = data.shape
        
        # 计算数据统计量
        data_mean = np.mean(data, axis=0)
        data_cov = np.cov(data.T) if n_samples > 1 else np.eye(n_features)
        
        # 均值先验：正态分布
        self.prior_mean = data_mean.copy()
        
        # 协方差先验：逆Wishart分布
        self.prior_df = n_features + 2  # 自由度
        self.prior_scale = data_cov * self.prior_df  # 尺度矩阵
    
    def _initialize_states(self, data: np.ndarray) -> np.ndarray:
        """
        初始化状态分配
        
        使用K-Means进行初始化
        """
        from sklearn.cluster import KMeans
        
        n_samples = len(data)
        
        # 初始使用较少的状态
        n_init_states = min(5, self.max_states)
        
        kmeans = KMeans(n_clusters=n_init_states, random_state=self.random_state, n_init=10)
        states = kmeans.fit_predict(data)
        
        return states
    
    def _sample_observation_parameters(
        self,
        data: np.ndarray,
        states: np.ndarray,
        current_means: np.ndarray,
        current_covars: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Gibbs采样：给定状态分配，采样观测参数（均值和协方差）
        
        使用正态-逆Wishart共轭先验
        """
        n_features = data.shape[1]
        n_states = self.max_states
        
        new_means = np.zeros((n_states, n_features))
        new_covars = np.zeros((n_states, n_features, n_features))
        
        for state in range(n_states):
            state_mask = (states == state)
            n_state_samples = np.sum(state_mask)
            
            if n_state_samples == 0:
                # 没有数据点分配到这个状态，使用先验采样
                # 从逆Wishart采样协方差
                new_covars[state] = invwishart.rvs(
                    df=self.prior_df,
                    scale=self.prior_scale
                )
                # 从正态采样均值
                new_means[state] = multivariate_normal.rvs(
                    mean=self.prior_mean,
                    cov=new_covars[state]
                )
            else:
                # 有数据点，计算后验
                state_data = data[state_mask]
                state_mean = np.mean(state_data, axis=0)
                
                # 后验参数
                kappa_n = n_state_samples
                nu_n = self.prior_df + n_state_samples
                
                # 后验均值
                posterior_mean = (self.prior_mean + kappa_n * state_mean) / (1 + kappa_n)
                
                # 后验尺度矩阵
                centered = state_data - state_mean
                scatter = centered.T @ centered
                
                # 均值差异导致的散射
                mean_diff = state_mean - self.prior_mean
                mean_scatter = (kappa_n / (1 + kappa_n)) * np.outer(mean_diff, mean_diff)
                
                posterior_scale = self.prior_scale + scatter + mean_scatter
                
                # 采样协方差（逆Wishart）
                new_covars[state] = invwishart.rvs(df=nu_n, scale=posterior_scale)
                
                # 采样均值（正态）
                cov_mean = new_covars[state] / (1 + kappa_n)
                new_means[state] = multivariate_normal.rvs(
                    mean=posterior_mean,
                    cov=cov_mean
                )
        
        return new_means, new_covars
    
    def _compute_transition_probabilities(
        self,
        transition_counts: np.ndarray,
        state_usage: np.ndarray
    ) -> np.ndarray:
        """
        计算转移概率（基于Sticky HDP-HMM）
        
        考虑自转移增强和Dirichlet过程先验
        """
        n_states = self.max_states
        trans_probs = np.zeros((n_states, n_states))
        
        for i in range(n_states):
            # 从状态i出发的转移计数
            row_counts = transition_counts[i, :]
            total_count = np.sum(row_counts)
            
            # Sticky HDP-HMM的转移概率计算
            # P(j|i) ∝ (m_j + α * β_j + κ * δ_ij) / (n_i + α + κ)
            # 简化版本：使用Dirichlet先验平滑
            
            # 添加Dirichlet先验平滑
            alpha_row = self.alpha * np.ones(n_states) / n_states
            alpha_row[i] += self.kappa  # 自转移增强
            
            # 后验Dirichlet参数
            posterior_alpha = row_counts + alpha_row
            
            # 采样转移概率
            trans_probs[i, :] = np.random.dirichlet(posterior_alpha)
        
        return trans_probs
    
    def _sample_state_sequence(
        self,
        data: np.ndarray,
        states: np.ndarray,
        means: np.ndarray,
        covars: np.ndarray,
        transition_counts: np.ndarray
    ) -> np.ndarray:
        """
        Gibbs采样：给定观测参数，采样状态序列
        
        使用前向滤波-后向采样（FFBS）算法
        """
        n_samples = len(data)
        n_states = self.max_states
        
        # 计算转移概率
        trans_probs = self._compute_transition_probabilities(
            transition_counts,
            np.sum(transition_counts, axis=0)
        )
        
        # 计算观测似然
        obs_likelihood = np.zeros((n_samples, n_states))
        for state in range(n_states):
            try:
                obs_likelihood[:, state] = multivariate_normal.pdf(
                    data,
                    mean=means[state],
                    cov=covars[state]
                )
            except:
                # 如果协方差矩阵奇异，添加小的正则化
                cov_reg = covars[state] + np.eye(data.shape[1]) * 1e-6
                obs_likelihood[:, state] = multivariate_normal.pdf(
                    data,
                    mean=means[state],
                    cov=cov_reg
                )
        
        # 添加小的平滑项避免数值下溢
        obs_likelihood = np.clip(obs_likelihood, 1e-300, None)
        
        # 前向滤波
        alpha = np.zeros((n_samples, n_states))
        
        # 初始化（使用均匀先验或基于数据的先验）
        alpha[0, :] = np.log(obs_likelihood[0, :] + 1e-300)
        alpha[0, :] -= logsumexp(alpha[0, :])  # 归一化
        
        for t in range(1, n_samples):
            for j in range(n_states):
                # log P(s_t=j | s_{1:t-1}, o_{1:t})
                # = log(sum_i P(s_t=j | s_{t-1}=i) * P(s_{t-1}=i | o_{1:t-1})) + log P(o_t | s_t=j)
                
                # 计算对数似然的加权和
                log_trans = np.log(trans_probs[:, j] + 1e-300)
                log_sum = logsumexp(alpha[t-1, :] + log_trans)
                alpha[t, j] = log_sum + np.log(obs_likelihood[t, j] + 1e-300)
            
            # 归一化避免数值下溢
            alpha[t, :] -= logsumexp(alpha[t, :])
        
        # 后向采样
        new_states = np.zeros(n_samples, dtype=int)
        
        # 采样最后一个状态
        last_probs = np.exp(alpha[-1, :])
        last_probs = last_probs / last_probs.sum()
        new_states[-1] = np.random.choice(n_states, p=last_probs)
        
        # 反向采样
        for t in range(n_samples - 2, -1, -1):
            # P(s_t | s_{t+1}, o_{1:T}) ∝ P(s_t | o_{1:t}) * P(s_{t+1} | s_t)
            log_prob = alpha[t, :] + np.log(trans_probs[:, new_states[t+1]] + 1e-300)
            log_prob -= logsumexp(log_prob)
            
            probs = np.exp(log_prob)
            probs = probs / probs.sum()
            
            new_states[t] = np.random.choice(n_states, p=probs)
        
        return new_states
    
    def _update_transition_counts(
        self,
        states: np.ndarray,
        old_counts: np.ndarray = None
    ) -> np.ndarray:
        """
        更新转移计数矩阵
        """
        n_states = self.max_states
        
        if old_counts is None:
            transition_counts = np.zeros((n_states, n_states), dtype=int)
        else:
            transition_counts = old_counts.copy()
            transition_counts.fill(0)
        
        for t in range(1, len(states)):
            i, j = states[t-1], states[t]
            transition_counts[i, j] += 1
        
        return transition_counts
    
    def fit(self, data: np.ndarray) -> DPHMMResult:
        """
        训练DP-HMM模型
        
        使用Gibbs采样进行后验推断
        """
        if self.verbose:
            print(f"开始训练DP-HMM模型...")
            print(f"数据形状: {data.shape}")
            print(f"最大状态数: {self.max_states}")
            print(f"迭代次数: {self.n_iter}")
            print(f"预热期: {self.burn_in}")
        
        n_samples, n_features = data.shape
        
        # 初始化先验
        self._initialize_priors(data)
        
        # 初始化状态
        states = self._initialize_states(data)
        
        # 初始化观测参数
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=self.max_states, random_state=self.random_state, n_init=10)
        kmeans.fit(data)
        
        means = kmeans.cluster_centers_
        covars = np.zeros((self.max_states, n_features, n_features))
        for i in range(self.max_states):
            covars[i] = np.eye(n_features) * 0.01
        
        # 初始化转移计数
        transition_counts = self._update_transition_counts(states)
        
        # Gibbs采样主循环
        self.samples = []
        best_log_likelihood = -np.inf
        best_states = states.copy()
        best_means = means.copy()
        best_covars = covars.copy()
        
        for iteration in range(self.n_iter):
            # 1. 采样观测参数
            means, covars = self._sample_observation_parameters(
                data, states, means, covars
            )
            
            # 2. 采样状态序列
            states = self._sample_state_sequence(
                data, states, means, covars, transition_counts
            )
            
            # 3. 更新转移计数
            transition_counts = self._update_transition_counts(states)
            
            # 计算对数似然（用于监控）
            current_ll = self._compute_log_likelihood(data, states, means, covars, transition_counts)
            
            # 保存样本（预热期后）
            if iteration >= self.burn_in:
                self.samples.append({
                    'iteration': iteration,
                    'states': states.copy(),
                    'means': means.copy(),
                    'covars': covars.copy(),
                    'transition_counts': transition_counts.copy(),
                    'log_likelihood': current_ll
                })
                
                # 跟踪最佳模型
                if current_ll > best_log_likelihood:
                    best_log_likelihood = current_ll
                    best_states = states.copy()
                    best_means = means.copy()
                    best_covars = covars.copy()
            
            if self.verbose and (iteration + 1) % 50 == 0:
                n_active = len(np.unique(states))
                print(f"迭代 {iteration+1}/{self.n_iter}, "
                      f"活跃状态数: {n_active}, "
                      f"对数似然: {current_ll:.2f}")
        
        # 使用最佳样本或聚合样本
        if self.samples:
            # 计算状态使用频率
            all_states = np.array([s['states'] for s in self.samples])
            state_usage = np.zeros(self.max_states)
            for state in range(self.max_states):
                state_usage[state] = np.mean(all_states == state)
            
            # 确定活跃状态（使用频率超过阈值）
            active_threshold = 0.01
            active_states = np.where(state_usage > active_threshold)[0]
            n_active_states = len(active_states)
            
            if self.verbose:
                print(f"\n模型训练完成！")
                print(f"最佳对数似然: {best_log_likelihood:.2f}")
                print(f"活跃状态数: {n_active_states}")
                print(f"活跃状态: {active_states}")
        else:
            # 没有足够的样本，使用最后一个状态
            state_usage = np.zeros(self.max_states)
            for state in np.unique(best_states):
                state_usage[state] = np.mean(best_states == state)
            n_active_states = len(np.unique(best_states))
            active_states = np.unique(best_states)
        
        # 保存结果
        self.states = best_states
        self.means = best_means
        self.covars = best_covars
        self.transition_counts = transition_counts
        self.state_usage = state_usage
        self.n_active_states = n_active_states
        
        # 标记状态
        state_labels = self._label_states(data, best_states, active_states)
        
        result = DPHMMResult(
            states=best_states,
            n_active_states=n_active_states,
            transition_counts=transition_counts,
            state_usage=state_usage,
            means=best_means,
            covars=best_covars,
            log_likelihood=best_log_likelihood,
            state_labels=state_labels
        )
        
        return result
    
    def _compute_log_likelihood(
        self,
        data: np.ndarray,
        states: np.ndarray,
        means: np.ndarray,
        covars: np.ndarray,
        transition_counts: np.ndarray
    ) -> float:
        """
        计算对数似然值
        """
        n_samples = len(data)
        log_likelihood = 0.0
        
        for t in range(n_samples):
            state = states[t]
            try:
                ll = multivariate_normal.logpdf(
                    data[t],
                    mean=means[state],
                    cov=covars[state]
                )
                log_likelihood += ll
            except:
                # 如果协方差矩阵奇异，添加小的正则化
                cov_reg = covars[state] + np.eye(data.shape[1]) * 1e-6
                ll = multivariate_normal.logpdf(
                    data[t],
                    mean=means[state],
                    cov=cov_reg
                )
                log_likelihood += ll
        
        return log_likelihood
    
    def _label_states(
        self,
        data: np.ndarray,
        states: np.ndarray,
        active_states: np.ndarray
    ) -> Dict[int, str]:
        """
        标记活跃状态
        
        基于波动率和收益率特征：
        - 低波动率、正/零收益率：正常/平稳
        - 中等波动率：震荡
        - 高波动率、负收益率：暴跌
        - 极高波动率、极端负收益率：流动性枯竭
        """
        n_features = data.shape[1] if len(data.shape) > 1 else 1
        
        state_stats = []
        for state in active_states:
            state_mask = (states == state)
            if np.sum(state_mask) > 0:
                state_data = data[state_mask]
                
                if n_features == 1:
                    return_mean = np.mean(state_data)
                    volatility = np.std(state_data)
                else:
                    return_mean = np.mean(state_data[:, 0])
                    volatility = np.std(state_data[:, 0])
                    # 如果有更多特征，可能是微观结构特征
                    if n_features >= 2:
                        # 第二特征可能是波动率
                        volatility = np.mean(state_data[:, 1])
                
                state_stats.append({
                    'state': state,
                    'return_mean': return_mean,
                    'volatility': volatility,
                    'usage': np.mean(state_mask)
                })
        
        if not state_stats:
            return {}
        
        # 按波动率排序
        state_stats.sort(key=lambda x: x['volatility'])
        
        # 标记状态
        labels = {}
        n_active = len(state_stats)
        
        for idx, stat in enumerate(state_stats):
            state = stat['state']
            vol = stat['volatility']
            ret = stat['return_mean']
            
            # 基于波动率分位数和收益率标记
            if idx == 0:
                # 最低波动率
                labels[state] = '平稳'
            elif idx == n_active - 1:
                # 最高波动率
                if ret < -0.001:  # 显著负收益
                    labels[state] = '流动性枯竭'
                else:
                    labels[state] = '极端波动'
            elif idx == n_active - 2:
                # 次高波动率
                if ret < 0:
                    labels[state] = '暴跌'
                else:
                    labels[state] = '高波动'
            else:
                # 中等波动率
                labels[state] = '震荡'
        
        return labels
    
    def predict(self, data: np.ndarray) -> np.ndarray:
        """
        预测新数据的状态
        
        使用学习到的参数进行Viterbi解码
        """
        if self.states is None:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        n_samples = len(data)
        n_states = self.max_states
        
        # 计算转移概率
        trans_probs = self._compute_transition_probabilities(
            self.transition_counts,
            self.state_usage
        )
        
        # 计算观测似然
        obs_likelihood = np.zeros((n_samples, n_states))
        for state in range(n_states):
            try:
                obs_likelihood[:, state] = multivariate_normal.pdf(
                    data, mean=self.means[state], cov=self.covars[state]
                )
            except:
                cov_reg = self.covars[state] + np.eye(data.shape[1]) * 1e-6
                obs_likelihood[:, state] = multivariate_normal.pdf(
                    data, mean=self.means[state], cov=cov_reg
                )
        
        # Viterbi算法
        obs_likelihood = np.clip(obs_likelihood, 1e-300, None)
        
        delta = np.zeros((n_samples, n_states))
        psi = np.zeros((n_samples, n_states), dtype=int)
        
        # 初始化
        delta[0, :] = np.log(obs_likelihood[0, :] + 1e-300)
        
        # 递推
        for t in range(1, n_samples):
            for j in range(n_states):
                log_trans = np.log(trans_probs[:, j] + 1e-300)
                max_val = np.max(delta[t-1, :] + log_trans)
                delta[t, j] = max_val + np.log(obs_likelihood[t, j] + 1e-300)
                psi[t, j] = np.argmax(delta[t-1, :] + log_trans)
        
        # 回溯
        states = np.zeros(n_samples, dtype=int)
        states[-1] = np.argmax(delta[-1, :])
        
        for t in range(n_samples - 2, -1, -1):
            states[t] = psi[t+1, states[t+1]]
        
        return states
    
    def get_state_info(self, data: np.ndarray = None) -> pd.DataFrame:
        """
        获取状态信息的DataFrame
        
        参数:
            data: 可选的数据，用于计算更详细的统计
        """
        if self.states is None:
            return pd.DataFrame()
        
        rows = []
        active_states = np.where(self.state_usage > 0.01)[0]
        
        for state in active_states:
            state_mask = (self.states == state)
            count = np.sum(state_mask)
            
            if count == 0:
                continue
            
            row = {
                '状态': state,
                '标签': self.result.state_labels.get(state, f'状态{state}') if hasattr(self, 'result') and self.result else f'状态{state}',
                '样本数': count,
                '使用频率': f"{self.state_usage[state]:.2%}",
                '状态均值': str(self.means[state].round(4)),
            }
            
            rows.append(row)
        
        return pd.DataFrame(rows)
    
    def generate_timing_signals(
        self,
        states: np.ndarray = None,
        state_labels: Dict[int, str] = None
    ) -> np.ndarray:
        """
        生成择时信号（基于DP-HMM状态）
        
        信号规则：
        - 平稳：轻微看多 (0.3)
        - 震荡：中性 (0.0)
        - 高波动：轻微看空 (-0.2)
        - 暴跌：看空 (-0.5)
        - 流动性枯竭：强看空 (-0.9)
        """
        if states is None:
            if self.states is None:
                raise ValueError("没有可用的状态序列")
            states = self.states
        
        # 使用训练时的标签或提供的标签
        labels = state_labels
        if labels is None and hasattr(self, 'result') and self.result:
            labels = self.result.state_labels
        
        # 默认信号映射
        signal_map = {
            '平稳': 0.3,
            '震荡': 0.0,
            '高波动': -0.2,
            '暴跌': -0.5,
            '流动性枯竭': -0.9,
            '极端波动': -0.7,
        }
        
        # 生成信号
        signals = np.zeros(len(states))
        for i, state in enumerate(states):
            state_label = labels.get(state, f'状态{state}') if labels else f'状态{state}'
            
            # 尝试找到匹配的标签
            signal = 0.0
            for key, value in signal_map.items():
                if key in state_label:
                    signal = value
                    break
            
            signals[i] = signal
        
        return signals
