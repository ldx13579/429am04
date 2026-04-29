import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
from scipy.stats import poisson, gamma, norm
import warnings
warnings.filterwarnings('ignore')


@dataclass
class HSMMResult:
    """半隐马尔可夫模型结果数据类"""
    states: np.ndarray
    transition_matrix: np.ndarray
    means: np.ndarray
    covars: np.ndarray
    duration_params: Dict[int, Dict]
    log_likelihood: float
    state_labels: Dict[int, str] = None


class SemiMarkovModel:
    """
    半隐马尔可夫模型（HSMM）实现
    
    与标准HMM的区别：
    - 标准HMM假设状态持续时间服从几何分布（无记忆性）
    - HSMM允许状态持续时间服从任意分布，更符合实际市场波动周期
    """
    
    # 支持的持续时间分布类型
    DURATION_DISTRIBUTIONS = ['poisson', 'gamma', 'lognormal', 'fixed']
    
    def __init__(
        self,
        n_states: int = 3,
        duration_distribution: str = 'poisson',
        max_duration: int = 50,
        n_iter: int = 100,
        random_state: int = 42,
        verbose: bool = False
    ):
        """
        初始化半隐马尔可夫模型
        
        参数:
            n_states: 隐状态数量
            duration_distribution: 持续时间分布类型
                - 'poisson': 泊松分布
                - 'gamma': 伽马分布
                - 'lognormal': 对数正态分布
                - 'fixed': 固定持续时间
            max_duration: 最大持续时间
            n_iter: 最大迭代次数
            random_state: 随机种子
            verbose: 是否打印训练信息
        """
        self.n_states = n_states
        self.duration_distribution = duration_distribution
        self.max_duration = max_duration
        self.n_iter = n_iter
        self.random_state = random_state
        self.verbose = verbose
        
        # 模型参数
        self.startprob_ = None  # 初始概率
        self.transmat_ = None   # 转移概率矩阵（不包含自转移）
        self.means_ = None      # 观测均值
        self.covars_ = None     # 观测协方差
        self.duration_params_ = {}  # 持续时间分布参数
        
        self.result = None
        self.is_fitted = False
        self.state_durations = None
        
        np.random.seed(random_state)
    
    def _initialize_parameters(self, data: np.ndarray):
        """
        初始化模型参数
        
        参数:
            data: 观测数据
        """
        n_samples, n_features = data.shape
        
        # 初始化初始概率（均匀分布）
        self.startprob_ = np.ones(self.n_states) / self.n_states
        
        # 初始化转移概率矩阵（不包含自转移，因为持续时间由分布决定）
        self.transmat_ = np.ones((self.n_states, self.n_states)) / (self.n_states - 1)
        # 对角线元素设为0（不允许自转移，由持续时间控制）
        np.fill_diagonal(self.transmat_, 0)
        # 重新归一化
        row_sums = self.transmat_.sum(axis=1, keepdims=True)
        self.transmat_ = self.transmat_ / row_sums
        
        # 使用K-Means初始化观测分布参数
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=self.n_states, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(data)
        
        self.means_ = kmeans.cluster_centers_
        self.covars_ = np.zeros((self.n_states, n_features, n_features))
        
        for i in range(self.n_states):
            state_data = data[labels == i]
            if len(state_data) > 1:
                self.covars_[i] = np.cov(state_data.T)
            else:
                self.covars_[i] = np.eye(n_features) * 0.01
        
        # 初始化持续时间分布参数
        self._initialize_duration_params(labels)
    
    def _initialize_duration_params(self, states: np.ndarray):
        """
        初始化持续时间分布参数
        
        参数:
            states: 初始状态序列
        """
        # 计算实际持续时间
        durations_by_state = self._extract_durations(states)
        
        for state in range(self.n_states):
            state_durations = durations_by_state.get(state, [5])
            if not state_durations:
                state_durations = [5]
            
            if self.duration_distribution == 'poisson':
                # 泊松分布：λ为均值
                lambda_param = np.mean(state_durations)
                self.duration_params_[state] = {'lambda': max(1, lambda_param)}
            
            elif self.duration_distribution == 'gamma':
                # 伽马分布：形状参数k和尺度参数θ
                mean_dur = np.mean(state_durations)
                var_dur = np.var(state_durations) if np.var(state_durations) > 0 else 1
                # k = mean² / var, θ = var / mean
                k = max(1, mean_dur ** 2 / var_dur)
                theta = var_dur / mean_dur if mean_dur > 0 else 1
                self.duration_params_[state] = {'k': k, 'theta': theta}
            
            elif self.duration_distribution == 'lognormal':
                # 对数正态分布
                log_durations = np.log(np.clip(state_durations, 1, None))
                mu = np.mean(log_durations)
                sigma = np.std(log_durations) if np.std(log_durations) > 0 else 0.5
                self.duration_params_[state] = {'mu': mu, 'sigma': sigma}
            
            elif self.duration_distribution == 'fixed':
                # 固定持续时间
                self.duration_params_[state] = {'duration': int(np.mean(state_durations))}
    
    def _extract_durations(self, states: np.ndarray) -> Dict[int, List[int]]:
        """
        从状态序列中提取持续时间
        
        参数:
            states: 状态序列
            
        返回:
            各状态的持续时间列表
        """
        durations_by_state = {i: [] for i in range(self.n_states)}
        
        if len(states) == 0:
            return durations_by_state
        
        current_state = states[0]
        current_duration = 1
        
        for state in states[1:]:
            if state == current_state:
                current_duration += 1
            else:
                durations_by_state[current_state].append(current_duration)
                current_state = state
                current_duration = 1
        
        # 添加最后一个持续时间
        durations_by_state[current_state].append(current_duration)
        
        return durations_by_state
    
    def _duration_pmf(self, state: int, d: int) -> float:
        """
        计算持续时间概率质量函数
        
        参数:
            state: 状态
            d: 持续时间
            
        返回:
            P(D=d | state)
        """
        params = self.duration_params_[state]
        
        if self.duration_distribution == 'poisson':
            lambda_param = params['lambda']
            return poisson.pmf(d, lambda_param)
        
        elif self.duration_distribution == 'gamma':
            k = params['k']
            theta = params['theta']
            # 离散化伽马分布
            return gamma.cdf(d + 0.5, a=k, scale=theta) - gamma.cdf(d - 0.5, a=k, scale=theta)
        
        elif self.duration_distribution == 'lognormal':
            mu = params['mu']
            sigma = params['sigma']
            # 对数正态分布的离散化
            log_d = np.log(d) if d > 0 else 0
            z = (log_d - mu) / sigma
            return norm.pdf(z) / (d * sigma) if d > 0 else 0
        
        elif self.duration_distribution == 'fixed':
            return 1.0 if d == params['duration'] else 0.0
        
        return 0.0
    
    def _observation_likelihood(self, data: np.ndarray) -> np.ndarray:
        """
        计算观测概率
        
        参数:
            data: 观测数据
            
        返回:
            概率矩阵，形状为 (n_samples, n_states)
        """
        n_samples, n_features = data.shape
        likelihood = np.zeros((n_samples, self.n_states))
        
        for i in range(self.n_states):
            mean = self.means_[i]
            covar = self.covars_[i]
            
            # 确保协方差矩阵是正定的
            try:
                from scipy.stats import multivariate_normal
                likelihood[:, i] = multivariate_normal.pdf(data, mean=mean, cov=covar)
            except np.linalg.LinAlgError:
                # 如果协方差矩阵奇异，添加小的正则化项
                covar_reg = covar + np.eye(n_features) * 1e-6
                likelihood[:, i] = multivariate_normal.pdf(data, mean=mean, cov=covar_reg)
        
        return likelihood
    
    def _forward_algorithm(self, data: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        前向算法（HSMM版本）
        
        参数:
            data: 观测数据
            
        返回:
            (前向概率, 对数似然值)
        """
        n_samples = len(data)
        obs_likelihood = self._observation_likelihood(data)
        
        # 前向变量：alpha[t, i, d] 表示在时刻t，处于状态i，已持续d个时间步的概率
        # 简化实现：使用alpha[t, i] 表示在时刻t处于状态i的概率
        alpha = np.zeros((n_samples, self.n_states))
        
        # 初始化
        for i in range(self.n_states):
            # P(q_1=i) * P(o_1 | q_1=i) * P(d=1 | i)
            alpha[0, i] = self.startprob_[i] * obs_likelihood[0, i]
        
        # 递推
        for t in range(1, n_samples):
            for j in range(self.n_states):
                # 考虑所有可能的前一个状态i
                sum_prob = 0.0
                
                for i in range(self.n_states):
                    if i != j:
                        # 从状态i转移到j，计算i的可能持续时间
                        # 简化：假设前一时刻在状态i，现在转移到j
                        # 实际HSMM需要考虑持续时间分布，这里做简化
                        trans_prob = self.transmat_[i, j]
                        sum_prob += alpha[t-1, i] * trans_prob
                
                # 加上自循环（持续时间内）
                # 简化处理：使用持续时间的平均转移
                # 添加极小平滑项，限制分母不为零
                eps = 1e-10
                denominator = self._duration_pmf(j, 1)
                if denominator > eps:
                    stay_prob = self._duration_pmf(j, 2) / (denominator + eps)
                else:
                    stay_prob = 0.9
                
                # 添加极小平滑项，确保概率在合理范围内
                stay_prob = min(0.99, max(0.01, stay_prob))
                sum_prob += alpha[t-1, j] * stay_prob
                
                alpha[t, j] = sum_prob * obs_likelihood[t, j]
        
        # 计算对数似然
        log_likelihood = np.log(np.sum(alpha[-1, :]) + 1e-300)
        
        return alpha, log_likelihood
    
    def _viterbi_algorithm(self, data: np.ndarray) -> np.ndarray:
        """
        Viterbi算法（HSMM版本），寻找最优状态序列
        
        参数:
            data: 观测数据
            
        返回:
            最优状态序列
        """
        n_samples = len(data)
        obs_likelihood = self._observation_likelihood(data)
        
        # 初始化
        delta = np.zeros((n_samples, self.n_states))
        psi = np.zeros((n_samples, self.n_states), dtype=int)
        
        for i in range(self.n_states):
            delta[0, i] = np.log(self.startprob_[i] + 1e-300) + np.log(obs_likelihood[0, i] + 1e-300)
        
        # 递推
        for t in range(1, n_samples):
            for j in range(self.n_states):
                # 计算所有可能的前一个状态
                max_prob = -np.inf
                best_prev_state = 0
                
                for i in range(self.n_states):
                    if i == j:
                        # 持续在同一状态
                        # 添加极小平滑项，限制分母不为零
                        eps = 1e-10
                        denominator = self._duration_pmf(j, 1)
                        if denominator > eps:
                            stay_prob = self._duration_pmf(j, 2) / (denominator + eps)
                        else:
                            stay_prob = 0.9
                        
                        # 限制在合理范围内
                        stay_prob = min(0.99, max(0.01, stay_prob))
                        trans_prob_log = np.log(stay_prob + 1e-300)
                    else:
                        # 从i转移到j
                        trans_prob_log = np.log(self.transmat_[i, j] + 1e-300)
                    
                    current_prob = delta[t-1, i] + trans_prob_log
                    
                    if current_prob > max_prob:
                        max_prob = current_prob
                        best_prev_state = i
                
                delta[t, j] = max_prob + np.log(obs_likelihood[t, j] + 1e-300)
                psi[t, j] = best_prev_state
        
        # 回溯
        states = np.zeros(n_samples, dtype=int)
        states[-1] = np.argmax(delta[-1, :])
        
        for t in range(n_samples-2, -1, -1):
            states[t] = psi[t+1, states[t+1]]
        
        return states
    
    def fit(self, data: np.ndarray) -> HSMMResult:
        """
        训练半隐马尔可夫模型
        
        参数:
            data: 观测数据
            
        返回:
            HSMMResult对象
        """
        if self.verbose:
            print(f"开始训练HSMM模型，状态数: {self.n_states}")
            print(f"持续时间分布: {self.duration_distribution}")
        
        n_samples, n_features = data.shape
        
        # 初始化参数
        self._initialize_parameters(data)
        
        # EM算法迭代
        prev_log_likelihood = -np.inf
        
        for iteration in range(self.n_iter):
            # E步：计算前向后向概率
            try:
                alpha, log_likelihood = self._forward_algorithm(data)
                
                # 检查收敛
                if self.verbose:
                    print(f"迭代 {iteration+1}/{self.n_iter}, 对数似然: {log_likelihood:.4f}")
                
                if abs(log_likelihood - prev_log_likelihood) < 1e-6:
                    if self.verbose:
                        print("模型已收敛")
                    break
                
                prev_log_likelihood = log_likelihood
                
                # 简化的M步：使用Viterbi路径重新估计参数
                states = self._viterbi_algorithm(data)
                
                # 重新估计观测参数
                for i in range(self.n_states):
                    state_data = data[states == i]
                    if len(state_data) > 1:
                        self.means_[i] = np.mean(state_data, axis=0)
                        self.covars_[i] = np.cov(state_data.T)
                    elif len(state_data) == 1:
                        self.means_[i] = state_data[0]
                
                # 重新估计转移概率
                trans_counts = np.zeros((self.n_states, self.n_states))
                for t in range(1, n_samples):
                    i, j = states[t-1], states[t]
                    trans_counts[i, j] += 1
                
                # 归一化（排除自转移）
                for i in range(self.n_states):
                    row_sum = sum(trans_counts[i, j] for j in range(self.n_states) if j != i)
                    if row_sum > 0:
                        for j in range(self.n_states):
                            if j != i:
                                self.transmat_[i, j] = trans_counts[i, j] / row_sum
                
                # 重新估计持续时间参数
                self._initialize_duration_params(states)
                
            except Exception as e:
                if self.verbose:
                    print(f"迭代 {iteration+1} 出错: {e}")
                break
        
        # 最终预测
        states = self._viterbi_algorithm(data)
        _, final_log_likelihood = self._forward_algorithm(data)
        
        # 创建结果
        self.result = HSMMResult(
            states=states,
            transition_matrix=self.transmat_.copy(),
            means=self.means_.copy(),
            covars=self.covars_.copy(),
            duration_params=self.duration_params_.copy(),
            log_likelihood=final_log_likelihood
        )
        
        # 标记状态
        self._label_states(data)
        
        # 计算状态持续时间统计
        self._calculate_state_durations(states)
        
        self.is_fitted = True
        
        if self.verbose:
            print(f"HSMM模型训练完成，对数似然值: {final_log_likelihood:.2f}")
        
        return self.result
    
    def _label_states(self, data: np.ndarray):
        """
        根据特征值标记状态（与HMM相同）
        """
        if self.result is None:
            return
        
        state_stats = []
        for state in range(self.n_states):
            state_mask = (self.result.states == state)
            if np.sum(state_mask) > 0:
                state_data = data[state_mask]
                return_mean = np.mean(state_data[:, 0]) if data.shape[1] > 0 else 0
                volatility = np.std(state_data[:, 0]) if data.shape[1] > 0 else 0
                
                state_stats.append({
                    'state': state,
                    'return_mean': return_mean,
                    'volatility': volatility,
                })
        
        if len(state_stats) == 0:
            return
        
        # 按波动率排序
        state_stats.sort(key=lambda x: x['volatility'])
        
        if self.n_states == 3:
            high_vol_state = state_stats[-1]
            if high_vol_state['return_mean'] < 0:
                labels = {
                    state_stats[0]['state']: '平稳',
                    state_stats[1]['state']: '震荡',
                    state_stats[2]['state']: '暴跌'
                }
            else:
                labels = {
                    state_stats[0]['state']: '平稳',
                    state_stats[1]['state']: '震荡',
                    state_stats[2]['state']: '高波动'
                }
        else:
            labels = {}
            for i, stat in enumerate(state_stats):
                labels[stat['state']] = f'状态{i+1}'
        
        self.result.state_labels = labels
    
    def _calculate_state_durations(self, states: np.ndarray):
        """
        计算状态持续时间统计
        """
        durations_by_state = self._extract_durations(states)
        
        self.state_durations = {}
        for state, durations in durations_by_state.items():
            if durations:
                self.state_durations[state] = {
                    'durations': durations,
                    'mean': np.mean(durations),
                    'std': np.std(durations),
                    'min': np.min(durations),
                    'max': np.max(durations),
                    'count': len(durations)
                }
    
    def predict(self, data: np.ndarray) -> np.ndarray:
        """
        预测新数据的状态
        
        参数:
            data: 观测数据
            
        返回:
            状态序列
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        return self._viterbi_algorithm(data)
    
    def score(self, data: np.ndarray) -> float:
        """
        计算数据的对数似然值
        
        参数:
            data: 观测数据
            
        返回:
            对数似然值
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        _, log_likelihood = self._forward_algorithm(data)
        return log_likelihood
    
    def get_expected_duration(self, state: int) -> float:
        """
        计算期望停留时间
        
        参数:
            state: 状态索引
            
        返回:
            期望停留时间
        """
        params = self.duration_params_[state]
        
        if self.duration_distribution == 'poisson':
            return params['lambda']
        
        elif self.duration_distribution == 'gamma':
            return params['k'] * params['theta']
        
        elif self.duration_distribution == 'lognormal':
            mu = params['mu']
            sigma = params['sigma']
            return np.exp(mu + sigma**2 / 2)
        
        elif self.duration_distribution == 'fixed':
            return params['duration']
        
        return 0.0
    
    def get_state_info(self) -> pd.DataFrame:
        """
        获取状态信息的DataFrame
        
        返回:
            包含状态信息的DataFrame
        """
        if self.result is None or self.state_durations is None:
            return pd.DataFrame()
        
        rows = []
        for state in range(self.n_states):
            state_mask = (self.result.states == state)
            count = np.sum(state_mask)
            
            row = {
                '状态': state,
                '标签': self.result.state_labels.get(state, f'状态{state}') if self.result.state_labels else f'状态{state}',
                '样本数': count,
                '持续时间分布': self.duration_distribution,
            }
            
            # 添加持续时间参数
            if state in self.duration_params_:
                params = self.duration_params_[state]
                for key, value in params.items():
                    row[f'{key}参数'] = f"{value:.4f}"
            
            # 添加期望持续时间
            row['期望持续时间(5分钟)'] = f"{self.get_expected_duration(state):.2f}"
            
            # 添加实际统计
            if state in self.state_durations:
                stats = self.state_durations[state]
                row['实际平均持续时间'] = f"{stats['mean']:.2f}"
                row['持续时间标准差'] = f"{stats['std']:.2f}"
                row['持续时间段数'] = stats['count']
            
            rows.append(row)
        
        return pd.DataFrame(rows)
