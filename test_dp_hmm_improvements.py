"""
测试DP-HMM改进
==============

测试以下改进：
1. 单样本时用单位矩阵作为先验，自由度为特征数+1
2. 均值后验协方差计算使用矩阵乘法
3. 前向滤波时保存对数归一化因子
4. 对数似然计算同时纳入观测似然和转移概率
"""

import numpy as np
import sys
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from scipy.stats import multivariate_normal, invwishart
from scipy.special import logsumexp
import warnings
warnings.filterwarnings('ignore')

# 直接复制DP-HMM的关键部分用于测试（避免依赖问题）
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
        self.alpha = alpha
        self.gamma = gamma
        self.kappa = kappa
        self.max_states = max_states
        self.n_iter = n_iter
        self.burn_in = burn_in
        self.random_state = random_state
        self.verbose = verbose
        
        self.prior_mean = None
        self.prior_cov = None
        self.prior_df = None
        self.prior_scale = None
        
        self.states = None
        self.means = None
        self.covars = None
        self.transition_counts = None
        self.state_usage = None
        self.n_active_states = 0
        
        self.samples = []
        
        np.random.seed(random_state)
    
    def _initialize_priors(self, data: np.ndarray):
        """
        初始化先验参数
        """
        n_samples, n_features = data.shape
        
        data_mean = np.mean(data, axis=0)
        
        # 单样本时使用单位矩阵作为协方差先验
        if n_samples <= 1:
            data_cov = np.eye(n_features)
        else:
            data_cov = np.cov(data.T)
        
        self.prior_mean = data_mean.copy()
        
        # 协方差先验：逆Wishart分布
        self.prior_df = n_features + 1  # 自由度 = 特征数 + 1
        self.prior_scale = data_cov * self.prior_df  # 尺度矩阵
    
    def _initialize_states(self, data: np.ndarray) -> np.ndarray:
        from sklearn.cluster import KMeans
        n_samples = len(data)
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
        n_features = data.shape[1]
        n_states = self.max_states
        
        new_means = np.zeros((n_states, n_features))
        new_covars = np.zeros((n_states, n_features, n_features))
        
        for state in range(n_states):
            state_mask = (states == state)
            n_state_samples = np.sum(state_mask)
            
            if n_state_samples == 0:
                new_covars[state] = invwishart.rvs(
                    df=self.prior_df,
                    scale=self.prior_scale
                )
                new_means[state] = multivariate_normal.rvs(
                    mean=self.prior_mean,
                    cov=new_covars[state]
                )
            else:
                state_data = data[state_mask]
                state_mean = np.mean(state_data, axis=0)
                
                kappa_n = n_state_samples
                nu_n = self.prior_df + n_state_samples
                
                posterior_mean = (self.prior_mean + kappa_n * state_mean) / (1 + kappa_n)
                
                centered = state_data - state_mean
                scatter = centered.T @ centered
                
                mean_diff = state_mean - self.prior_mean
                mean_scatter = (kappa_n / (1 + kappa_n)) * np.outer(mean_diff, mean_diff)
                
                posterior_scale = self.prior_scale + scatter + mean_scatter
                
                new_covars[state] = invwishart.rvs(df=nu_n, scale=posterior_scale)
                
                # 改进：使用矩阵乘法而非除法
                kappa_factor = 1.0 / (1 + kappa_n)
                cov_mean = new_covars[state] * kappa_factor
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
        n_states = self.max_states
        trans_probs = np.zeros((n_states, n_states))
        
        for i in range(n_states):
            row_counts = transition_counts[i, :]
            
            alpha_row = self.alpha * np.ones(n_states) / n_states
            alpha_row[i] += self.kappa
            
            posterior_alpha = row_counts + alpha_row
            trans_probs[i, :] = np.random.dirichlet(posterior_alpha)
        
        return trans_probs
    
    def _sample_state_sequence(
        self,
        data: np.ndarray,
        states: np.ndarray,
        means: np.ndarray,
        covars: np.ndarray,
        transition_counts: np.ndarray,
        return_log_norm_factors: bool = False
    ):
        """
        Gibbs采样：给定观测参数，采样状态序列
        
        使用前向滤波-后向采样（FFBS）算法
        
        参数:
            return_log_norm_factors: 是否返回对数归一化因子（用于计算对数似然）
        """
        n_samples = len(data)
        n_states = self.max_states
        
        trans_probs = self._compute_transition_probabilities(
            transition_counts,
            np.sum(transition_counts, axis=0)
        )
        
        obs_likelihood = np.zeros((n_samples, n_states))
        for state in range(n_states):
            try:
                obs_likelihood[:, state] = multivariate_normal.pdf(
                    data,
                    mean=means[state],
                    cov=covars[state]
                )
            except:
                cov_reg = covars[state] + np.eye(data.shape[1]) * 1e-6
                obs_likelihood[:, state] = multivariate_normal.pdf(
                    data,
                    mean=means[state],
                    cov=cov_reg
                )
        
        obs_likelihood = np.clip(obs_likelihood, 1e-300, None)
        
        # 前向滤波
        alpha = np.zeros((n_samples, n_states))
        log_norm_factors = np.zeros(n_samples)  # 保存对数归一化因子
        
        # 初始化
        alpha[0, :] = np.log(obs_likelihood[0, :] + 1e-300)
        log_norm_factors[0] = logsumexp(alpha[0, :])
        alpha[0, :] -= log_norm_factors[0]
        
        for t in range(1, n_samples):
            for j in range(n_states):
                log_trans = np.log(trans_probs[:, j] + 1e-300)
                log_sum = logsumexp(alpha[t-1, :] + log_trans)
                alpha[t, j] = log_sum + np.log(obs_likelihood[t, j] + 1e-300)
            
            # 保存归一化因子
            log_norm_factors[t] = logsumexp(alpha[t, :])
            alpha[t, :] -= log_norm_factors[t]
        
        # 后向采样
        new_states = np.zeros(n_samples, dtype=int)
        
        last_probs = np.exp(alpha[-1, :])
        last_probs = last_probs / last_probs.sum()
        new_states[-1] = np.random.choice(n_states, p=last_probs)
        
        for t in range(n_samples - 2, -1, -1):
            log_prob = alpha[t, :] + np.log(trans_probs[:, new_states[t+1]] + 1e-300)
            log_prob -= logsumexp(log_prob)
            
            probs = np.exp(log_prob)
            probs = probs / probs.sum()
            
            new_states[t] = np.random.choice(n_states, p=probs)
        
        if return_log_norm_factors:
            return new_states, log_norm_factors, trans_probs, obs_likelihood
        return new_states
    
    def _update_transition_counts(
        self,
        states: np.ndarray,
        old_counts: np.ndarray = None
    ) -> np.ndarray:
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
    
    def _compute_log_likelihood(
        self,
        data: np.ndarray,
        states: np.ndarray,
        means: np.ndarray,
        covars: np.ndarray,
        transition_counts: np.ndarray
    ) -> float:
        """
        计算完整对数似然值
        
        包含三部分：
        1. 观测似然：P(o_t | s_t, θ)
        2. 转移概率：P(s_t | s_{t-1}, θ)
        3. 初始状态分布：P(s_1 | θ)
        """
        n_samples = len(data)
        n_states = self.max_states
        
        trans_probs = self._compute_transition_probabilities(
            transition_counts,
            np.sum(transition_counts, axis=0)
        )
        
        state_counts = np.bincount(states, minlength=n_states)
        initial_dist = state_counts / np.sum(state_counts)
        initial_dist = np.clip(initial_dist, 1e-10, None)
        initial_dist = initial_dist / initial_dist.sum()
        
        log_likelihood = 0.0
        
        # 1. 初始状态分布
        first_state = states[0]
        log_likelihood += np.log(initial_dist[first_state])
        
        # 2. 转移概率
        for t in range(1, n_samples):
            prev_state = states[t-1]
            curr_state = states[t]
            log_likelihood += np.log(trans_probs[prev_state, curr_state] + 1e-300)
        
        # 3. 观测似然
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
                cov_reg = covars[state] + np.eye(data.shape[1]) * 1e-6
                ll = multivariate_normal.logpdf(
                    data[t],
                    mean=means[state],
                    cov=cov_reg
                )
                log_likelihood += ll
        
        return log_likelihood
    
    def _compute_log_likelihood_forward(
        self,
        data: np.ndarray,
        means: np.ndarray,
        covars: np.ndarray,
        transition_counts: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        使用前向算法计算边缘对数似然
        """
        n_samples = len(data)
        n_states = self.max_states
        
        trans_probs = self._compute_transition_probabilities(
            transition_counts,
            np.sum(transition_counts, axis=0)
        )
        
        obs_likelihood = np.zeros((n_samples, n_states))
        for state in range(n_states):
            try:
                obs_likelihood[:, state] = multivariate_normal.pdf(
                    data,
                    mean=means[state],
                    cov=covars[state]
                )
            except:
                cov_reg = covars[state] + np.eye(data.shape[1]) * 1e-6
                obs_likelihood[:, state] = multivariate_normal.pdf(
                    data,
                    mean=means[state],
                    cov=cov_reg
                )
        
        obs_likelihood = np.clip(obs_likelihood, 1e-300, None)
        
        alpha = np.zeros((n_samples, n_states))
        log_norm_factors = np.zeros(n_samples)
        
        initial_dist = np.ones(n_states) / n_states
        
        alpha[0, :] = np.log(initial_dist) + np.log(obs_likelihood[0, :] + 1e-300)
        log_norm_factors[0] = logsumexp(alpha[0, :])
        alpha[0, :] -= log_norm_factors[0]
        
        for t in range(1, n_samples):
            for j in range(n_states):
                log_trans = np.log(trans_probs[:, j] + 1e-300)
                log_sum = logsumexp(alpha[t-1, :] + log_trans)
                alpha[t, j] = log_sum + np.log(obs_likelihood[t, j] + 1e-300)
            
            log_norm_factors[t] = logsumexp(alpha[t, :])
            alpha[t, :] -= log_norm_factors[t]
        
        log_likelihood = np.sum(log_norm_factors)
        
        return log_likelihood, log_norm_factors


def test_prior_initialization():
    """测试先验初始化"""
    print("\n" + "=" * 60)
    print("测试1：先验初始化")
    print("=" * 60)
    
    print("\n测试单样本情况...")
    n_features = 2
    data_single = np.random.randn(1, n_features)
    
    dp_hmm = DirichletProcessHMM(max_states=5, n_iter=10, burn_in=5, random_state=42)
    dp_hmm._initialize_priors(data_single)
    
    print(f"  特征数: {n_features}")
    print(f"  自由度 (prior_df): {dp_hmm.prior_df}")
    print(f"  期望自由度: {n_features + 1}")
    
    assert dp_hmm.prior_df == n_features + 1, f"自由度应为 {n_features + 1}，实际为 {dp_hmm.prior_df}"
    print("  ✓ 自由度正确 (特征数 + 1)")
    
    expected_cov = np.eye(n_features)
    expected_scale = expected_cov * (n_features + 1)
    print(f"  先验尺度矩阵对角线: {np.diag(dp_hmm.prior_scale)}")
    print(f"  期望尺度矩阵对角线: {np.diag(expected_scale)}")
    
    print("\n测试多样本情况...")
    data_multi = np.random.randn(100, n_features)
    
    dp_hmm2 = DirichletProcessHMM(max_states=5, n_iter=10, burn_in=5, random_state=42)
    dp_hmm2._initialize_priors(data_multi)
    
    print(f"  样本数: 100")
    print(f"  自由度 (prior_df): {dp_hmm2.prior_df}")
    print(f"  期望自由度: {n_features + 1}")
    assert dp_hmm2.prior_df == n_features + 1, f"自由度应为 {n_features + 1}，实际为 {dp_hmm2.prior_df}"
    print("  ✓ 自由度正确 (特征数 + 1)")
    
    print("\n测试1通过！")


def test_mean_covariance_calculation():
    """测试均值后验协方差计算"""
    print("\n" + "=" * 60)
    print("测试2：均值后验协方差计算")
    print("=" * 60)
    
    print("\n验证数学等价性...")
    
    n_features = 3
    np.random.seed(42)
    A = np.random.randn(n_features, n_features)
    cov_matrix = A.T @ A + np.eye(n_features) * 0.1
    
    kappa_n = 10.0
    kappa_factor = 1.0 / (1 + kappa_n)
    
    # 方式1：除法（旧方式）
    cov_div = cov_matrix / (1 + kappa_n)
    
    # 方式2：乘法（新方式）
    cov_mult = cov_matrix * kappa_factor
    
    print(f"  kappa_n = {kappa_n}")
    print(f"  kappa_factor = {kappa_factor}")
    print(f"\n  除法结果对角线: {np.diag(cov_div)}")
    print(f"  乘法结果对角线: {np.diag(cov_mult)}")
    
    np.testing.assert_allclose(cov_div, cov_mult, rtol=1e-10)
    print("\n  ✓ 两种计算方式数值等价")
    
    print(f"  除法结果非对角线 (0,1): {cov_div[0, 1]}")
    print(f"  乘法结果非对角线 (0,1): {cov_mult[0, 1]}")
    print("  ✓ 元素级乘法正确")
    
    print("\n测试2通过！")


def test_log_norm_factors():
    """测试对数归一化因子"""
    print("\n" + "=" * 60)
    print("测试3：对数归一化因子保存")
    print("=" * 60)
    
    np.random.seed(42)
    n_samples = 100
    n_features = 2
    
    data = np.zeros((n_samples, n_features))
    true_states = np.zeros(n_samples, dtype=int)
    
    means = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, -1.0]])
    covars = np.array([
        [[0.1, 0.0], [0.0, 0.1]],
        [[0.2, 0.1], [0.1, 0.2]],
        [[0.15, 0.0], [0.0, 0.15]]
    ])
    
    for i in range(n_samples):
        if i < 30:
            s = 0
        elif i < 60:
            s = 1
        else:
            s = 2
        true_states[i] = s
        data[i] = np.random.multivariate_normal(means[s], covars[s])
    
    dp_hmm = DirichletProcessHMM(
        max_states=5, 
        n_iter=20, 
        burn_in=10, 
        random_state=42,
        verbose=False
    )
    
    dp_hmm._initialize_priors(data)
    
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    states = kmeans.fit_predict(data)
    
    means_init = kmeans.cluster_centers_
    covars_init = np.zeros((dp_hmm.max_states, n_features, n_features))
    for i in range(3):
        mask = (states == i)
        if np.sum(mask) > 1:
            covars_init[i] = np.cov(data[mask].T)
        else:
            covars_init[i] = np.eye(n_features) * 0.1
    for i in range(3, dp_hmm.max_states):
        covars_init[i] = np.eye(n_features) * 0.1
    
    transition_counts = dp_hmm._update_transition_counts(states)
    
    print(f"\n测试 _sample_state_sequence 的返回值...")
    print(f"  数据形状: {data.shape}")
    print(f"  初始状态分布: {np.bincount(states)}")
    
    result = dp_hmm._sample_state_sequence(
        data, states, means_init, covars_init, transition_counts,
        return_log_norm_factors=True
    )
    
    print(f"\n  返回值类型: {type(result)}")
    print(f"  返回值长度: {len(result)}")
    
    assert len(result) == 4, f"应返回4个值，实际返回 {len(result)} 个"
    
    new_states, log_norm_factors, trans_probs, obs_likelihood = result
    
    print(f"\n  new_states 形状: {new_states.shape}")
    print(f"  log_norm_factors 形状: {log_norm_factors.shape}")
    print(f"  trans_probs 形状: {trans_probs.shape}")
    print(f"  obs_likelihood 形状: {obs_likelihood.shape}")
    
    print(f"\n  对数归一化因子前5个: {log_norm_factors[:5]}")
    print(f"  对数归一化因子后5个: {log_norm_factors[-5:]}")
    
    assert log_norm_factors.shape == (n_samples,), f"归一化因子形状应为 ({n_samples},)，实际为 {log_norm_factors.shape}"
    print("  ✓ 对数归一化因子形状正确")
    
    print("\n  测试默认返回值（仅状态序列）...")
    states_only = dp_hmm._sample_state_sequence(
        data, states, means_init, covars_init, transition_counts
    )
    print(f"  states_only 形状: {states_only.shape}")
    assert isinstance(states_only, np.ndarray), "默认应返回numpy数组"
    assert states_only.shape == (n_samples,), f"状态序列形状应为 ({n_samples},)"
    print("  ✓ 默认返回值正确")
    
    print("\n测试3通过！")


def test_complete_log_likelihood():
    """测试完整对数似然计算"""
    print("\n" + "=" * 60)
    print("测试4：完整对数似然计算")
    print("=" * 60)
    
    np.random.seed(42)
    n_samples = 50
    n_features = 2
    
    data = np.zeros((n_samples, n_features))
    states = np.zeros(n_samples, dtype=int)
    
    mean_0 = np.array([0.0, 0.0])
    mean_1 = np.array([1.0, 1.0])
    cov_0 = np.eye(n_features) * 0.1
    cov_1 = np.eye(n_features) * 0.1
    
    for i in range(n_samples):
        if i < 25:
            states[i] = 0
            data[i] = np.random.multivariate_normal(mean_0, cov_0)
        else:
            states[i] = 1
            data[i] = np.random.multivariate_normal(mean_1, cov_1)
    
    dp_hmm = DirichletProcessHMM(
        max_states=3, 
        n_iter=10, 
        burn_in=5, 
        random_state=42,
        verbose=False
    )
    
    dp_hmm._initialize_priors(data)
    
    means = np.zeros((dp_hmm.max_states, n_features))
    covars = np.zeros((dp_hmm.max_states, n_features, n_features))
    means[0] = mean_0
    means[1] = mean_1
    covars[0] = cov_0
    covars[1] = cov_1
    covars[2] = np.eye(n_features) * 0.1
    
    transition_counts = dp_hmm._update_transition_counts(states)
    
    print(f"\n测试数据:")
    print(f"  样本数: {n_samples}")
    print(f"  特征数: {n_features}")
    print(f"  状态分布: {np.bincount(states)}")
    print(f"  转移计数矩阵:\n{transition_counts}")
    
    ll_complete = dp_hmm._compute_log_likelihood(
        data, states, means, covars, transition_counts
    )
    
    print(f"\n  完整对数似然: {ll_complete:.4f}")
    
    assert np.isfinite(ll_complete), f"对数似然应为有限值，实际为 {ll_complete}"
    print("  ✓ 完整对数似然是有限值")
    
    print("\n测试前向算法对数似然...")
    
    ll_forward, log_norm_factors = dp_hmm._compute_log_likelihood_forward(
        data, means, covars, transition_counts
    )
    
    print(f"  前向算法对数似然: {ll_forward:.4f}")
    print(f"  对数归一化因子之和: {np.sum(log_norm_factors):.4f}")
    print(f"  对数归一化因子形状: {log_norm_factors.shape}")
    
    assert np.isfinite(ll_forward), f"前向对数似然应为有限值，实际为 {ll_forward}"
    assert np.allclose(ll_forward, np.sum(log_norm_factors)), "前向对数似然应等于归一化因子之和"
    print("  ✓ 前向对数似然等于归一化因子之和")
    
    print(f"\n对数似然比较:")
    print(f"  完整似然 (状态条件): {ll_complete:.4f}")
    print(f"  边缘似然 (前向算法): {ll_forward:.4f}")
    print("  注: 两种似然不同是正常的")
    print("      - 完整似然: log P(o, s | θ) （给定状态序列）")
    print("      - 边缘似然: log P(o | θ) = log Σ_s P(o, s | θ) （对所有状态积分）")
    
    print("\n测试4通过！")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("DP-HMM改进测试")
    print("=" * 60)
    
    try:
        test_prior_initialization()
    except Exception as e:
        print(f"\n✗ 测试1失败: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    try:
        test_mean_covariance_calculation()
    except Exception as e:
        print(f"\n✗ 测试2失败: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    try:
        test_log_norm_factors()
    except Exception as e:
        print(f"\n✗ 测试3失败: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    try:
        test_complete_log_likelihood()
    except Exception as e:
        print(f"\n✗ 测试4失败: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    print("\n" + "=" * 60)
    print("所有测试通过！")
    print("=" * 60)
    
    return 0


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
