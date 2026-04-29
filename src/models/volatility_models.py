"""
状态依赖的波动率预测模型
==========================

实现多种波动率预测模型，包括：
1. GARCH(p, q) - 广义自回归条件异方差
2. 状态依赖GARCH - 每个状态有独立的GARCH参数
3. 实现波动率（已实现波动率）预测
4. EWMA - 指数加权移动平均
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')


@dataclass
class VolatilityForecast:
    """波动率预测结果数据类"""
    forecast: np.ndarray
    variance: np.ndarray
    parameters: Dict
    model_type: str
    state: int = None


class GARCHModel:
    """
    GARCH(p, q)模型
    
    方差方程：σ²_t = ω + α_1 * ε²_{t-1} + ... + α_q * ε²_{t-q} 
                        + β_1 * σ²_{t-1} + ... + β_p * σ²_{t-p}
    """
    
    def __init__(self, p: int = 1, q: int = 1):
        """
        初始化GARCH模型
        
        参数:
            p: GARCH阶数（滞后方差项数）
            q: ARCH阶数（滞后平方残差项数）
        """
        self.p = p
        self.q = q
        self.parameters = None
        self.omega = None
        self.alpha = None
        self.beta = None
        self.is_fitted = False
        self.conditional_variance = None
    
    def _garch_likelihood(self, params: np.ndarray, returns: np.ndarray) -> float:
        """
        计算GARCH模型的负对数似然
        
        参数:
            params: 参数数组 [omega, alpha_1, ..., alpha_q, beta_1, ..., beta_p]
            returns: 收益率序列
            
        返回:
            负对数似然值（用于最小化）
        """
        n = len(returns)
        
        # 解析参数
        omega = params[0]
        alpha = params[1:self.q+1]
        beta = params[self.q+1:]
        
        # 确保参数非负
        if omega <= 0 or np.any(alpha < 0) or np.any(beta < 0):
            return np.inf
        
        # 确保平稳性：sum(alpha) + sum(beta) < 1
        if np.sum(alpha) + np.sum(beta) >= 1:
            return np.inf
        
        # 初始化方差
        variance = np.zeros(n)
        variance[0] = np.var(returns)  # 初始方差
        
        # 计算条件方差
        for t in range(1, n):
            # ARCH项：alpha * 滞后平方残差
            arch_term = 0
            for i in range(self.q):
                if t - i - 1 >= 0:
                    arch_term += alpha[i] * returns[t - i - 1] ** 2
            
            # GARCH项：beta * 滞后方差
            garch_term = 0
            for i in range(self.p):
                if t - i - 1 >= 0:
                    garch_term += beta[i] * variance[t - i - 1]
            
            variance[t] = omega + arch_term + garch_term
        
        # 计算对数似然（假设正态分布）
        log_likelihood = -0.5 * np.sum(
            np.log(2 * np.pi * variance[1:]) + returns[1:] ** 2 / variance[1:]
        )
        
        return -log_likelihood  # 返回负值用于最小化
    
    def fit(self, returns: np.ndarray) -> 'GARCHModel':
        """
        拟合GARCH模型
        
        参数:
            returns: 收益率序列
            
        返回:
            拟合后的模型
        """
        n = len(returns)
        
        # 初始参数猜测
        # omega: 较小的值
        # alpha: 通常在0.05-0.2之间
        # beta: 通常在0.7-0.9之间
        initial_params = np.zeros(1 + self.p + self.q)
        initial_params[0] = 0.0001  # omega
        initial_params[1:self.q+1] = 0.1  # alpha
        initial_params[self.q+1:] = 0.8  # beta
        
        # 参数约束：所有参数 >= 0
        bounds = [(1e-10, None)]  # omega > 0
        bounds += [(0, 1) for _ in range(self.q)]  # alpha in [0,1]
        bounds += [(0, 1) for _ in range(self.p)]  # beta in [0,1]
        
        # 约束：sum(alpha) + sum(beta) < 1
        constraints = ({
            'type': 'ineq',
            'fun': lambda x: 1 - np.sum(x[1:self.q+1]) - np.sum(x[self.q+1:])
        })
        
        # 使用SLSQP优化
        result = minimize(
            fun=self._garch_likelihood,
            x0=initial_params,
            args=(returns,),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 500, 'disp': False}
        )
        
        if not result.success:
            warnings.warn(f"GARCH拟合可能未收敛: {result.message}")
        
        # 保存参数
        self.parameters = result.x
        self.omega = self.parameters[0]
        self.alpha = self.parameters[1:self.q+1]
        self.beta = self.parameters[self.q+1:]
        
        # 计算条件方差
        self.conditional_variance = self._compute_variance(returns)
        self.is_fitted = True
        
        return self
    
    def _compute_variance(self, returns: np.ndarray) -> np.ndarray:
        """
        计算条件方差
        """
        if not self.is_fitted:
            raise ValueError("模型尚未拟合")
        
        n = len(returns)
        variance = np.zeros(n)
        variance[0] = np.var(returns)
        
        for t in range(1, n):
            arch_term = 0
            for i in range(self.q):
                if t - i - 1 >= 0:
                    arch_term += self.alpha[i] * returns[t - i - 1] ** 2
            
            garch_term = 0
            for i in range(self.p):
                if t - i - 1 >= 0:
                    garch_term += self.beta[i] * variance[t - i - 1]
            
            variance[t] = self.omega + arch_term + garch_term
        
        return variance
    
    def forecast(self, returns: np.ndarray, horizon: int = 1) -> VolatilityForecast:
        """
        预测波动率
        
        参数:
            returns: 历史收益率序列
            horizon: 预测期数
            
        返回:
            VolatilityForecast对象
        """
        if not self.is_fitted:
            raise ValueError("模型尚未拟合")
        
        n = len(returns)
        
        # 计算历史方差
        variance = self._compute_variance(returns)
        
        # 多步预测
        forecast_variance = np.zeros(horizon)
        
        # 第一步预测
        last_arch = sum(self.alpha[i] * returns[n - i - 1] ** 2 for i in range(self.q))
        last_garch = sum(self.beta[i] * variance[n - i - 1] for i in range(self.p))
        
        forecast_variance[0] = self.omega + last_arch + last_garch
        
        # 多步预测：使用迭代方法
        for h in range(1, horizon):
            # 对于GARCH(1,1)，多步预测公式为：
            # E[σ²_{t+h}] = ω + (α+β) * (E[σ²_{t+h-1}] - ω)
            
            # 简化为GARCH(1,1)的情况
            if self.p == 1 and self.q == 1:
                forecast_variance[h] = (
                    self.omega + 
                    (self.alpha[0] + self.beta[0]) * (forecast_variance[h-1] - self.omega)
                )
            else:
                # 一般情况：使用长期方差
                # 长期方差 = ω / (1 - sum(alpha) - sum(beta))
                long_run_var = self.omega / (1 - np.sum(self.alpha) - np.sum(self.beta))
                persistence = np.sum(self.alpha) + np.sum(self.beta)
                
                forecast_variance[h] = (
                    long_run_var + persistence ** h * (forecast_variance[0] - long_run_var)
                )
        
        return VolatilityForecast(
            forecast=np.sqrt(forecast_variance),
            variance=forecast_variance,
            parameters={
                'omega': self.omega,
                'alpha': self.alpha,
                'beta': self.beta,
                'p': self.p,
                'q': self.q
            },
            model_type=f'GARCH({self.p},{self.q})'
        )


class StateDependentVolatility:
    """
    状态依赖的波动率预测模型
    
    每个状态有独立的波动率模型参数。
    可以使用：
    1. 状态特定的GARCH模型
    2. 状态特定的已实现波动率
    3. 状态特定的EWMA
    """
    
    def __init__(
        self,
        n_states: int,
        model_type: str = 'garch',
        p: int = 1,
        q: int = 1,
        ewma_lambda: float = 0.94
    ):
        """
        初始化状态依赖波动率模型
        
        参数:
            n_states: 状态数量
            model_type: 模型类型：'garch', 'ewma', 'realized'
            p: GARCH阶数
            q: ARCH阶数
            ewma_lambda: EWMA衰减参数
        """
        self.n_states = n_states
        self.model_type = model_type
        self.p = p
        self.q = q
        self.ewma_lambda = ewma_lambda
        
        # 每个状态的模型
        self.state_models: Dict[int, GARCHModel] = {}
        self.state_parameters: Dict[int, Dict] = {}
        self.is_fitted = False
    
    def fit(
        self,
        returns: np.ndarray,
        states: np.ndarray
    ) -> 'StateDependentVolatility':
        """
        拟合状态依赖波动率模型
        
        参数:
            returns: 收益率序列
            states: 状态序列
            
        返回:
            拟合后的模型
        """
        for state in range(self.n_states):
            state_mask = (states == state)
            state_returns = returns[state_mask]
            
            if len(state_returns) < 10:
                warnings.warn(f"状态 {state} 的样本数不足，跳过")
                continue
            
            if self.model_type == 'garch':
                # 每个状态拟合独立的GARCH模型
                model = GARCHModel(p=self.p, q=self.q)
                try:
                    model.fit(state_returns)
                    self.state_models[state] = model
                    self.state_parameters[state] = {
                        'omega': model.omega,
                        'alpha': model.alpha,
                        'beta': model.beta,
                        'persistence': np.sum(model.alpha) + np.sum(model.beta)
                    }
                except Exception as e:
                    warnings.warn(f"状态 {state} 的GARCH拟合失败: {e}")
                    # 使用简单的波动率估计
                    self.state_parameters[state] = {
                        'volatility': np.std(state_returns),
                        'variance': np.var(state_returns)
                    }
            
            elif self.model_type == 'ewma':
                # 计算状态特定的波动率（使用EWMA）
                # 这里简化为使用状态内的波动率
                self.state_parameters[state] = {
                    'volatility': np.std(state_returns),
                    'variance': np.var(state_returns),
                    'lambda': self.ewma_lambda
                }
            
            elif self.model_type == 'realized':
                # 使用已实现波动率
                self.state_parameters[state] = {
                    'volatility': np.std(state_returns),
                    'variance': np.var(state_returns),
                    'n_samples': len(state_returns)
                }
        
        self.is_fitted = True
        return self
    
    def forecast(
        self,
        returns: np.ndarray,
        states: np.ndarray,
        horizon: int = 1
    ) -> Dict[int, VolatilityForecast]:
        """
        预测各状态的波动率
        
        参数:
            returns: 历史收益率
            states: 状态序列
            horizon: 预测期数
            
        返回:
            各状态的波动率预测
        """
        if not self.is_fitted:
            raise ValueError("模型尚未拟合")
        
        forecasts = {}
        
        for state in range(self.n_states):
            if state not in self.state_models and state not in self.state_parameters:
                continue
            
            state_mask = (states == state)
            state_returns = returns[state_mask]
            
            if len(state_returns) < 1:
                continue
            
            if self.model_type == 'garch' and state in self.state_models:
                # 使用GARCH预测
                model = self.state_models[state]
                try:
                    forecast = model.forecast(state_returns, horizon)
                    forecast.state = state
                    forecasts[state] = forecast
                except Exception as e:
                    warnings.warn(f"状态 {state} 的预测失败: {e}")
                    # 使用简单预测
                    vol = np.std(state_returns)
                    forecasts[state] = VolatilityForecast(
                        forecast=np.full(horizon, vol),
                        variance=np.full(horizon, vol**2),
                        parameters=self.state_parameters.get(state, {}),
                        model_type='simple',
                        state=state
                    )
            else:
                # 使用简单波动率预测
                params = self.state_parameters.get(state, {})
                vol = params.get('volatility', np.std(state_returns))
                
                forecasts[state] = VolatilityForecast(
                    forecast=np.full(horizon, vol),
                    variance=np.full(horizon, vol**2),
                    parameters=params,
                    model_type=self.model_type,
                    state=state
                )
        
        return forecasts
    
    def get_state_volatility_info(self) -> pd.DataFrame:
        """
        获取各状态的波动率信息
        
        返回:
            包含状态波动率信息的DataFrame
        """
        if not self.is_fitted:
            return pd.DataFrame()
        
        rows = []
        for state in range(self.n_states):
            params = self.state_parameters.get(state, {})
            if not params:
                continue
            
            row = {
                '状态': state,
                '模型类型': self.model_type,
            }
            
            if 'omega' in params:
                row['omega'] = f"{params['omega']:.6f}"
                row['alpha'] = str(params.get('alpha', []))
                row['beta'] = str(params.get('beta', []))
                row['持续性'] = f"{params.get('persistence', 0):.4f}"
            
            if 'volatility' in params:
                row['波动率'] = f"{params['volatility']:.6f}"
                row['方差'] = f"{params['variance']:.6f}"
            
            rows.append(row)
        
        return pd.DataFrame(rows)


class EWMAModel:
    """
    指数加权移动平均（EWMA）波动率模型
    
    σ²_t = λ * σ²_{t-1} + (1 - λ) * r²_{t-1}
    """
    
    def __init__(self, lambda_param: float = 0.94):
        """
        初始化EWMA模型
        
        参数:
            lambda_param: 衰减参数（通常为0.94或0.97）
        """
        self.lambda_param = lambda_param
        self.conditional_variance = None
        self.is_fitted = False
    
    def fit(self, returns: np.ndarray) -> 'EWMAModel':
        """
        计算EWMA波动率
        
        参数:
            returns: 收益率序列
            
        返回:
            拟合后的模型
        """
        n = len(returns)
        variance = np.zeros(n)
        
        # 初始方差
        variance[0] = np.var(returns)
        
        # EWMA递推
        for t in range(1, n):
            variance[t] = (
                self.lambda_param * variance[t-1] +
                (1 - self.lambda_param) * returns[t-1] ** 2
            )
        
        self.conditional_variance = variance
        self.is_fitted = True
        
        return self
    
    def forecast(
        self,
        returns: np.ndarray,
        horizon: int = 1
    ) -> VolatilityForecast:
        """
        EWMA多步预测
        
        对于EWMA，多步预测等于一步预测（假设无均值回归）
        """
        if not self.is_fitted:
            # 临时拟合
            self.fit(returns)
        
        # EWMA的多步预测等于当前波动率
        # 因为EWMA假设没有均值回归
        last_variance = self.conditional_variance[-1]
        
        forecast_variance = np.full(horizon, last_variance)
        
        return VolatilityForecast(
            forecast=np.sqrt(forecast_variance),
            variance=forecast_variance,
            parameters={'lambda': self.lambda_param},
            model_type='EWMA'
        )


def calculate_realized_volatility(
    returns: np.ndarray,
    window: int = 20
) -> np.ndarray:
    """
    计算已实现波动率
    
    参数:
        returns: 收益率序列
        window: 滚动窗口大小
        
    返回:
        已实现波动率序列
    """
    n = len(returns)
    realized_vol = np.zeros(n)
    
    for i in range(window - 1, n):
        window_returns = returns[i-window+1:i+1]
        realized_vol[i] = np.sqrt(np.sum(window_returns ** 2))
    
    # 填充前window-1个值
    realized_vol[:window-1] = realized_vol[window-1]
    
    return realized_vol
