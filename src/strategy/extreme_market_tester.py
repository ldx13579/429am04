"""
极端行情测试框架
==============

用于测试HMM模型在极端行情下的表现，包括：
1. 极端行情模拟器（模拟暴跌、暴涨、流动性枯竭等场景）
2. 波动率预测误差分析
3. 交易盈亏比对比
4. 模型对比框架
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class ExtremeMarketScenario:
    """极端行情场景数据类"""
    name: str
    prices: pd.Series
    returns: np.ndarray
    features: np.ndarray
    volatility: np.ndarray
    is_extreme: np.ndarray
    extreme_type: str


class ExtremeMarketSimulator:
    """
    极端行情模拟器
    
    可以模拟以下极端行情场景：
    1. 暴跌场景：连续大幅负收益率
    2. 暴涨场景：连续大幅正收益率
    3. 流动性枯竭：价差扩大、成交量萎缩、波动率飙升
    4. 闪崩：短时间内的极端下跌
    5. 波动率聚类：高波动持续期
    """
    
    def __init__(self, random_state: int = 42):
        """
        初始化极端行情模拟器
        
        参数:
            random_state: 随机种子
        """
        self.random_state = random_state
        np.random.seed(random_state)
    
    def simulate_normal_market(
        self,
        n_samples: int = 1000,
        base_price: float = 4000.0,
        daily_vol: float = 0.15,
        n_minutes_per_day: int = 78
    ) -> Tuple[pd.Series, np.ndarray, np.ndarray]:
        """
        模拟正常市场（基准场景）
        
        参数:
            n_samples: 样本数量
            base_price: 基准价格
            daily_vol: 年化波动率
            n_minutes_per_day: 每天的5分钟间隔数
            
        返回:
            (价格序列, 收益率序列, 波动率序列)
        """
        # 5分钟波动率
        min_vol = daily_vol / np.sqrt(252 * n_minutes_per_day)
        
        # 模拟收益率（随机游走）
        returns = np.random.normal(0, min_vol, n_samples)
        
        # 模拟价格
        prices = base_price * np.cumprod(1 + returns)
        prices = pd.Series(prices, index=pd.date_range(
            start='2023-01-01', periods=n_samples, freq='5min'
        ))
        
        # 计算滚动波动率
        volatility = pd.Series(returns).rolling(window=20, min_periods=1).std().values
        
        return prices, returns, volatility
    
    def simulate_crash_scenario(
        self,
        n_samples: int = 1000,
        base_price: float = 4000.0,
        crash_start: int = 500,
        crash_duration: int = 50,
        crash_magnitude: float = -0.30,
        pre_crash_vol: float = 0.15,
        post_crash_vol: float = 0.40
    ) -> ExtremeMarketScenario:
        """
        模拟暴跌场景
        
        参数:
            n_samples: 总样本数
            base_price: 基准价格
            crash_start: 暴跌开始位置
            crash_duration: 暴跌持续时间
            crash_magnitude: 暴跌幅度（负数）
            pre_crash_vol: 暴跌前波动率
            post_crash_vol: 暴跌后波动率
            
        返回:
            ExtremeMarketScenario对象
        """
        n_minutes_per_day = 78
        
        # 初始化收益率
        returns = np.zeros(n_samples)
        is_extreme = np.zeros(n_samples, dtype=bool)
        volatility = np.zeros(n_samples)
        
        # 暴跌前：正常市场
        pre_crash_min_vol = pre_crash_vol / np.sqrt(252 * n_minutes_per_day)
        returns[:crash_start] = np.random.normal(0, pre_crash_min_vol, crash_start)
        volatility[:crash_start] = pd.Series(returns[:crash_start]).rolling(
            window=20, min_periods=1
        ).std().values
        
        # 暴跌期：大幅负收益率
        # 总跌幅分配到暴跌持续期
        crash_return_per_period = (1 + crash_magnitude) ** (1 / crash_duration) - 1
        # 添加噪声
        crash_vol = post_crash_vol / np.sqrt(252 * n_minutes_per_day)
        
        for i in range(crash_duration):
            returns[crash_start + i] = crash_return_per_period + np.random.normal(0, crash_vol * 2)
            is_extreme[crash_start + i] = True
            volatility[crash_start + i] = crash_vol * 3
        
        # 暴跌后：高波动率市场
        post_crash_start = crash_start + crash_duration
        post_crash_samples = n_samples - post_crash_start
        
        if post_crash_samples > 0:
            post_crash_min_vol = post_crash_vol / np.sqrt(252 * n_minutes_per_day)
            returns[post_crash_start:] = np.random.normal(0, post_crash_min_vol, post_crash_samples)
            # 暴跌后一段时间仍标记为极端
            extreme_after = min(100, post_crash_samples)
            is_extreme[post_crash_start:post_crash_start + extreme_after] = True
            
            vol_series = pd.Series(returns[post_crash_start:]).rolling(
                window=20, min_periods=1
            ).std().values
            volatility[post_crash_start:] = vol_series
        
        # 计算价格
        prices = base_price * np.cumprod(1 + returns)
        prices = pd.Series(prices, index=pd.date_range(
            start='2023-01-01', periods=n_samples, freq='5min'
        ))
        
        # 构建特征矩阵（收益率、波动率、价差等）
        features = self._build_features(returns, volatility, is_extreme)
        
        return ExtremeMarketScenario(
            name='暴跌场景',
            prices=prices,
            returns=returns,
            features=features,
            volatility=volatility,
            is_extreme=is_extreme,
            extreme_type='crash'
        )
    
    def simulate_liquidity_dryup(
        self,
        n_samples: int = 1000,
        base_price: float = 4000.0,
        dryup_start: int = 400,
        dryup_duration: int = 100,
        base_vol: float = 0.15,
        dryup_vol: float = 0.50
    ) -> ExtremeMarketScenario:
        """
        模拟流动性枯竭场景
        
        特征：
        1. 买卖价差急剧扩大
        2. 成交量萎缩
        3. 波动率飙升
        4. 价格可能大幅波动
        
        参数:
            n_samples: 总样本数
            base_price: 基准价格
            dryup_start: 流动性枯竭开始位置
            dryup_duration: 枯竭持续时间
            base_vol: 基准波动率
            dryup_vol: 枯竭时期波动率
            
        返回:
            ExtremeMarketScenario对象
        """
        n_minutes_per_day = 78
        
        returns = np.zeros(n_samples)
        is_extreme = np.zeros(n_samples, dtype=bool)
        volatility = np.zeros(n_samples)
        
        # 正常期
        normal_min_vol = base_vol / np.sqrt(252 * n_minutes_per_day)
        returns[:dryup_start] = np.random.normal(0, normal_min_vol, dryup_start)
        volatility[:dryup_start] = pd.Series(returns[:dryup_start]).rolling(
            window=20, min_periods=1
        ).std().values
        
        # 流动性枯竭期
        dryup_end = dryup_start + dryup_duration
        dryup_vol_period = dryup_vol / np.sqrt(252 * n_minutes_per_day)
        
        # 价格可能大幅波动（模拟流动性不足导致的价格跳跃）
        for i in range(dryup_start, dryup_end):
            # 价格跳跃
            if np.random.random() < 0.1:  # 10%概率发生跳跃
                jump_magnitude = np.random.choice([-1, 1]) * np.random.uniform(0.005, 0.02)
                returns[i] = jump_magnitude + np.random.normal(0, dryup_vol_period)
            else:
                returns[i] = np.random.normal(0, dryup_vol_period * 2)
            
            is_extreme[i] = True
            volatility[i] = dryup_vol_period * 3
        
        # 恢复期
        if dryup_end < n_samples:
            recovery_samples = n_samples - dryup_end
            # 波动率逐渐下降
            decay_vol = np.linspace(dryup_vol, base_vol, recovery_samples)
            decay_min_vol = decay_vol / np.sqrt(252 * n_minutes_per_day)
            
            for i in range(recovery_samples):
                returns[dryup_end + i] = np.random.normal(0, decay_min_vol[i])
                volatility[dryup_end + i] = decay_min_vol[i]
            
            # 恢复期前半段仍标记为极端
            extreme_after = min(50, recovery_samples)
            is_extreme[dryup_end:dryup_end + extreme_after] = True
        
        # 计算价格
        prices = base_price * np.cumprod(1 + returns)
        prices = pd.Series(prices, index=pd.date_range(
            start='2023-01-01', periods=n_samples, freq='5min'
        ))
        
        # 构建特征矩阵
        features = self._build_features(returns, volatility, is_extreme)
        
        return ExtremeMarketScenario(
            name='流动性枯竭场景',
            prices=prices,
            returns=returns,
            features=features,
            volatility=volatility,
            is_extreme=is_extreme,
            extreme_type='liquidity_dryup'
        )
    
    def simulate_flash_crash(
        self,
        n_samples: int = 1000,
        base_price: float = 4000.0,
        crash_start: int = 600,
        crash_duration: int = 10,
        crash_magnitude: float = -0.15,
        recovery_duration: int = 30
    ) -> ExtremeMarketScenario:
        """
        模拟闪崩场景
        
        特征：短时间内急剧下跌，然后快速恢复
        
        参数:
            n_samples: 总样本数
            base_price: 基准价格
            crash_start: 闪崩开始位置
            crash_duration: 闪崩持续时间（通常很短）
            crash_magnitude: 闪崩幅度
            recovery_duration: 恢复时间
            
        返回:
            ExtremeMarketScenario对象
        """
        n_minutes_per_day = 78
        base_vol = 0.15
        flash_vol = 0.80
        
        returns = np.zeros(n_samples)
        is_extreme = np.zeros(n_samples, dtype=bool)
        volatility = np.zeros(n_samples)
        
        # 正常期
        normal_min_vol = base_vol / np.sqrt(252 * n_minutes_per_day)
        returns[:crash_start] = np.random.normal(0, normal_min_vol, crash_start)
        volatility[:crash_start] = pd.Series(returns[:crash_start]).rolling(
            window=20, min_periods=1
        ).std().values
        
        # 闪崩期：急剧下跌
        crash_return_per_period = (1 + crash_magnitude) ** (1 / crash_duration) - 1
        flash_min_vol = flash_vol / np.sqrt(252 * n_minutes_per_day)
        
        for i in range(crash_duration):
            returns[crash_start + i] = crash_return_per_period + np.random.normal(0, flash_min_vol)
            is_extreme[crash_start + i] = True
            volatility[crash_start + i] = flash_min_vol * 5
        
        # 恢复期：快速反弹
        recovery_start = crash_start + crash_duration
        recovery_end = recovery_start + recovery_duration
        
        # 计算需要的恢复幅度
        needed_return = (1 / (1 + crash_magnitude)) ** (1 / recovery_duration) - 1
        
        for i in range(recovery_duration):
            if recovery_start + i < n_samples:
                returns[recovery_start + i] = needed_return + np.random.normal(0, flash_min_vol * 0.5)
                is_extreme[recovery_start + i] = True
                volatility[recovery_start + i] = flash_min_vol * 3
        
        # 闪崩后
        post_flash_start = recovery_end
        if post_flash_start < n_samples:
            post_samples = n_samples - post_flash_start
            returns[post_flash_start:] = np.random.normal(0, normal_min_vol * 1.5, post_samples)
            
            vol_series = pd.Series(returns[post_flash_start:]).rolling(
                window=20, min_periods=1
            ).std().values
            volatility[post_flash_start:] = vol_series
        
        # 计算价格
        prices = base_price * np.cumprod(1 + returns)
        prices = pd.Series(prices, index=pd.date_range(
            start='2023-01-01', periods=n_samples, freq='5min'
        ))
        
        # 构建特征矩阵
        features = self._build_features(returns, volatility, is_extreme)
        
        return ExtremeMarketScenario(
            name='闪崩场景',
            prices=prices,
            returns=returns,
            features=features,
            volatility=volatility,
            is_extreme=is_extreme,
            extreme_type='flash_crash'
        )
    
    def _build_features(
        self,
        returns: np.ndarray,
        volatility: np.ndarray,
        is_extreme: np.ndarray
    ) -> np.ndarray:
        """
        构建特征矩阵
        
        特征包括：
        1. 收益率
        2. 滚动波动率
        3. 模拟买卖价差（极端时期扩大）
        4. 模拟订单流不平衡
        5. 价格变化方向
        """
        n = len(returns)
        features = np.zeros((n, 5))
        
        # 特征1：收益率
        features[:, 0] = returns
        
        # 特征2：波动率
        features[:, 1] = volatility
        
        # 特征3：模拟价差（极端时期扩大）
        spread = np.ones(n) * 0.001  # 正常价差0.1%
        spread[is_extreme] = np.random.uniform(0.005, 0.02, size=np.sum(is_extreme))
        features[:, 2] = spread
        
        # 特征4：模拟订单流不平衡
        ofi = np.random.normal(0, 0.3, n)
        # 极端时期可能出现极端不平衡
        ofi[is_extreme] = np.random.choice([-1, 1], size=np.sum(is_extreme)) * np.random.uniform(0.5, 1.0, size=np.sum(is_extreme))
        features[:, 3] = ofi
        
        # 特征5：价格变化方向
        features[:, 4] = np.sign(returns)
        
        return features


class VolatilityPredictionTester:
    """
    波动率预测测试器
    
    对比不同模型在极端行情下的波动率预测表现
    """
    
    def __init__(self):
        self.predictions = {}
        self.metrics = {}
    
    def calculate_prediction_errors(
        self,
        actual_vol: np.ndarray,
        predicted_vol: np.ndarray,
        mask: np.ndarray = None
    ) -> Dict[str, float]:
        """
        计算预测误差指标
        
        参数:
            actual_vol: 实际波动率
            predicted_vol: 预测波动率
            mask: 可选的遮罩（用于选择极端行情期）
            
        返回:
            包含各种误差指标的字典
        """
        if mask is not None:
            actual = actual_vol[mask]
            predicted = predicted_vol[mask]
        else:
            actual = actual_vol
            predicted = predicted_vol
        
        # 确保长度相同
        min_len = min(len(actual), len(predicted))
        actual = actual[:min_len]
        predicted = predicted[:min_len]
        
        # 避免零值
        eps = 1e-10
        actual = np.clip(actual, eps, None)
        predicted = np.clip(predicted, eps, None)
        
        # 计算误差指标
        mse = np.mean((actual - predicted) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(actual - predicted))
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        
        # 对数误差
        log_error = np.mean((np.log(actual) - np.log(predicted)) ** 2)
        
        # QLIKE损失（用于波动率预测评估）
        qlike = np.mean(actual / predicted - np.log(actual / predicted) - 1)
        
        # 方向准确性
        actual_changes = np.diff(actual)
        predicted_changes = np.diff(predicted)
        direction_accuracy = np.mean(np.sign(actual_changes) == np.sign(predicted_changes))
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'LogError': log_error,
            'QLIKE': qlike,
            'DirectionAccuracy': direction_accuracy
        }
    
    def evaluate_model(
        self,
        model_name: str,
        actual_vol: np.ndarray,
        predicted_vol: np.ndarray,
        is_extreme: np.ndarray = None
    ) -> Dict[str, Dict[str, float]]:
        """
        评估模型表现（分正常和极端行情）
        
        参数:
            model_name: 模型名称
            actual_vol: 实际波动率
            predicted_vol: 预测波动率
            is_extreme: 极端行情标记
            
        返回:
            分场景的评估指标
        """
        results = {}
        
        # 总体表现
        results['overall'] = self.calculate_prediction_errors(actual_vol, predicted_vol)
        
        # 分场景表现
        if is_extreme is not None:
            # 正常行情
            results['normal'] = self.calculate_prediction_errors(
                actual_vol, predicted_vol, mask=~is_extreme
            )
            
            # 极端行情
            if np.sum(is_extreme) > 0:
                results['extreme'] = self.calculate_prediction_errors(
                    actual_vol, predicted_vol, mask=is_extreme
                )
        
        self.predictions[model_name] = {
            'actual': actual_vol,
            'predicted': predicted_vol,
            'is_extreme': is_extreme
        }
        self.metrics[model_name] = results
        
        return results
    
    def compare_models(
        self,
        model_names: List[str] = None
    ) -> pd.DataFrame:
        """
        对比多个模型的表现
        
        参数:
            model_names: 要比较的模型名称列表
            
        返回:
            包含对比结果的DataFrame
        """
        if model_names is None:
            model_names = list(self.metrics.keys())
        
        rows = []
        for model_name in model_names:
            if model_name not in self.metrics:
                continue
            
            metrics = self.metrics[model_name]
            
            for scenario in metrics.keys():
                row = {
                    '模型': model_name,
                    '场景': scenario,
                }
                row.update(metrics[scenario])
                rows.append(row)
        
        return pd.DataFrame(rows)


class TradingComparisonTester:
    """
    交易表现对比测试器
    
    对比不同模型在极端行情下的交易盈亏比
    """
    
    def __init__(
        self,
        initial_capital: float = 1000000.0,
        transaction_cost: float = 0.001
    ):
        """
        初始化交易对比测试器
        
        参数:
            initial_capital: 初始资金
            transaction_cost: 交易手续费率
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.trading_results = {}
    
    def run_backtest(
        self,
        model_name: str,
        prices: pd.Series,
        signals: np.ndarray,
        is_extreme: np.ndarray = None
    ) -> Dict:
        """
        运行回测
        
        参数:
            model_name: 模型名称
            prices: 价格序列
            signals: 交易信号（-1, 0, 1）
            is_extreme: 极端行情标记
            
        返回:
            回测结果
        """
        n = len(prices)
        capital = self.initial_capital
        position = 0
        entry_price = 0
        
        equity = [capital]
        positions = [0]
        trades = []
        
        for i in range(1, n):
            current_price = prices.iloc[i]
            current_signal = signals[i] if i < len(signals) else 0
            prev_signal = signals[i-1] if i-1 < len(signals) else 0
            
            # 检查信号变化
            if current_signal != prev_signal:
                # 先平仓
                if position != 0:
                    exit_price = current_price
                    pnl = (exit_price - entry_price) * position * (capital / entry_price)
                    pnl -= capital * self.transaction_cost  # 平仓手续费
                    capital += pnl
                    
                    trades.append({
                        'entry_idx': np.argmax(positions == position) if positions else 0,
                        'exit_idx': i,
                        'direction': position,
                        'entry_price': entry_price,
                        'exit_price': exit_price,
                        'pnl': pnl
                    })
                    
                    position = 0
                
                # 开新仓
                if current_signal != 0:
                    entry_price = current_price
                    position = int(np.sign(current_signal))
                    capital -= capital * self.transaction_cost  # 开仓手续费
            
            # 计算当前权益
            if position != 0:
                position_value = (current_price - entry_price) / entry_price * position * capital
                current_equity = capital + position_value
            else:
                current_equity = capital
            
            equity.append(current_equity)
            positions.append(position)
        
        # 最后平仓
        if position != 0:
            exit_price = prices.iloc[-1]
            pnl = (exit_price - entry_price) * position * (capital / entry_price)
            pnl -= capital * self.transaction_cost
            capital += pnl
            
            trades.append({
                'entry_idx': len(positions) - 1,
                'exit_idx': n - 1,
                'direction': position,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'pnl': pnl
            })
        
        # 计算绩效指标
        equity_series = pd.Series(equity, index=prices.index)
        returns = equity_series.pct_change().dropna()
        
        # 总收益率
        total_return = (equity[-1] - self.initial_capital) / self.initial_capital * 100
        
        # 胜率
        if trades:
            win_trades = [t for t in trades if t['pnl'] > 0]
            win_rate = len(win_trades) / len(trades) * 100
            
            # 盈亏比
            total_win = sum(t['pnl'] for t in win_trades)
            total_loss = abs(sum(t['pnl'] for t in trades if t['pnl'] <= 0))
            profit_factor = total_win / total_loss if total_loss > 0 else float('inf')
        else:
            win_rate = 0
            profit_factor = 0
        
        # 分场景分析
        if is_extreme is not None:
            # 极端行情期的交易
            extreme_trades = []
            normal_trades = []
            
            for trade in trades:
                # 简化：看交易结束时是否在极端期
                if trade['exit_idx'] < len(is_extreme) and is_extreme[trade['exit_idx']]:
                    extreme_trades.append(trade)
                else:
                    normal_trades.append(trade)
            
            extreme_pnl = sum(t['pnl'] for t in extreme_trades) if extreme_trades else 0
            normal_pnl = sum(t['pnl'] for t in normal_trades) if normal_trades else 0
        else:
            extreme_pnl = 0
            normal_pnl = 0
        
        result = {
            'model_name': model_name,
            'equity_curve': equity_series,
            'positions': positions,
            'trades': trades,
            'total_return': total_return,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'n_trades': len(trades),
            'final_equity': equity[-1],
            'extreme_pnl': extreme_pnl,
            'normal_pnl': normal_pnl
        }
        
        self.trading_results[model_name] = result
        
        return result
    
    def compare_trading_results(
        self,
        model_names: List[str] = None
    ) -> pd.DataFrame:
        """
        对比多个模型的交易结果
        
        参数:
            model_names: 模型名称列表
            
        返回:
            对比结果DataFrame
        """
        if model_names is None:
            model_names = list(self.trading_results.keys())
        
        rows = []
        for model_name in model_names:
            if model_name not in self.trading_results:
                continue
            
            result = self.trading_results[model_name]
            
            row = {
                '模型': model_name,
                '总收益率(%)': f"{result['total_return']:.2f}",
                '最终权益': f"{result['final_equity']:.0f}",
                '交易次数': result['n_trades'],
                '胜率(%)': f"{result['win_rate']:.1f}",
                '盈亏比': f"{result['profit_factor']:.2f}",
                '极端行情盈亏': f"{result['extreme_pnl']:.0f}",
                '正常行情盈亏': f"{result['normal_pnl']:.0f}",
            }
            
            rows.append(row)
        
        return pd.DataFrame(rows)
