import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class Signal:
    """交易信号数据类"""
    timestamp: pd.Timestamp
    signal: float  # -1到1之间的值
    state: int
    state_label: str
    confidence: float


@dataclass
class Trade:
    """交易记录数据类"""
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    direction: int  # 1: 多头, -1: 空头, 0: 平仓
    pnl: float
    pnl_pct: float
    duration: int  # 持有时间（5分钟间隔数）


class SignalGenerator:
    """
    信号生成器类，根据HMM状态生成交易信号
    """
    
    def __init__(
        self,
        state_signal_map: Dict[int, float] = None,
        confidence_threshold: float = 0.5,
        smooth_window: int = 5
    ):
        """
        初始化信号生成器
        
        参数:
            state_signal_map: 状态到信号的映射字典
            confidence_threshold: 置信度阈值
            smooth_window: 信号平滑窗口大小
        """
        # 默认状态映射：3状态模型
        if state_signal_map is None:
            self.state_signal_map = {
                0: 0.3,   # 平稳：轻微看多
                1: 0.0,   # 震荡：中性
                2: -0.8,  # 暴跌：看空
            }
        else:
            self.state_signal_map = state_signal_map
        
        self.confidence_threshold = confidence_threshold
        self.smooth_window = smooth_window
        
        # 状态标签映射
        self.state_labels = {
            0: '平稳',
            1: '震荡',
            2: '暴跌',
        }
    
    def set_state_labels(self, labels: Dict[int, str]):
        """
        设置状态标签
        
        参数:
            labels: 状态标签字典
        """
        self.state_labels = labels
    
    def generate_signals(
        self,
        states: np.ndarray,
        state_probabilities: np.ndarray = None,
        timestamps: pd.DatetimeIndex = None
    ) -> List[Signal]:
        """
        生成交易信号
        
        参数:
            states: 状态序列
            state_probabilities: 状态概率矩阵（可选）
            timestamps: 时间戳索引（可选）
            
        返回:
            信号列表
        """
        signals = []
        
        n_samples = len(states)
        
        # 生成时间戳（如果未提供）
        if timestamps is None:
            timestamps = pd.date_range(start='2023-01-01', periods=n_samples, freq='5min')
        
        # 计算置信度
        if state_probabilities is not None:
            confidences = np.max(state_probabilities, axis=1)
        else:
            confidences = np.ones(n_samples)
        
        for i in range(n_samples):
            state = states[i]
            confidence = confidences[i]
            
            # 获取信号值
            signal_value = self.state_signal_map.get(state, 0.0)
            
            # 根据置信度调整信号
            if confidence < self.confidence_threshold:
                signal_value *= 0.5  # 低置信度时减半
            
            signals.append(Signal(
                timestamp=timestamps[i],
                signal=signal_value,
                state=state,
                state_label=self.state_labels.get(state, f'状态{state}'),
                confidence=confidence
            ))
        
        return signals
    
    def smooth_signals(self, signals: List[Signal]) -> List[Signal]:
        """
        平滑信号，减少频繁交易
        
        参数:
            signals: 原始信号列表
            
        返回:
            平滑后的信号列表
        """
        if len(signals) < self.smooth_window:
            return signals
        
        signal_values = [s.signal for s in signals]
        
        # 移动平均平滑
        smoothed_values = pd.Series(signal_values).rolling(
            window=self.smooth_window,
            min_periods=1
        ).mean().values
        
        # 创建新的信号列表
        smoothed_signals = []
        for i, signal in enumerate(signals):
            smoothed_signals.append(Signal(
                timestamp=signal.timestamp,
                signal=smoothed_values[i],
                state=signal.state,
                state_label=signal.state_label,
                confidence=signal.confidence
            ))
        
        return smoothed_signals
    
    def generate_discrete_signals(
        self,
        signals: List[Signal],
        long_threshold: float = 0.2,
        short_threshold: float = -0.2
    ) -> np.ndarray:
        """
        生成离散交易信号（多头/空头/平仓）
        
        参数:
            signals: 信号列表
            long_threshold: 多头阈值
            short_threshold: 空头阈值
            
        返回:
            离散信号数组：1(多头), -1(空头), 0(平仓)
        """
        discrete_signals = np.zeros(len(signals))
        
        for i, signal in enumerate(signals):
            if signal.signal > long_threshold:
                discrete_signals[i] = 1
            elif signal.signal < short_threshold:
                discrete_signals[i] = -1
            else:
                discrete_signals[i] = 0
        
        return discrete_signals


class TradingStrategy:
    """
    交易策略类，基于HMM状态进行交易
    """
    
    def __init__(
        self,
        initial_capital: float = 1000000.0,
        transaction_cost: float = 0.001,  # 0.1%手续费
        position_size: float = 1.0,  # 满仓
        signal_generator: SignalGenerator = None
    ):
        """
        初始化交易策略
        
        参数:
            initial_capital: 初始资金
            transaction_cost: 交易手续费率
            position_size: 仓位大小（0到1之间）
            signal_generator: 信号生成器
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.position_size = position_size
        self.signal_generator = signal_generator or SignalGenerator()
        
        # 交易记录
        self.trades: List[Trade] = []
        self.equity_curve: pd.Series = None
        self.positions: pd.Series = None
        
        # 绩效指标
        self.performance_metrics = {}
    
    def backtest(
        self,
        prices: pd.Series,
        states: np.ndarray,
        state_probabilities: np.ndarray = None
    ) -> Tuple[pd.Series, List[Trade]]:
        """
        回测交易策略
        
        参数:
            prices: 价格序列
            states: 状态序列
            state_probabilities: 状态概率矩阵（可选）
            
        返回:
            (权益曲线, 交易记录列表)
        """
        n_samples = len(prices)
        
        if len(states) != n_samples:
            # 状态序列可能比价格少一个（因为计算收益率需要滞后）
            # 对齐长度
            if len(states) == n_samples - 1:
                states = np.append(states, states[-1])
                if state_probabilities is not None:
                    state_probabilities = np.vstack([
                        state_probabilities,
                        state_probabilities[-1]
                    ])
            else:
                raise ValueError(f"价格序列长度({n_samples})与状态序列长度({len(states)})不匹配")
        
        # 生成信号
        signals = self.signal_generator.generate_signals(
            states=states,
            state_probabilities=state_probabilities,
            timestamps=prices.index
        )
        
        # 平滑信号
        # signals = self.signal_generator.smooth_signals(signals)
        
        # 生成离散信号
        discrete_signals = self.signal_generator.generate_discrete_signals(signals)
        
        # 初始化变量
        capital = self.initial_capital
        position = 0  # 当前仓位：1(多头), -1(空头), 0(空仓)
        entry_price = 0
        entry_time = None
        
        equity = [capital]
        positions = [0]
        
        for i in range(1, n_samples):
            current_price = prices.iloc[i]
            current_signal = discrete_signals[i]
            prev_signal = discrete_signals[i-1]
            
            # 检查信号变化
            if current_signal != prev_signal:
                # 需要调整仓位
                
                # 先平仓（如果有持仓）
                if position != 0:
                    # 计算盈亏
                    exit_price = current_price
                    pnl = (exit_price - entry_price) * position * (capital / entry_price) * self.position_size
                    pnl_pct = (exit_price - entry_price) / entry_price * position * 100
                    
                    # 扣除手续费
                    pnl -= capital * self.transaction_cost * self.position_size
                    
                    # 更新资金
                    capital += pnl
                    
                    # 记录交易
                    duration = i - np.where(discrete_signals[:i] == position)[0][-1] if position in discrete_signals[:i] else i
                    
                    self.trades.append(Trade(
                        entry_time=entry_time,
                        exit_time=prices.index[i],
                        entry_price=entry_price,
                        exit_price=exit_price,
                        direction=position,
                        pnl=pnl,
                        pnl_pct=pnl_pct,
                        duration=duration
                    ))
                    
                    position = 0
                
                # 开新仓
                if current_signal != 0:
                    entry_price = current_price
                    entry_time = prices.index[i]
                    position = current_signal
                    
                    # 扣除开仓手续费
                    capital -= capital * self.transaction_cost * self.position_size
            
            # 计算当前权益
            if position != 0:
                # 有持仓，按市值计算
                position_value = (current_price - entry_price) / entry_price * position * capital * self.position_size
                current_equity = capital + position_value
            else:
                current_equity = capital
            
            equity.append(current_equity)
            positions.append(position)
        
        # 最后平仓
        if position != 0:
            exit_price = prices.iloc[-1]
            pnl = (exit_price - entry_price) * position * (capital / entry_price) * self.position_size
            pnl -= capital * self.transaction_cost * self.position_size
            capital += pnl
            
            duration = n_samples - np.where(discrete_signals == position)[0][-1]
            self.trades.append(Trade(
                entry_time=entry_time,
                exit_time=prices.index[-1],
                entry_price=entry_price,
                exit_price=exit_price,
                direction=position,
                pnl=pnl,
                pnl_pct=(exit_price - entry_price) / entry_price * position * 100,
                duration=duration
            ))
        
        # 保存权益曲线和仓位
        self.equity_curve = pd.Series(equity, index=prices.index, name='Equity')
        self.positions = pd.Series(positions, index=prices.index, name='Position')
        
        # 计算绩效指标
        self._calculate_performance_metrics()
        
        return self.equity_curve, self.trades
    
    def _calculate_performance_metrics(self):
        """计算绩效指标"""
        if self.equity_curve is None:
            return
        
        # 收益率
        returns = self.equity_curve.pct_change().dropna()
        
        # 总收益率
        total_return = (self.equity_curve.iloc[-1] - self.initial_capital) / self.initial_capital * 100
        
        # 年化收益率（假设每年252个交易日，每天78个5分钟区间）
        annualization_factor = np.sqrt(252 * 78)
        annual_return = (1 + total_return / 100) ** (252 * 78 / len(returns)) - 1 if len(returns) > 0 else 0
        annual_return *= 100
        
        # 波动率
        volatility = returns.std() * annualization_factor * 100
        
        # 夏普比率（假设无风险利率为0）
        sharpe_ratio = (returns.mean() / returns.std()) * annualization_factor if returns.std() > 0 else 0
        
        # 最大回撤
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        # 交易统计
        if self.trades:
            win_trades = [t for t in self.trades if t.pnl > 0]
            lose_trades = [t for t in self.trades if t.pnl <= 0]
            
            win_rate = len(win_trades) / len(self.trades) * 100 if self.trades else 0
            avg_win = np.mean([t.pnl for t in win_trades]) if win_trades else 0
            avg_loss = np.mean([t.pnl for t in lose_trades]) if lose_trades else 0
            profit_factor = abs(avg_win * len(win_trades) / (avg_loss * len(lose_trades))) if avg_loss != 0 and len(lose_trades) > 0 else float('inf')
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
        
        self.performance_metrics = {
            '总收益率(%)': total_return,
            '年化收益率(%)': annual_return,
            '年化波动率(%)': volatility,
            '夏普比率': sharpe_ratio,
            '最大回撤(%)': max_drawdown,
            '交易次数': len(self.trades),
            '胜率(%)': win_rate,
            '平均盈利': avg_win,
            '平均亏损': avg_loss,
            '盈亏比': profit_factor,
            '最终权益': self.equity_curve.iloc[-1]
        }
    
    def get_performance_summary(self) -> pd.DataFrame:
        """
        获取绩效摘要
        
        返回:
            绩效摘要DataFrame
        """
        if not self.performance_metrics:
            return pd.DataFrame()
        
        df = pd.DataFrame([self.performance_metrics]).T
        df.columns = ['数值']
        
        # 格式化
        for idx in df.index:
            if '收益率' in idx or '波动率' in idx or '回撤' in idx or '胜率' in idx:
                df.loc[idx, '数值'] = f"{df.loc[idx, '数值']:.2f}%"
            elif '比率' in idx or '比' in idx:
                df.loc[idx, '数值'] = f"{df.loc[idx, '数值']:.3f}"
            elif '次数' in idx:
                df.loc[idx, '数值'] = f"{int(df.loc[idx, '数值'])}"
            else:
                df.loc[idx, '数值'] = f"{df.loc[idx, '数值']:.2f}"
        
        return df
    
    def get_trade_analysis(self) -> pd.DataFrame:
        """
        获取交易分析
        
        返回:
            交易分析DataFrame
        """
        if not self.trades:
            return pd.DataFrame()
        
        rows = []
        for i, trade in enumerate(self.trades):
            rows.append({
                '交易序号': i + 1,
                '方向': '多头' if trade.direction == 1 else '空头' if trade.direction == -1 else '平仓',
                '入场时间': trade.entry_time,
                '出场时间': trade.exit_time,
                '入场价格': f"{trade.entry_price:.2f}",
                '出场价格': f"{trade.exit_price:.2f}",
                '盈亏': f"{trade.pnl:.2f}",
                '盈亏(%)': f"{trade.pnl_pct:.2f}%",
                '持有时间(5分钟)': trade.duration
            })
        
        return pd.DataFrame(rows)
