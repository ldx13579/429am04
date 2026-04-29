import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class PerformanceMetrics:
    """绩效指标数据类"""
    total_return: float
    annual_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    win_rate: float
    profit_factor: float
    avg_trade_return: float
    total_trades: int


class PerformanceEvaluator:
    """
    绩效评估器类，用于全面评估交易策略的表现
    """
    
    def __init__(
        self,
        risk_free_rate: float = 0.0,
        annualization_factor: float = None
    ):
        """
        初始化绩效评估器
        
        参数:
            risk_free_rate: 年化无风险利率
            annualization_factor: 年化因子，默认根据数据频率自动计算
        """
        self.risk_free_rate = risk_free_rate
        self.annualization_factor = annualization_factor
    
    def calculate_returns(self, equity_curve: pd.Series) -> pd.Series:
        """
        计算收益率序列
        
        参数:
            equity_curve: 权益曲线
            
        返回:
            收益率序列
        """
        return equity_curve.pct_change().dropna()
    
    def calculate_cumulative_returns(self, returns: pd.Series) -> pd.Series:
        """
        计算累计收益率
        
        参数:
            returns: 收益率序列
            
        返回:
            累计收益率序列
        """
        return (1 + returns).cumprod() - 1
    
    def calculate_total_return(self, returns: pd.Series) -> float:
        """
        计算总收益率
        
        参数:
            returns: 收益率序列
            
        返回:
            总收益率（百分比）
        """
        cumulative = (1 + returns).cumprod()
        total_return = (cumulative.iloc[-1] - 1) * 100
        return total_return
    
    def calculate_annual_return(self, returns: pd.Series, periods_per_year: int = None) -> float:
        """
        计算年化收益率
        
        参数:
            returns: 收益率序列
            periods_per_year: 每年的周期数
            
        返回:
            年化收益率（百分比）
        """
        if periods_per_year is None:
            periods_per_year = self._get_periods_per_year(returns)
        
        total_return = (1 + returns).prod()
        n_periods = len(returns)
        
        if n_periods == 0:
            return 0.0
        
        annual_return = (total_return ** (periods_per_year / n_periods) - 1) * 100
        return annual_return
    
    def calculate_volatility(self, returns: pd.Series, periods_per_year: int = None) -> float:
        """
        计算年化波动率
        
        参数:
            returns: 收益率序列
            periods_per_year: 每年的周期数
            
        返回:
            年化波动率（百分比）
        """
        if periods_per_year is None:
            periods_per_year = self._get_periods_per_year(returns)
        
        if len(returns) < 2:
            return 0.0
        
        volatility = returns.std() * np.sqrt(periods_per_year) * 100
        return volatility
    
    def calculate_downside_volatility(
        self,
        returns: pd.Series,
        target_return: float = 0.0,
        periods_per_year: int = None
    ) -> float:
        """
        计算下行波动率
        
        参数:
            returns: 收益率序列
            target_return: 目标收益率（默认0）
            periods_per_year: 每年的周期数
            
        返回:
            年化下行波动率（百分比）
        """
        if periods_per_year is None:
            periods_per_year = self._get_periods_per_year(returns)
        
        # 只考虑低于目标收益率的部分
        downside_returns = returns[returns < target_return]
        
        if len(downside_returns) < 2:
            return 0.0
        
        downside_volatility = downside_returns.std() * np.sqrt(periods_per_year) * 100
        return downside_volatility
    
    def calculate_sharpe_ratio(
        self,
        returns: pd.Series,
        risk_free_rate: float = None,
        periods_per_year: int = None
    ) -> float:
        """
        计算夏普比率
        
        参数:
            returns: 收益率序列
            risk_free_rate: 年化无风险利率
            periods_per_year: 每年的周期数
            
        返回:
            夏普比率
        """
        if risk_free_rate is None:
            risk_free_rate = self.risk_free_rate
        
        if periods_per_year is None:
            periods_per_year = self._get_periods_per_year(returns)
        
        if len(returns) < 2:
            return 0.0
        
        # 转换为周期无风险利率
        rf_period = risk_free_rate / 100 / periods_per_year
        
        excess_returns = returns - rf_period
        
        volatility = returns.std()
        
        if volatility == 0:
            return 0.0
        
        sharpe = (excess_returns.mean() / volatility) * np.sqrt(periods_per_year)
        return sharpe
    
    def calculate_sortino_ratio(
        self,
        returns: pd.Series,
        risk_free_rate: float = None,
        target_return: float = 0.0,
        periods_per_year: int = None
    ) -> float:
        """
        计算索提诺比率（只考虑下行波动率）
        
        参数:
            returns: 收益率序列
            risk_free_rate: 年化无风险利率
            target_return: 目标收益率
            periods_per_year: 每年的周期数
            
        返回:
            索提诺比率
        """
        if risk_free_rate is None:
            risk_free_rate = self.risk_free_rate
        
        if periods_per_year is None:
            periods_per_year = self._get_periods_per_year(returns)
        
        if len(returns) < 2:
            return 0.0
        
        rf_period = risk_free_rate / 100 / periods_per_year
        excess_returns = returns - rf_period
        
        downside_volatility = self.calculate_downside_volatility(
            returns, target_return, periods_per_year
        ) / 100
        
        if downside_volatility == 0:
            return 0.0
        
        sortino = (excess_returns.mean() / downside_volatility) * np.sqrt(periods_per_year)
        return sortino
    
    def calculate_max_drawdown(self, returns: pd.Series) -> Tuple[float, pd.Timestamp, pd.Timestamp]:
        """
        计算最大回撤
        
        参数:
            returns: 收益率序列
            
        返回:
            (最大回撤百分比, 开始时间, 结束时间)
        """
        if len(returns) == 0:
            return 0.0, None, None
        
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        
        # 计算回撤
        drawdown = (cumulative - running_max) / running_max
        
        # 找到最大回撤
        max_dd = drawdown.min()
        
        # 找到最大回撤的开始和结束时间
        end_idx = drawdown.argmin()
        start_idx = running_max[:end_idx].argmax() if end_idx > 0 else 0
        
        start_time = returns.index[start_idx] if start_idx < len(returns.index) else None
        end_time = returns.index[end_idx] if end_idx < len(returns.index) else None
        
        return max_dd * 100, start_time, end_time
    
    def calculate_calmar_ratio(
        self,
        returns: pd.Series,
        periods_per_year: int = None
    ) -> float:
        """
        计算卡尔玛比率（年化收益率/最大回撤）
        
        参数:
            returns: 收益率序列
            periods_per_year: 每年的周期数
            
        返回:
            卡尔玛比率
        """
        if periods_per_year is None:
            periods_per_year = self._get_periods_per_year(returns)
        
        annual_return = self.calculate_annual_return(returns, periods_per_year) / 100
        max_dd, _, _ = self.calculate_max_drawdown(returns)
        max_dd = abs(max_dd) / 100
        
        if max_dd == 0:
            return 0.0
        
        calmar = annual_return / max_dd
        return calmar
    
    def calculate_drawdown_series(self, returns: pd.Series) -> pd.Series:
        """
        计算回撤序列
        
        参数:
            returns: 收益率序列
            
        返回:
            回撤序列（百分比）
        """
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max * 100
        return drawdown
    
    def calculate_win_rate(self, trades: List) -> float:
        """
        计算胜率
        
        参数:
            trades: 交易列表
            
        返回:
            胜率（百分比）
        """
        if not trades:
            return 0.0
        
        wins = sum(1 for t in trades if t.pnl > 0)
        win_rate = wins / len(trades) * 100
        return win_rate
    
    def calculate_profit_factor(self, trades: List) -> float:
        """
        计算盈亏比
        
        参数:
            trades: 交易列表
            
        返回:
            盈亏比
        """
        if not trades:
            return 0.0
        
        total_profit = sum(t.pnl for t in trades if t.pnl > 0)
        total_loss = abs(sum(t.pnl for t in trades if t.pnl < 0))
        
        if total_loss == 0:
            return float('inf') if total_profit > 0 else 0.0
        
        profit_factor = total_profit / total_loss
        return profit_factor
    
    def calculate_avg_trade_return(self, trades: List) -> float:
        """
        计算平均交易收益率
        
        参数:
            trades: 交易列表
            
        返回:
            平均交易收益率（百分比）
        """
        if not trades:
            return 0.0
        
        avg_return = np.mean([t.pnl_pct for t in trades])
        return avg_return
    
    def _get_periods_per_year(self, returns: pd.Series) -> int:
        """
        根据数据频率推断每年的周期数
        
        参数:
            returns: 收益率序列（带时间索引）
            
        返回:
            每年的周期数
        """
        if self.annualization_factor is not None:
            return self.annualization_factor
        
        if not isinstance(returns.index, pd.DatetimeIndex):
            # 默认使用252个交易日
            return 252
        
        # 计算平均时间间隔
        if len(returns.index) > 1:
            delta = returns.index[1] - returns.index[0]
            
            # 5分钟数据
            if delta <= pd.Timedelta(minutes=10):
                # 每天78个5分钟区间（9:30-16:00共6.5小时=390分钟）
                return 252 * 78
            
            # 小时数据
            elif delta <= pd.Timedelta(hours=4):
                return 252 * 6.5  # 每天6.5小时交易
            
            # 日数据
            else:
                return 252
        
        return 252
    
    def evaluate(
        self,
        equity_curve: pd.Series,
        trades: List = None
    ) -> PerformanceMetrics:
        """
        综合评估策略绩效
        
        参数:
            equity_curve: 权益曲线
            trades: 交易列表（可选）
            
        返回:
            PerformanceMetrics对象
        """
        returns = self.calculate_returns(equity_curve)
        periods_per_year = self._get_periods_per_year(returns)
        
        # 计算收益率相关指标
        total_return = self.calculate_total_return(returns)
        annual_return = self.calculate_annual_return(returns, periods_per_year)
        volatility = self.calculate_volatility(returns, periods_per_year)
        
        # 计算风险调整收益指标
        sharpe_ratio = self.calculate_sharpe_ratio(returns, self.risk_free_rate, periods_per_year)
        sortino_ratio = self.calculate_sortino_ratio(returns, self.risk_free_rate, periods_per_year=periods_per_year)
        
        # 计算回撤相关指标
        max_drawdown, _, _ = self.calculate_max_drawdown(returns)
        calmar_ratio = self.calculate_calmar_ratio(returns, periods_per_year)
        
        # 计算交易相关指标
        if trades:
            win_rate = self.calculate_win_rate(trades)
            profit_factor = self.calculate_profit_factor(trades)
            avg_trade_return = self.calculate_avg_trade_return(trades)
            total_trades = len(trades)
        else:
            win_rate = 0.0
            profit_factor = 0.0
            avg_trade_return = 0.0
            total_trades = 0
        
        return PerformanceMetrics(
            total_return=total_return,
            annual_return=annual_return,
            volatility=volatility,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            max_drawdown=max_drawdown,
            calmar_ratio=calmar_ratio,
            win_rate=win_rate,
            profit_factor=profit_factor,
            avg_trade_return=avg_trade_return,
            total_trades=total_trades
        )
    
    def get_metrics_dataframe(self, metrics: PerformanceMetrics) -> pd.DataFrame:
        """
        将绩效指标转换为DataFrame
        
        参数:
            metrics: PerformanceMetrics对象
            
        返回:
            绩效指标DataFrame
        """
        data = {
            '指标': [
                '总收益率', '年化收益率', '年化波动率',
                '夏普比率', '索提诺比率', '最大回撤',
                '卡尔玛比率', '胜率', '盈亏比',
                '平均交易收益率', '交易次数'
            ],
            '数值': [
                f"{metrics.total_return:.2f}%",
                f"{metrics.annual_return:.2f}%",
                f"{metrics.volatility:.2f}%",
                f"{metrics.sharpe_ratio:.3f}",
                f"{metrics.sortino_ratio:.3f}",
                f"{metrics.max_drawdown:.2f}%",
                f"{metrics.calmar_ratio:.3f}",
                f"{metrics.win_rate:.2f}%",
                f"{metrics.profit_factor:.3f}",
                f"{metrics.avg_trade_return:.2f}%",
                f"{metrics.total_trades}"
            ]
        }
        
        return pd.DataFrame(data)
    
    def compare_strategies(
        self,
        equity_curves: Dict[str, pd.Series],
        trades_dict: Dict[str, List] = None
    ) -> pd.DataFrame:
        """
        比较多个策略的绩效
        
        参数:
            equity_curves: 策略名称到权益曲线的映射
            trades_dict: 策略名称到交易列表的映射（可选）
            
        返回:
            比较结果DataFrame
        """
        results = []
        
        for name, equity in equity_curves.items():
            trades = trades_dict.get(name) if trades_dict else None
            metrics = self.evaluate(equity, trades)
            
            results.append({
                '策略': name,
                '总收益率(%)': f"{metrics.total_return:.2f}",
                '年化收益率(%)': f"{metrics.annual_return:.2f}",
                '夏普比率': f"{metrics.sharpe_ratio:.3f}",
                '最大回撤(%)': f"{metrics.max_drawdown:.2f}",
                '交易次数': metrics.total_trades
            })
        
        return pd.DataFrame(results)
