"""
高级演示：贝叶斯非参数HMM与极端行情分析
========================================

本演示展示以下高级功能：
1. 贝叶斯非参数HMM（DP-HMM）- 自动学习最佳状态数
2. 市场微观结构特征提取
3. 状态依赖的波动率预测模型
4. 极端行情模拟与对比测试
5. 模型对比框架
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 导入自定义模块
from src.data import DataLoader, DataProcessor, MicrostructureFeatures
from src.models import (
    HMMModel, HMMComparator,
    SemiMarkovModel,
    DirichletProcessHMM,
    StateDependentVolatility, GARCHModel
)
from src.strategy import (
    TradingStrategy, PerformanceEvaluator,
    ExtremeMarketSimulator, VolatilityPredictionTester, TradingComparisonTester
)
from src.visualization import Visualizer


def run_dp_hmm_demo():
    """
    演示1：贝叶斯非参数HMM（DP-HMM）
    自动从数据中学习最佳状态数
    """
    print("\n" + "=" * 60)
    print("演示1：贝叶斯非参数HMM（DP-HMM）")
    print("=" * 60)
    print("\nDP-HMM的优势：")
    print("1. 无需预先指定状态数")
    print("2. 自动从数据中学习最佳状态数")
    print("3. 可以识别'流动性枯竭'等新状态")
    
    # 生成包含多种状态的数据
    print("\n[步骤1] 生成包含多种状态的模拟数据...")
    loader = DataLoader()
    data = loader._generate_synthetic_data(n_samples=3000)
    returns = loader.calculate_returns(method='log')
    features = loader.extract_features(include_volume=True, include_volatility=True)
    
    # 准备HMM输入数据
    hmm_data = loader.get_returns_for_hmm(feature_columns=['return', 'volatility'])
    print(f"数据形状: {hmm_data.shape}")
    
    # 训练DP-HMM
    print("\n[步骤2] 训练DP-HMM模型（截断最大状态数20）...")
    print("使用Gibbs采样进行后验推断...")
    
    dp_hmm = DirichletProcessHMM(
        alpha=1.0,           # CRP集中参数
        gamma=1.0,           # 层次集中参数
        kappa=0.5,           # 自转移增强（Sticky HDP-HMM）
        max_states=20,       # 最大截断状态数
        n_iter=200,          # 迭代次数
        burn_in=100,         # 预热期
        random_state=42,
        verbose=True
    )
    
    result = dp_hmm.fit(hmm_data)
    
    print(f"\nDP-HMM训练完成！")
    print(f"活跃状态数: {result.n_active_states}")
    print(f"状态标签: {result.state_labels}")
    print(f"对数似然值: {result.log_likelihood:.2f}")
    
    # 显示状态信息
    if dp_hmm.state_usage is not None:
        print("\n各状态使用频率:")
        for i, usage in enumerate(dp_hmm.state_usage):
            if usage > 0.01:  # 只显示活跃状态
                label = result.state_labels.get(i, f'状态{i}')
                print(f"  {label}: {usage:.2%}")
    
    # 生成信号
    print("\n[步骤3] 基于DP-HMM状态生成择时信号...")
    signals = dp_hmm.generate_timing_signals()
    
    print(f"信号统计:")
    print(f"  多头信号 (signal > 0.2): {np.sum(signals > 0.2)}")
    print(f"  中性信号: {np.sum((signals >= -0.2) & (signals <= 0.2))}")
    print(f"  空头信号 (signal < -0.2): {np.sum(signals < -0.2)}")
    
    # 与固定状态HMM对比
    print("\n[步骤4] 与固定状态HMM对比...")
    
    # 训练3状态HMM
    hmm_3 = HMMModel(n_states=3, covariance_type='full', n_iter=500, random_state=42)
    result_3 = hmm_3.fit(hmm_data)
    
    print(f"\n模型对比:")
    print(f"  DP-HMM: 活跃状态数={result.n_active_states}, 对数似然={result.log_likelihood:.2f}")
    print(f"  3状态HMM: 状态数=3, 对数似然={result_3.log_likelihood:.2f}")
    
    return dp_hmm, result, hmm_data, features, data


def run_microstructure_features_demo():
    """
    演示2：市场微观结构特征提取
    """
    print("\n" + "=" * 60)
    print("演示2：市场微观结构特征提取")
    print("=" * 60)
    print("\n提取以下微观结构特征：")
    print("1. 买卖价差（Bid-Ask Spread）")
    print("2. 有效价差（Effective Spread）")
    print("3. 订单流不平衡（Order Flow Imbalance）")
    print("4. 成交量加权平均价格（VWAP）")
    print("5. 价格冲击（Price Impact）")
    print("6. 流动性指标")
    
    # 生成模拟数据
    print("\n[步骤1] 生成包含OHLCV的模拟数据...")
    loader = DataLoader()
    data = loader._generate_synthetic_data(n_samples=2000)
    
    print(f"数据列: {list(data.columns)}")
    
    # 提取微观结构特征
    print("\n[步骤2] 提取市场微观结构特征...")
    mf = MicrostructureFeatures()
    
    # 从DataFrame提取特征
    features = mf.extract_microstructure_features(
        data=data,
        price_col='Close',
        volume_col='Volume',
        high_col='High',
        low_col='Low'
    )
    
    print(f"\n提取的特征:")
    for col in features.columns:
        print(f"  - {col}")
    
    # 显示特征统计
    print("\n[步骤3] 特征统计摘要...")
    print(features.describe().round(4))
    
    # 检测流动性枯竭
    print("\n[步骤4] 检测流动性枯竭...")
    liquidity_dryup = mf.detect_liquidity_dryup(
        features=features,
        spread_threshold=0.95,
        volume_threshold=0.05,
        window=50
    )
    
    dryup_periods = np.sum(liquidity_dryup)
    print(f"检测到 {dryup_periods} 个流动性枯竭时期")
    
    if dryup_periods > 0:
        print(f"\n流动性枯竭时期的特征（平均）:")
        dryup_idx = liquidity_dryup == 1
        normal_idx = liquidity_dryup == 0
        
        for col in ['relative_spread', 'order_flow_imbalance', 'realized_volatility']:
            if col in features.columns:
                dryup_mean = features.loc[dryup_idx, col].mean()
                normal_mean = features.loc[normal_idx, col].mean()
                print(f"  {col}: 枯竭期={dryup_mean:.4f}, 正常期={normal_mean:.4f}")
    
    return features, liquidity_dryup, data


def run_extreme_market_test():
    """
    演示3：极端行情模拟与对比测试
    """
    print("\n" + "=" * 60)
    print("演示3：极端行情模拟与对比测试")
    print("=" * 60)
    print("\n模拟以下极端行情场景：")
    print("1. 暴跌场景 - 连续大幅下跌")
    print("2. 流动性枯竭 - 价差扩大、成交量萎缩")
    print("3. 闪崩 - 短时间内急剧下跌")
    
    # 创建模拟器
    print("\n[步骤1] 创建极端行情模拟器...")
    simulator = ExtremeMarketSimulator(random_state=42)
    
    # 模拟不同场景
    print("\n[步骤2] 模拟各种极端行情场景...")
    
    scenarios = []
    
    # 场景1：暴跌
    print("\n模拟暴跌场景...")
    crash_scenario = simulator.simulate_crash_scenario(
        n_samples=1000,
        crash_start=500,
        crash_duration=50,
        crash_magnitude=-0.25
    )
    scenarios.append(crash_scenario)
    print(f"  暴跌开始位置: 500, 持续: 50期, 幅度: -25%")
    print(f"  极端行情期数: {np.sum(crash_scenario.is_extreme)}")
    
    # 场景2：流动性枯竭
    print("\n模拟流动性枯竭场景...")
    liquidity_scenario = simulator.simulate_liquidity_dryup(
        n_samples=1000,
        dryup_start=400,
        dryup_duration=100
    )
    scenarios.append(liquidity_scenario)
    print(f"  流动性枯竭开始位置: 400, 持续: 100期")
    print(f"  极端行情期数: {np.sum(liquidity_scenario.is_extreme)}")
    
    # 场景3：闪崩
    print("\n模拟闪崩场景...")
    flash_crash_scenario = simulator.simulate_flash_crash(
        n_samples=1000,
        crash_start=600,
        crash_duration=10,
        crash_magnitude=-0.15
    )
    scenarios.append(flash_crash_scenario)
    print(f"  闪崩开始位置: 600, 持续: 10期, 幅度: -15%")
    print(f"  极端行情期数: {np.sum(flash_crash_scenario.is_extreme)}")
    
    # 对每个场景进行模型测试
    print("\n[步骤3] 在各场景下测试模型...")
    
    vol_tester = VolatilityPredictionTester()
    trade_tester = TradingComparisonTester()
    
    for scenario in scenarios:
        print(f"\n--- 测试场景: {scenario.name} ---")
        
        # 准备数据
        returns = scenario.returns
        volatility = scenario.volatility
        prices = scenario.prices
        is_extreme = scenario.is_extreme
        
        # 简单的波动率预测示例（使用历史波动率作为预测）
        # 实际应用中会使用GARCH或状态依赖模型
        predicted_vol = pd.Series(volatility).rolling(window=20, min_periods=1).mean().values
        
        # 评估波动率预测
        metrics = vol_tester.evaluate_model(
            model_name=scenario.name,
            actual_vol=volatility,
            predicted_vol=predicted_vol,
            is_extreme=is_extreme
        )
        
        print(f"\n波动率预测误差（QLIKE）:")
        for scenario_name, metric in metrics.items():
            print(f"  {scenario_name}: QLIKE = {metric['QLIKE']:.4f}")
        
        # 简单的交易策略测试
        # 使用波动率阈值生成信号
        signals = np.zeros(len(prices))
        # 低波动率时看多，高波动率时看空
        vol_threshold = np.percentile(volatility, 70)
        signals[volatility < vol_threshold] = 0.5
        signals[volatility >= vol_threshold] = -0.3
        
        # 离散信号
        discrete_signals = np.sign(signals)
        
        # 回测
        result = trade_tester.run_backtest(
            model_name=scenario.name,
            prices=prices,
            signals=discrete_signals,
            is_extreme=is_extreme
        )
        
        print(f"\n交易策略表现:")
        print(f"  总收益率: {result['total_return']:.2f}%")
        print(f"  交易次数: {result['n_trades']}")
        print(f"  极端行情盈亏: {result['extreme_pnl']:.0f}")
        print(f"  正常行情盈亏: {result['normal_pnl']:.0f}")
    
    # 显示对比结果
    print("\n[步骤4] 各场景对比汇总...")
    
    vol_comparison = vol_tester.compare_models()
    print("\n波动率预测对比:")
    print(vol_comparison[['模型', '场景', 'QLIKE', 'RMSE', 'MAPE']].to_string(index=False))
    
    trade_comparison = trade_tester.compare_trading_results()
    print("\n交易表现对比:")
    print(trade_comparison.to_string(index=False))
    
    return scenarios, vol_tester, trade_tester


def run_state_dependent_volatility_demo():
    """
    演示4：状态依赖的波动率预测模型
    """
    print("\n" + "=" * 60)
    print("演示4：状态依赖的波动率预测模型")
    print("=" * 60)
    print("\n状态依赖波动率模型的优势：")
    print("1. 不同状态可以有不同的波动率动态")
    print("2. 可以更好地捕捉极端行情下的波动率变化")
    print("3. 提高极端行情下的预测精度")
    
    # 生成模拟数据
    print("\n[步骤1] 生成模拟数据...")
    loader = DataLoader()
    data = loader._generate_synthetic_data(n_samples=2000)
    returns = loader.calculate_returns(method='log').values
    
    # 训练HMM获取状态
    print("\n[步骤2] 训练HMM获取状态...")
    hmm = HMMModel(n_states=3, covariance_type='full', n_iter=500, random_state=42)
    
    # 准备数据
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    features = np.column_stack([returns, pd.Series(returns).rolling(20).std().fillna(0).values])
    features = scaler.fit_transform(features)
    
    result = hmm.fit(features)
    states = result.states
    
    print(f"状态分布: {np.bincount(states)}")
    
    # 训练状态依赖的波动率模型
    print("\n[步骤3] 训练状态依赖的波动率模型...")
    
    # 使用GARCH模型
    sdv = StateDependentVolatility(
        n_states=3,
        model_type='garch',
        p=1,
        q=1
    )
    
    sdv.fit(returns=returns, states=states)
    
    # 显示各状态的波动率参数
    print("\n各状态的GARCH参数:")
    vol_info = sdv.get_state_volatility_info()
    print(vol_info.to_string(index=False))
    
    # 预测各状态的波动率
    print("\n[步骤4] 预测各状态的波动率...")
    
    forecasts = sdv.forecast(
        returns=returns,
        states=states,
        horizon=10
    )
    
    print("\n各状态的1步预测波动率:")
    for state, forecast in forecasts.items():
        print(f"  状态{state}: {forecast.forecast[0]:.6f}")
        if forecast.parameters:
            print(f"    参数: {forecast.parameters}")
    
    # 与普通GARCH对比
    print("\n[步骤5] 与普通GARCH模型对比...")
    
    # 训练普通GARCH
    garch = GARCHModel(p=1, q=1)
    try:
        garch.fit(returns)
        
        # 预测
        garch_forecast = garch.forecast(returns, horizon=10)
        
        print(f"\n普通GARCH参数:")
        print(f"  omega: {garch.omega:.6f}")
        print(f"  alpha: {garch.alpha}")
        print(f"  beta: {garch.beta}")
        print(f"  持续性(alpha+beta): {np.sum(garch.alpha) + np.sum(garch.beta):.4f}")
        print(f"\n普通GARCH 1步预测波动率: {garch_forecast.forecast[0]:.6f}")
        
    except Exception as e:
        print(f"普通GARCH拟合遇到问题: {e}")
        print("这在模拟数据中可能发生，使用简化方法...")
    
    return sdv, forecasts, states, returns


def main():
    """
    主函数：运行所有高级演示
    """
    print("=" * 60)
    print("高级HMM分析系统演示")
    print("=" * 60)
    print("\n本演示包含以下内容：")
    print("1. 贝叶斯非参数HMM（DP-HMM）- 自动学习状态数")
    print("2. 市场微观结构特征提取")
    print("3. 极端行情模拟与对比测试")
    print("4. 状态依赖的波动率预测模型")
    
    # 创建输出目录
    import os
    if not os.path.exists('output_advanced'):
        os.makedirs('output_advanced')
    
    # 演示1：DP-HMM
    dp_hmm, dp_result, hmm_data, features, price_data = run_dp_hmm_demo()
    
    # 演示2：微观结构特征
    microstructure_features, liquidity_dryup, mkt_data = run_microstructure_features_demo()
    
    # 演示3：极端行情测试
    scenarios, vol_tester, trade_tester = run_extreme_market_test()
    
    # 演示4：状态依赖波动率
    sdv, forecasts, states, returns = run_state_dependent_volatility_demo()
    
    print("\n" + "=" * 60)
    print("高级演示完成！")
    print("=" * 60)
    
    print("\n主要结论：")
    print("1. DP-HMM可以自动从数据中学习最佳状态数，无需预先指定")
    print("2. 市场微观结构特征可以帮助识别'流动性枯竭'等特殊状态")
    print("3. 极端行情下，模型的预测误差和交易表现需要特别评估")
    print("4. 状态依赖的波动率模型可以更好地捕捉不同状态下的波动率动态")
    
    print("\n建议的后续研究方向：")
    print("1. 使用真实的高频订单簿数据计算微观结构特征")
    print("2. 调整DP-HMM的超参数（alpha, gamma, kappa）以优化状态发现")
    print("3. 开发更复杂的状态依赖波动率模型（如 regime-switching GARCH）")
    print("4. 在更多极端行情场景下进行回测验证")


if __name__ == '__main__':
    main()
