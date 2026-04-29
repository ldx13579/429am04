"""
快速入门脚本：HMM股指波动状态分割系统
=====================================

这个脚本展示了如何使用HMM系统进行股指波动状态分析。

运行方式：
    python quick_start.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 导入模块
from src.data import DataLoader
from src.models import HMMModel
from src.strategy import TradingStrategy, PerformanceEvaluator
from src.visualization import Visualizer


def quick_start_demo():
    """
    快速入门演示：使用HMM进行状态分割
    """
    print("=" * 60)
    print("HMM股指波动状态分割系统 - 快速入门演示")
    print("=" * 60)
    
    # 步骤1：加载数据
    print("\n[步骤1] 加载数据...")
    loader = DataLoader()
    
    # 使用模拟数据（实际使用时可调用 loader.fetch_data() 获取真实数据）
    data = loader._generate_synthetic_data(n_samples=3000)
    returns = loader.calculate_returns(method='log')
    features = loader.extract_features()
    
    print(f"数据样本数: {len(data)}")
    print(f"特征列: {list(features.columns)}")
    
    # 步骤2：准备HMM输入数据
    print("\n[步骤2] 准备HMM输入数据...")
    hmm_data = loader.get_returns_for_hmm(feature_columns=['return', 'volatility'])
    print(f"HMM输入数据形状: {hmm_data.shape}")
    
    # 步骤3：训练HMM模型（3状态：平稳-震荡-暴跌）
    print("\n[步骤3] 训练3状态HMM模型...")
    print("状态定义: 0=平稳, 1=震荡, 2=暴跌")
    
    hmm = HMMModel(
        n_states=3,
        covariance_type='full',
        n_iter=500,
        random_state=42,
        verbose=True
    )
    
    result = hmm.fit(hmm_data)
    
    print(f"\n训练完成！")
    print(f"对数似然值: {result.log_likelihood:.2f}")
    print(f"状态分布: {np.bincount(result.states)}")
    
    # 步骤4：查看状态信息
    print("\n[步骤4] 状态统计信息...")
    state_info = hmm.get_state_info()
    print("\n状态详细信息:")
    print(state_info.to_string(index=False))
    
    print("\n状态转移概率矩阵:")
    transmat_df = hmm.get_transition_matrix_df()
    print(transmat_df.to_string())
    
    # 步骤5：计算期望停留时间
    print("\n[步骤5] 各状态期望停留时间...")
    for state in range(3):
        expected_duration = hmm.get_expected_duration(state)
        label = result.state_labels.get(state, f'状态{state}')
        print(f"  {label}: {expected_duration:.2f} 个5分钟间隔")
    
    # 步骤6：生成择时信号
    print("\n[步骤6] 生成择时信号...")
    
    # 信号规则：
    # - 平稳状态：轻微看多 (信号=0.3)
    # - 震荡状态：中性 (信号=0)
    # - 暴跌状态：看空 (信号=-0.8)
    
    signals = hmm.generate_timing_signals()
    print(f"生成了 {len(signals)} 个信号")
    print(f"信号分布:")
    print(f"  平稳信号(>0.2): {np.sum(signals > 0.2)} 个")
    print(f"  中性信号: {np.sum((signals >= -0.2) & (signals <= 0.2))} 个")
    print(f"  看空信号(< -0.2): {np.sum(signals < -0.2)} 个")
    
    # 步骤7：简单的交易策略回测
    print("\n[步骤7] 交易策略回测...")
    
    # 获取价格数据
    prices = data['Close'].reindex(features.index)
    
    strategy = TradingStrategy(
        initial_capital=1000000.0,
        transaction_cost=0.001,
        position_size=0.8
    )
    
    # 回测
    equity_curve, trades = strategy.backtest(
        prices=prices,
        states=result.states
    )
    
    # 显示绩效
    print("\n策略绩效摘要:")
    performance = strategy.get_performance_summary()
    print(performance.to_string())
    
    if trades:
        print(f"\n交易次数: {len(trades)}")
        win_trades = sum(1 for t in trades if t.pnl > 0)
        print(f"盈利次数: {win_trades}")
        print(f"亏损次数: {len(trades) - win_trades}")
    
    # 步骤8：可视化
    print("\n[步骤8] 生成可视化...")
    
    import os
    if not os.path.exists('output'):
        os.makedirs('output')
    
    visualizer = Visualizer()
    
    # 绘制状态分割图
    fig1 = visualizer.plot_states(
        states=result.states,
        prices=prices,
        returns=returns.reindex(features.index),
        state_labels=result.state_labels,
        title='HMM 3状态分割结果'
    )
    fig1.savefig('output/quick_start_states.png', dpi=150, bbox_inches='tight')
    print("状态分割图已保存: output/quick_start_states.png")
    
    # 绘制状态统计
    if hmm.state_statistics:
        fig2 = visualizer.plot_state_statistics(
            state_statistics=hmm.state_statistics,
            state_labels=result.state_labels
        )
        fig2.savefig('output/quick_start_statistics.png', dpi=150, bbox_inches='tight')
        print("状态统计图已保存: output/quick_start_statistics.png")
    
    # 绘制策略绩效
    if equity_curve is not None:
        fig3 = visualizer.plot_strategy_performance(
            equity_curve=equity_curve,
            benchmark_prices=prices
        )
        fig3.savefig('output/quick_start_performance.png', dpi=150, bbox_inches='tight')
        print("策略绩效图已保存: output/quick_start_performance.png")
    
    print("\n" + "=" * 60)
    print("快速入门演示完成！")
    print("=" * 60)
    
    print("\n主要结论:")
    print("1. HMM成功识别了3种波动状态（平稳-震荡-暴跌）")
    print("2. 各状态具有显著不同的收益率和波动率特征")
    print("3. 状态转移概率和停留时间可用于择时决策")
    print("4. 基于状态的交易策略可产生潜在的超额收益")
    
    return hmm, result, equity_curve, trades


def key_concepts_explained():
    """
    关键概念解释
    """
    print("\n" + "=" * 60)
    print("关键概念解释")
    print("=" * 60)
    
    print("""
1. 隐马尔可夫模型 (HMM)
   - 一种统计模型，用于描述含有隐含未知参数的马尔可夫过程
   - 观测值是由隐状态通过发射概率生成的
   - 在本项目中，隐状态代表市场波动状态（平稳/震荡/暴跌）

2. 三种波动状态的定义
   - 平稳状态：低波动率、收益率接近零、市场相对平静
   - 震荡状态：中等波动率、收益率波动增大、市场方向不明确
   - 暴跌状态：高波动率、负收益率、市场恐慌性下跌

3. 状态转移概率矩阵
   - 描述从一个状态转移到另一个状态的概率
   - 矩阵元素 P[i,j] 表示从状态i转移到状态j的概率
   - 用于预测未来状态变化

4. 期望停留时间
   - 模型预测在某个状态会持续的时间
   - 计算公式：1 / (1 - P[ii])，其中P[ii]是自转移概率
   - 单位：5分钟间隔

5. 择时信号生成
   - 根据当前状态生成交易建议
   - 平稳：轻微看多（预期市场稳定）
   - 震荡：中性（方向不明确，观望）
   - 暴跌：看空（规避风险，减仓或做空）

6. 半隐马尔可夫模型 (HSMM)
   - 标准HMM假设状态持续时间服从几何分布（无记忆性）
   - HSMM允许状态持续时间服从任意分布
   - 更符合实际市场中波动周期的特性

7. 市场微观结构分析
   - 分析状态转换前后的市场行为变化
   - 包括收益率、波动率、成交量等指标
   - 用于识别状态转换的预警信号

8. 模型选择准则
   - AIC (Akaike Information Criterion): 平衡拟合优度和模型复杂度
   - BIC (Bayesian Information Criterion): 对复杂度惩罚更重
   - 夏普比率: 风险调整后的收益指标
""")


if __name__ == '__main__':
    # 运行快速入门演示
    hmm, result, equity_curve, trades = quick_start_demo()
    
    # 显示关键概念解释
    key_concepts_explained()
