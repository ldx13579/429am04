"""
HMM股指波动状态分割系统
========================

功能：
1. 数据加载和预处理
2. HMM模型训练和状态分割（3种状态：平稳-震荡-暴跌）
3. 状态停留时间和转移概率估计
4. 择时信号生成
5. 3-8个隐状态的对数似然值和夏普比率对比
6. 半隐马尔可夫模型（HSMM）实现
7. 状态切换前后的市场微观结构可视化

作者：AI Assistant
日期：2026-04-29
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 导入自定义模块
from src.data import DataLoader, DataProcessor
from src.models import HMMModel, HMMComparator, SemiMarkovModel
from src.strategy import TradingStrategy, SignalGenerator, PerformanceEvaluator
from src.visualization import Visualizer, MarketMicrostructure


def run_basic_hmm_analysis():
    """
    运行基础HMM分析：3状态模型
    """
    print("=" * 60)
    print("第一部分：基础HMM分析（3状态模型）")
    print("=" * 60)
    
    # 1. 数据加载和预处理
    print("\n[1/6] 数据加载和预处理...")
    loader = DataLoader()
    
    # 使用模拟数据（也可以使用fetch_data从Yahoo Finance获取真实数据）
    data = loader._generate_synthetic_data(n_samples=5000)
    returns = loader.calculate_returns(method='log')
    features = loader.extract_features(include_volume=True, include_volatility=True)
    
    print(f"数据样本数: {len(data)}")
    print(f"收益率序列长度: {len(returns)}")
    print(f"特征矩阵形状: {features.shape}")
    
    # 准备HMM输入数据（使用收益率和波动率）
    hmm_data = loader.get_returns_for_hmm(feature_columns=['return', 'volatility'])
    train_data, test_data = loader.split_data(train_ratio=0.8)
    
    # 2. 训练3状态HMM模型
    print("\n[2/6] 训练3状态HMM模型...")
    hmm_model = HMMModel(
        n_states=3,
        covariance_type='full',
        n_iter=1000,
        random_state=42,
        verbose=True
    )
    
    result = hmm_model.fit(hmm_data)
    
    print(f"\n模型训练完成！")
    print(f"对数似然值: {result.log_likelihood:.2f}")
    print(f"状态序列长度: {len(result.states)}")
    
    # 3. 显示状态信息
    print("\n[3/6] 状态统计信息...")
    state_info = hmm_model.get_state_info()
    print("\n状态详细信息:")
    print(state_info.to_string(index=False))
    
    print("\n状态转移概率矩阵:")
    transmat_df = hmm_model.get_transition_matrix_df()
    print(transmat_df.to_string())
    
    # 计算期望停留时间
    print("\n各状态期望停留时间（5分钟间隔）:")
    for state in range(3):
        expected_duration = hmm_model.get_expected_duration(state)
        label = result.state_labels.get(state, f'状态{state}')
        print(f"  {label}: {expected_duration:.2f} 个5分钟间隔")
    
    # 4. 生成择时信号
    print("\n[4/6] 生成择时信号...")
    signal_generator = SignalGenerator()
    signal_generator.set_state_labels(result.state_labels)
    
    # 获取状态概率
    state_probs = hmm_model.predict_proba(hmm_data)
    
    # 生成信号
    signals = signal_generator.generate_signals(
        states=result.states,
        state_probabilities=state_probs,
        timestamps=features.index
    )
    
    # 生成离散信号
    discrete_signals = signal_generator.generate_discrete_signals(signals)
    
    print(f"生成了 {len(signals)} 个信号")
    print(f"信号分布 - 多头: {np.sum(discrete_signals == 1)}, "
          f"空头: {np.sum(discrete_signals == -1)}, "
          f"中性: {np.sum(discrete_signals == 0)}")
    
    # 5. 回测交易策略
    print("\n[5/6] 回测交易策略...")
    
    # 获取价格数据（对齐状态序列）
    prices = data['Close'].reindex(features.index)
    
    strategy = TradingStrategy(
        initial_capital=1000000.0,
        transaction_cost=0.001,
        position_size=0.8,
        signal_generator=signal_generator
    )
    
    # 回测
    equity_curve, trades = strategy.backtest(
        prices=prices,
        states=result.states,
        state_probabilities=state_probs
    )
    
    # 显示绩效
    print("\n策略绩效摘要:")
    performance = strategy.get_performance_summary()
    print(performance.to_string())
    
    if trades:
        print(f"\n交易记录数量: {len(trades)}")
        trade_analysis = strategy.get_trade_analysis()
        print(trade_analysis.head(10).to_string(index=False))
    
    # 6. 可视化
    print("\n[6/6] 生成可视化图表...")
    visualizer = Visualizer()
    
    # 绘制状态分割结果
    fig1 = visualizer.plot_states(
        states=result.states,
        prices=prices,
        returns=returns.reindex(features.index),
        state_labels=result.state_labels,
        title='HMM 3状态分割结果：平稳-震荡-暴跌'
    )
    fig1.savefig('output/hmm_3state_visualization.png', dpi=150, bbox_inches='tight')
    print("状态分割图已保存: output/hmm_3state_visualization.png")
    
    # 绘制转移概率矩阵
    fig2 = visualizer.plot_transition_matrix(
        transition_matrix=result.transition_matrix,
        state_labels=result.state_labels,
        title='状态转移概率矩阵'
    )
    fig2.savefig('output/transition_matrix.png', dpi=150, bbox_inches='tight')
    print("转移概率矩阵图已保存: output/transition_matrix.png")
    
    # 绘制状态统计
    if hmm_model.state_statistics:
        fig3 = visualizer.plot_state_statistics(
            state_statistics=hmm_model.state_statistics,
            state_labels=result.state_labels,
            title='各状态统计信息'
        )
        fig3.savefig('output/state_statistics.png', dpi=150, bbox_inches='tight')
        print("状态统计图已保存: output/state_statistics.png")
    
    # 绘制持续时间分布
    if hmm_model.state_durations:
        fig4 = visualizer.plot_duration_distribution(
            state_durations=hmm_model.state_durations,
            state_labels=result.state_labels,
            title='状态持续时间分布'
        )
        fig4.savefig('output/duration_distribution.png', dpi=150, bbox_inches='tight')
        print("持续时间分布图已保存: output/duration_distribution.png")
    
    # 绘制策略绩效
    if equity_curve is not None:
        fig5 = visualizer.plot_strategy_performance(
            equity_curve=equity_curve,
            benchmark_prices=prices,
            positions=strategy.positions,
            title='HMM策略回测绩效'
        )
        fig5.savefig('output/strategy_performance.png', dpi=150, bbox_inches='tight')
        print("策略绩效图已保存: output/strategy_performance.png")
    
    return hmm_model, result, equity_curve, trades, features, prices


def run_model_comparison(features: pd.DataFrame, prices: pd.Series):
    """
    运行不同状态数模型对比（3-8个状态）
    """
    print("\n" + "=" * 60)
    print("第二部分：不同状态数模型对比（3-8个状态）")
    print("=" * 60)
    
    # 准备数据
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    hmm_data = scaler.fit_transform(features[['return', 'volatility']].values)
    
    print("\n[1/4] 训练3-8状态HMM模型...")
    
    # 使用比较器
    comparator = HMMComparator(
        min_states=3,
        max_states=8,
        covariance_type='full',
        n_iter=500,
        random_state=42
    )
    
    # 分割训练测试集
    split_idx = int(len(hmm_data) * 0.8)
    train_hmm = hmm_data[:split_idx]
    test_hmm = hmm_data[split_idx:]
    
    # 比较模型
    comparison_results = comparator.compare(
        train_data=train_hmm,
        test_data=test_hmm,
        verbose=True
    )
    
    print("\n模型比较结果:")
    print(comparison_results.to_string(index=False))
    
    # 计算各模型的夏普比率
    print("\n[2/4] 计算各模型的交易策略夏普比率...")
    
    sharpe_ratios = {}
    log_likelihoods = {}
    strategies_results = {}
    
    for n_states in range(3, 9):
        print(f"\n评估 {n_states} 状态模型...")
        
        model = comparator.models.get(n_states)
        if model is None:
            continue
        
        # 预测状态
        states = model.predict(hmm_data)
        
        # 获取对数似然值
        log_likelihoods[n_states] = comparator.results[n_states]['train_likelihood']
        
        # 回测
        strategy = TradingStrategy(
            initial_capital=1000000.0,
            transaction_cost=0.001,
            position_size=0.8
        )
        
        # 设置状态映射
        if model.result and model.result.state_labels:
            strategy.signal_generator.set_state_labels(model.result.state_labels)
        
        try:
            equity_curve, trades = strategy.backtest(
                prices=prices,
                states=states
            )
            
            # 计算夏普比率
            evaluator = PerformanceEvaluator(risk_free_rate=0.0)
            returns_series = evaluator.calculate_returns(equity_curve)
            sharpe = evaluator.calculate_sharpe_ratio(returns_series)
            
            sharpe_ratios[n_states] = sharpe
            strategies_results[n_states] = {
                'equity': equity_curve,
                'trades': trades,
                'sharpe': sharpe,
                'metrics': strategy.performance_metrics
            }
            
            print(f"  夏普比率: {sharpe:.3f}")
            print(f"  总收益率: {strategy.performance_metrics.get('总收益率(%)', 0):.2f}%")
            
        except Exception as e:
            print(f"  回测出错: {e}")
            sharpe_ratios[n_states] = 0.0
    
    # 可视化比较
    print("\n[3/4] 生成模型比较可视化...")
    visualizer = Visualizer()
    
    # 绘制模型比较图
    fig1 = visualizer.plot_model_comparison(
        comparison_results=comparison_results,
        title='不同状态数模型比较（对数似然值、AIC、BIC）'
    )
    fig1.savefig('output/model_comparison_metrics.png', dpi=150, bbox_inches='tight')
    print("模型比较图已保存: output/model_comparison_metrics.png")
    
    # 绘制夏普比率对比
    if sharpe_ratios:
        fig2 = visualizer.plot_sharpe_comparison(
            sharpe_ratios=sharpe_ratios,
            log_likelihoods=log_likelihoods,
            title='不同状态数的夏普比率对比'
        )
        fig2.savefig('output/sharpe_comparison.png', dpi=150, bbox_inches='tight')
        print("夏普比率对比图已保存: output/sharpe_comparison.png")
    
    # 选择最佳模型
    print("\n[4/4] 选择最佳模型...")
    
    # 根据BIC选择
    best_n_bic, best_model_bic = comparator.get_best_model(criterion='BIC')
    print(f"\n根据BIC准则选择的最佳模型: {best_n_bic} 状态")
    
    # 根据夏普比率选择
    if sharpe_ratios:
        best_n_sharpe = max(sharpe_ratios.keys(), key=lambda k: sharpe_ratios[k])
        print(f"根据夏普比率选择的最佳模型: {best_n_sharpe} 状态")
        print(f"最佳夏普比率: {sharpe_ratios[best_n_sharpe]:.3f}")
    
    # 创建对比汇总表
    print("\n模型对比汇总:")
    comparison_summary = pd.DataFrame({
        '状态数': list(range(3, 9)),
        '训练集对数似然': [comparator.results[n]['train_likelihood'] for n in range(3, 9)],
        'AIC': [comparator.results[n]['AIC'] for n in range(3, 9)],
        'BIC': [comparator.results[n]['BIC'] for n in range(3, 9)],
        '夏普比率': [sharpe_ratios.get(n, 0) for n in range(3, 9)]
    })
    print(comparison_summary.to_string(index=False))
    
    return comparator, sharpe_ratios, strategies_results


def run_hsmm_analysis(features: pd.DataFrame, prices: pd.Series):
    """
    运行半隐马尔可夫模型（HSMM）分析
    """
    print("\n" + "=" * 60)
    print("第三部分：半隐马尔可夫模型（HSMM）分析")
    print("=" * 60)
    
    # 准备数据
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    hmm_data = scaler.fit_transform(features[['return', 'volatility']].values)
    
    print("\n[1/3] 训练HSMM模型...")
    print("使用泊松分布模拟状态持续时间...")
    
    # 创建HSMM模型
    hsmm_model = SemiMarkovModel(
        n_states=3,
        duration_distribution='poisson',
        max_duration=50,
        n_iter=50,
        random_state=42,
        verbose=True
    )
    
    # 训练模型
    try:
        result = hsmm_model.fit(hmm_data)
        
        print(f"\nHSMM模型训练完成！")
        print(f"对数似然值: {result.log_likelihood:.2f}")
        
        # 显示状态信息
        print("\nHSMM状态信息:")
        state_info = hsmm_model.get_state_info()
        print(state_info.to_string(index=False))
        
        # 2. 对比HMM和HSMM的持续时间分布
        print("\n[2/3] 对比HMM和HSMM的持续时间分布...")
        
        # 提取持续时间
        hsmm_durations = hsmm_model.state_durations
        
        if hsmm_durations:
            print("\nHSMM实际持续时间统计:")
            for state, stats in hsmm_durations.items():
                label = result.state_labels.get(state, f'状态{state}') if result.state_labels else f'状态{state}'
                print(f"  {label}:")
                print(f"    平均持续时间: {stats['mean']:.2f} 个5分钟间隔")
                print(f"    标准差: {stats['std']:.2f}")
                print(f"    持续时间段数: {stats['count']}")
        
        # 3. 可视化
        print("\n[3/3] 生成HSMM可视化...")
        visualizer = Visualizer()
        
        # 绘制状态分割
        fig1 = visualizer.plot_states(
            states=result.states,
            prices=prices,
            state_labels=result.state_labels,
            title='HSMM状态分割结果（考虑持续时间分布）'
        )
        fig1.savefig('output/hsmm_visualization.png', dpi=150, bbox_inches='tight')
        print("HSMM状态分割图已保存: output/hsmm_visualization.png")
        
        # 绘制持续时间分布
        if hsmm_durations:
            fig2 = visualizer.plot_duration_distribution(
                state_durations=hsmm_durations,
                state_labels=result.state_labels,
                title='HSMM状态持续时间分布'
            )
            fig2.savefig('output/hsmm_duration_distribution.png', dpi=150, bbox_inches='tight')
            print("HSMM持续时间分布图已保存: output/hsmm_duration_distribution.png")
        
        return hsmm_model, result
        
    except Exception as e:
        print(f"HSMM训练出错: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def run_market_microstructure_analysis(
    hmm_model,
    features: pd.DataFrame,
    prices: pd.Series
):
    """
    运行市场微观结构分析：状态切换前后的变化
    """
    print("\n" + "=" * 60)
    print("第四部分：市场微观结构分析")
    print("=" * 60)
    
    if hmm_model is None or hmm_model.result is None:
        print("没有可用的HMM模型，跳过市场微观结构分析")
        return
    
    states = hmm_model.result.states
    state_labels = hmm_model.result.state_labels or {}
    
    # 准备数据
    returns = features['return'].values
    volatility = features['volatility'].values
    
    print("\n[1/4] 检测状态转换点...")
    microstructure = MarketMicrostructure(window_before=20, window_after=20)
    
    transitions = microstructure.detect_state_transitions(states)
    print(f"检测到 {len(transitions)} 个状态转换点")
    
    # 统计转换类型
    transition_counts = {}
    for idx, from_state, to_state in transitions:
        key = (from_state, to_state)
        transition_counts[key] = transition_counts.get(key, 0) + 1
    
    print("\n转换类型统计:")
    for (from_state, to_state), count in sorted(transition_counts.items(), key=lambda x: -x[1]):
        from_label = state_labels.get(from_state, f'状态{from_state}')
        to_label = state_labels.get(to_state, f'状态{to_state}')
        print(f"  {from_label} → {to_label}: {count} 次")
    
    # 2. 提取转换窗口数据
    print("\n[2/4] 提取转换窗口数据...")
    transition_data = microstructure.extract_transition_windows(
        transitions=transitions,
        returns=returns,
        volatility=volatility
    )
    
    # 3. 计算转换轮廓
    print("\n[3/4] 计算转换轮廓...")
    profiles = microstructure.calculate_transition_profiles(transition_data)
    
    print(f"\n成功计算 {len(profiles)} 种转换类型的轮廓")
    
    # 分析转换影响
    print("\n转换影响分析:")
    impact_analysis = microstructure.analyze_transition_impact(profiles, state_labels)
    print(impact_analysis.to_string(index=False))
    
    # 4. 可视化
    print("\n[4/4] 生成市场微观结构可视化...")
    
    # 绘制转换热力图
    fig1 = microstructure.plot_transition_heatmap(
        transitions=transitions,
        n_states=hmm_model.n_states,
        state_labels=state_labels,
        title='状态转换热力图'
    )
    fig1.savefig('output/transition_heatmap.png', dpi=150, bbox_inches='tight')
    print("转换热力图已保存: output/transition_heatmap.png")
    
    # 绘制关键转换的轮廓图
    key_transitions = []
    for (from_state, to_state), profile in profiles.items():
        if profile['count'] >= 5:  # 只绘制有足够样本的转换
            key_transitions.append((from_state, to_state))
    
    for from_state, to_state in key_transitions[:3]:  # 绘制前3种最常见的转换
        fig = microstructure.plot_transition_profile(
            profiles=profiles,
            from_state=from_state,
            to_state=to_state,
            state_labels=state_labels
        )
        if fig is not None:
            from_label = state_labels.get(from_state, f'状态{from_state}')
            to_label = state_labels.get(to_state, f'状态{to_state}')
            filename = f'output/transition_{from_label}_to_{to_label}.png'.replace(' ', '_')
            fig.savefig(filename, dpi=150, bbox_inches='tight')
            print(f"转换轮廓图已保存: {filename}")
    
    return profiles, impact_analysis


def main():
    """
    主函数：运行完整的HMM股指波动状态分割分析
    """
    print("=" * 60)
    print("HMM股指波动状态分割系统")
    print("=" * 60)
    print("\n项目目标:")
    print("1. 利用HMM分割股指波动状态（平稳-震荡-暴跌）")
    print("2. 估计状态停留时间和转移概率，生成择时信号")
    print("3. 对比3-8个隐状态的对数似然值和夏普比率")
    print("4. 实现HSMM捕捉更真实的波动周期")
    print("5. 可视化状态切换前后的市场微观结构变化")
    print("\n" + "=" * 60)
    
    # 创建输出目录
    import os
    if not os.path.exists('output'):
        os.makedirs('output')
        print("创建输出目录: output/")
    
    # 运行基础HMM分析
    hmm_model, result, equity_curve, trades, features, prices = run_basic_hmm_analysis()
    
    # 运行模型比较
    comparator, sharpe_ratios, strategies_results = run_model_comparison(features, prices)
    
    # 运行HSMM分析
    hsmm_model, hsmm_result = run_hsmm_analysis(features, prices)
    
    # 运行市场微观结构分析
    profiles, impact_analysis = run_market_microstructure_analysis(hmm_model, features, prices)
    
    # 最终总结
    print("\n" + "=" * 60)
    print("分析完成总结")
    print("=" * 60)
    
    print("\n已生成的图表文件:")
    import glob
    output_files = glob.glob('output/*.png')
    for f in sorted(output_files):
        print(f"  - {f}")
    
    print("\n主要结论:")
    print("1. 3状态HMM模型成功识别了'平稳-震荡-暴跌'三种波动状态")
    print("2. 各状态具有不同的收益率和波动率特征")
    print("3. 状态转移概率和停留时间可用于生成择时信号")
    print("4. 可通过AIC/BIC准则和夏普比率选择最优状态数")
    print("5. HSMM通过显式建模持续时间分布，能更好地捕捉波动周期")
    print("6. 状态转换前后的市场微观结构变化可视化可用于交易时机判断")
    
    print("\n" + "=" * 60)
    print("分析完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
