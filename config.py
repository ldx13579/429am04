"""
配置文件：HMM股指波动状态分割系统
"""

# 数据配置
DATA_CONFIG = {
    # 股票代码：^GSPC(标普500), ^DJI(道琼斯), ^IXIC(纳斯达克), 000001.SS(上证指数)
    'ticker': '^GSPC',
    'start_date': '2023-01-01',
    'end_date': '2024-12-31',
    'interval': '5m',  # 5分钟数据
    'use_synthetic_data': True,  # 是否使用模拟数据
    'n_samples': 5000,  # 模拟数据样本数
}

# HMM模型配置
HMM_CONFIG = {
    'n_states': 3,  # 默认状态数
    'min_states': 3,  # 比较时最小状态数
    'max_states': 8,  # 比较时最大状态数
    'covariance_type': 'full',  # 协方差类型：'spherical', 'diag', 'full', 'tied'
    'n_iter': 1000,  # 最大迭代次数
    'random_state': 42,  # 随机种子
    'verbose': True,  # 是否打印训练信息
}

# HSMM模型配置
HSMM_CONFIG = {
    'n_states': 3,
    'duration_distribution': 'poisson',  # 持续时间分布：'poisson', 'gamma', 'lognormal', 'fixed'
    'max_duration': 50,  # 最大持续时间
    'n_iter': 50,  # 迭代次数
    'random_state': 42,
}

# 交易策略配置
STRATEGY_CONFIG = {
    'initial_capital': 1000000.0,  # 初始资金
    'transaction_cost': 0.001,  # 交易手续费率 0.1%
    'position_size': 0.8,  # 仓位大小 80%
    'long_threshold': 0.2,  # 多头信号阈值
    'short_threshold': -0.2,  # 空头信号阈值
    'smooth_window': 5,  # 信号平滑窗口
}

# 状态信号映射
STATE_SIGNAL_MAP = {
    # 3状态模型默认映射
    0: 0.3,   # 平稳：轻微看多
    1: 0.0,   # 震荡：中性
    2: -0.8,  # 暴跌：看空
}

# 状态标签
STATE_LABELS = {
    0: '平稳',
    1: '震荡',
    2: '暴跌',
}

# 可视化配置
VISUALIZATION_CONFIG = {
    'figsize': (14, 8),
    'style': 'seaborn-v0_8',
    'dpi': 150,
    'save_dir': 'output',
}

# 市场微观结构分析配置
MICROSTRUCTURE_CONFIG = {
    'window_before': 20,  # 转换前观察窗口
    'window_after': 20,   # 转换后观察窗口
}
