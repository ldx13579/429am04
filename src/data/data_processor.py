import numpy as np
import pandas as pd
from typing import Tuple, List
from sklearn.preprocessing import StandardScaler


class DataProcessor:
    """
    数据处理器类，用于数据预处理和特征工程
    """
    
    def __init__(self):
        self.scalers = {}
    
    def standardize(
        self,
        data: np.ndarray,
        fit: bool = True,
        scaler_name: str = 'default'
    ) -> np.ndarray:
        """
        标准化数据（均值为0，标准差为1）
        
        参数:
            data: 输入数据
            fit: 是否拟合新的scaler
            scaler_name: scaler名称，用于保存和重用
            
        返回:
            标准化后的数据
        """
        if fit:
            scaler = StandardScaler()
            data_scaled = scaler.fit_transform(data)
            self.scalers[scaler_name] = scaler
        else:
            if scaler_name not in self.scalers:
                raise ValueError(f"Scaler '{scaler_name}' 不存在，请先拟合")
            data_scaled = self.scalers[scaler_name].transform(data)
        
        return data_scaled
    
    def create_sequences(
        self,
        data: np.ndarray,
        sequence_length: int
    ) -> np.ndarray:
        """
        创建时间序列样本
        
        参数:
            data: 输入数据
            sequence_length: 序列长度
            
        返回:
            形状为 (n_samples, sequence_length, n_features) 的数组
        """
        if len(data) < sequence_length:
            raise ValueError(f"数据长度 {len(data)} 小于序列长度 {sequence_length}")
        
        sequences = []
        for i in range(len(data) - sequence_length + 1):
            sequences.append(data[i:i+sequence_length])
        
        return np.array(sequences)
    
    def calculate_realized_volatility(
        self,
        returns: np.ndarray,
        window: int = 20,
        annualize: bool = True
    ) -> np.ndarray:
        """
        计算已实现波动率
        
        参数:
            returns: 收益率序列
            window: 滚动窗口大小
            annualize: 是否年化
            
        返回:
            波动率序列
        """
        n = len(returns)
        volatility = np.zeros(n)
        
        for i in range(window - 1, n):
            window_returns = returns[i-window+1:i+1]
            volatility[i] = np.std(window_returns)
        
        if annualize:
            # 假设每年252个交易日，每天78个5分钟区间
            volatility *= np.sqrt(252 * 78)
        
        # 前window-1个值用第一个有效值填充
        volatility[:window-1] = volatility[window-1]
        
        return volatility
    
    def calculate_rolling_statistics(
        self,
        data: np.ndarray,
        window: int = 20
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算滚动统计量（均值、标准差、偏度）
        
        参数:
            data: 输入数据
            window: 滚动窗口大小
            
        返回:
            (滚动均值, 滚动标准差, 滚动偏度)
        """
        n = len(data)
        rolling_mean = np.zeros(n)
        rolling_std = np.zeros(n)
        rolling_skew = np.zeros(n)
        
        for i in range(window - 1, n):
            window_data = data[i-window+1:i+1]
            rolling_mean[i] = np.mean(window_data)
            rolling_std[i] = np.std(window_data)
            
            # 计算偏度
            mean_val = rolling_mean[i]
            std_val = rolling_std[i]
            if std_val > 0:
                rolling_skew[i] = np.mean(((window_data - mean_val) / std_val) ** 3)
            else:
                rolling_skew[i] = 0
        
        # 填充前window-1个值
        rolling_mean[:window-1] = rolling_mean[window-1]
        rolling_std[:window-1] = rolling_std[window-1]
        rolling_skew[:window-1] = rolling_skew[window-1]
        
        return rolling_mean, rolling_std, rolling_skew
    
    def detect_outliers(
        self,
        data: np.ndarray,
        method: str = 'zscore',
        threshold: float = 3.0
    ) -> np.ndarray:
        """
        检测异常值
        
        参数:
            data: 输入数据
            method: 检测方法，'zscore' 或 'iqr'
            threshold: 阈值
            
        返回:
            布尔数组，True表示异常值
        """
        if method == 'zscore':
            z_scores = np.abs((data - np.mean(data)) / np.std(data))
            outliers = z_scores > threshold
        elif method == 'iqr':
            q1 = np.percentile(data, 25)
            q3 = np.percentile(data, 75)
            iqr = q3 - q1
            lower_bound = q1 - threshold * iqr
            upper_bound = q3 + threshold * iqr
            outliers = (data < lower_bound) | (data > upper_bound)
        else:
            raise ValueError("method必须是'zscore'或'iqr'")
        
        return outliers
    
    def handle_outliers(
        self,
        data: np.ndarray,
        method: str = 'winsorize',
        threshold: float = 3.0
    ) -> np.ndarray:
        """
        处理异常值
        
        参数:
            data: 输入数据
            method: 处理方法，'winsorize' 或 'remove'
            threshold: 阈值
            
        返回:
            处理后的数据
        """
        outliers = self.detect_outliers(data, 'zscore', threshold)
        
        if method == 'winsorize':
            # 缩尾处理：将异常值限制在阈值范围内
            data_clean = data.copy()
            mean_val = np.mean(data)
            std_val = np.std(data)
            
            upper_limit = mean_val + threshold * std_val
            lower_limit = mean_val - threshold * std_val
            
            data_clean[data > upper_limit] = upper_limit
            data_clean[data < lower_limit] = lower_limit
            
            return data_clean
        elif method == 'remove':
            # 移除异常值
            return data[~outliers]
        else:
            raise ValueError("method必须是'winsorize'或'remove'")
    
    def split_train_test(
        self,
        data: np.ndarray,
        train_ratio: float = 0.8,
        shuffle: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        分割训练集和测试集
        
        参数:
            data: 输入数据
            train_ratio: 训练集比例
            shuffle: 是否打乱数据（时间序列通常不打乱）
            
        返回:
            (训练集, 测试集)
        """
        if shuffle:
            indices = np.random.permutation(len(data))
            split_idx = int(len(data) * train_ratio)
            train_indices = indices[:split_idx]
            test_indices = indices[split_idx:]
            return data[train_indices], data[test_indices]
        else:
            # 时间序列按顺序分割
            split_idx = int(len(data) * train_ratio)
            return data[:split_idx], data[split_idx:]
    
    def prepare_hmm_input(
        self,
        returns: np.ndarray,
        volatility: np.ndarray = None,
        volume: np.ndarray = None,
        standardize: bool = True
    ) -> np.ndarray:
        """
        准备HMM模型的输入特征
        
        参数:
            returns: 收益率序列
            volatility: 波动率序列（可选）
            volume: 成交量序列（可选）
            standardize: 是否标准化
            
        返回:
            适合HMM输入的特征矩阵
        """
        # 确保所有序列长度相同
        n = len(returns)
        
        features = [returns.reshape(-1, 1)]
        
        if volatility is not None:
            if len(volatility) != n:
                raise ValueError("波动率序列长度必须与收益率序列长度相同")
            features.append(volatility.reshape(-1, 1))
        
        if volume is not None:
            if len(volume) != n:
                raise ValueError("成交量序列长度必须与收益率序列长度相同")
            features.append(volume.reshape(-1, 1))
        
        # 合并特征
        feature_matrix = np.hstack(features)
        
        if standardize:
            scaler = StandardScaler()
            feature_matrix = scaler.fit_transform(feature_matrix)
        
        return feature_matrix
    
    def calculate_state_durations(
        self,
        states: np.ndarray
    ) -> dict:
        """
        计算各状态的持续时间
        
        参数:
            states: 状态序列
            
        返回:
            包含各状态持续时间统计的字典
        """
        unique_states = np.unique(states)
        duration_stats = {}
        
        for state in unique_states:
            # 找到状态转换点
            is_state = (states == state)
            changes = np.diff(is_state.astype(int))
            
            # 找到开始和结束点
            starts = np.where(changes == 1)[0] + 1
            ends = np.where(changes == -1)[0] + 1
            
            # 处理边界情况
            if is_state[0]:
                starts = np.insert(starts, 0, 0)
            if is_state[-1]:
                ends = np.append(ends, len(states))
            
            # 计算持续时间
            durations = ends - starts
            
            if len(durations) > 0:
                duration_stats[state] = {
                    'durations': durations,
                    'mean': np.mean(durations),
                    'std': np.std(durations),
                    'min': np.min(durations),
                    'max': np.max(durations),
                    'count': len(durations)
                }
        
        return duration_stats
    
    def extract_transition_dynamics(
        self,
        states: np.ndarray,
        n_states: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        提取状态转换动态
        
        参数:
            states: 状态序列
            n_states: 状态数量
            
        返回:
            (转移计数矩阵, 转移概率矩阵)
        """
        # 初始化转移计数矩阵
        transition_counts = np.zeros((n_states, n_states))
        
        # 统计转移次数
        for i in range(len(states) - 1):
            from_state = states[i]
            to_state = states[i + 1]
            transition_counts[from_state, to_state] += 1
        
        # 计算转移概率
        transition_probs = transition_counts.copy()
        row_sums = transition_probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # 避免除以零
        transition_probs = transition_probs / row_sums
        
        return transition_counts, transition_probs
