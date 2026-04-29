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


class MicrostructureFeatures:
    """
    市场微观结构特征计算类
    
    计算以下特征：
    1. 买卖价差 (Bid-Ask Spread)
    2. 有效价差 (Effective Spread)
    3. 订单流不平衡 (Order Flow Imbalance)
    4. 成交量加权平均价格 (VWAP)
    5. 价格冲击 (Price Impact)
    6. 流动性指标
    """
    
    def __init__(self):
        pass
    
    def calculate_bid_ask_spread(
        self,
        bid: np.ndarray,
        ask: np.ndarray,
        mid_price: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算买卖价差
        
        参数:
            bid: 买价序列
            ask: 卖价序列
            mid_price: 中间价（可选，自动计算如果未提供）
            
        返回:
            (绝对价差, 相对价差)
        """
        if mid_price is None:
            mid_price = (bid + ask) / 2
        
        # 绝对价差
        absolute_spread = ask - bid
        
        # 相对价差（相对于中间价）
        relative_spread = absolute_spread / mid_price
        relative_spread[mid_price == 0] = 0  # 避免除以零
        
        return absolute_spread, relative_spread
    
    def calculate_effective_spread(
        self,
        trade_price: np.ndarray,
        mid_price: np.ndarray,
        trade_direction: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算有效价差
        
        有效价差 = 2 * |交易价格 - 中间价|
        相对有效价差 = 有效价差 / 中间价
        
        参数:
            trade_price: 交易价格
            mid_price: 中间价
            trade_direction: 交易方向（1: 买方发起, -1: 卖方发起, 0: 未知）
            
        返回:
            (有效价差, 相对有效价差)
        """
        # 计算有效价差
        effective_spread = 2 * np.abs(trade_price - mid_price)
        
        # 相对有效价差
        relative_spread = effective_spread / mid_price
        relative_spread[mid_price == 0] = 0
        
        # 如果有交易方向，可以计算有符号的有效价差
        signed_spread = None
        if trade_direction is not None:
            signed_spread = 2 * trade_direction * (trade_price - mid_price)
        
        return effective_spread, relative_spread
    
    def calculate_order_flow_imbalance(
        self,
        buy_volume: np.ndarray,
        sell_volume: np.ndarray,
        window: int = 20
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算订单流不平衡
        
        OFI = (买入成交量 - 卖出成交量) / (买入成交量 + 卖出成交量)
        
        参数:
            buy_volume: 买入成交量
            sell_volume: 卖出成交量
            window: 滚动窗口大小
            
        返回:
            (订单流不平衡, 累计订单流不平衡)
        """
        n = len(buy_volume)
        
        # 计算订单流不平衡
        total_volume = buy_volume + sell_volume
        ofi = np.zeros(n)
        
        # 避免除以零
        mask = total_volume > 0
        ofi[mask] = (buy_volume[mask] - sell_volume[mask]) / total_volume[mask]
        ofi[~mask] = 0
        
        # 滚动窗口的累计订单流不平衡
        cumulative_ofi = np.zeros(n)
        for i in range(n):
            start_idx = max(0, i - window + 1)
            cumulative_ofi[i] = np.sum(ofi[start_idx:i+1])
        
        return ofi, cumulative_ofi
    
    def calculate_vwap(
        self,
        prices: np.ndarray,
        volumes: np.ndarray,
        window: int = None
    ) -> np.ndarray:
        """
        计算成交量加权平均价格 (VWAP)
        
        VWAP = Σ(价格 * 成交量) / Σ(成交量)
        
        参数:
            prices: 价格序列
            volumes: 成交量序列
            window: 滚动窗口大小（None表示计算累积VWAP）
            
        返回:
            VWAP序列
        """
        n = len(prices)
        
        if window is None:
            # 累积VWAP
            cumulative_pv = np.cumsum(prices * volumes)
            cumulative_v = np.cumsum(volumes)
            
            vwap = np.zeros(n)
            mask = cumulative_v > 0
            vwap[mask] = cumulative_pv[mask] / cumulative_v[mask]
            vwap[~mask] = prices[~mask]  # 没有成交量时使用价格本身
        else:
            # 滚动VWAP
            vwap = np.zeros(n)
            for i in range(n):
                start_idx = max(0, i - window + 1)
                window_pv = np.sum(prices[start_idx:i+1] * volumes[start_idx:i+1])
                window_v = np.sum(volumes[start_idx:i+1])
                
                if window_v > 0:
                    vwap[i] = window_pv / window_v
                else:
                    vwap[i] = prices[i]
        
        return vwap
    
    def calculate_price_impact(
        self,
        returns: np.ndarray,
        order_flow: np.ndarray,
        window: int = 20
    ) -> Tuple[np.ndarray, float]:
        """
        计算价格冲击
        
        价格冲击衡量订单流对价格的影响程度。
        使用回归：收益率 = λ * 订单流 + ε
        
        参数:
            returns: 收益率序列
            order_flow: 订单流序列（如OFI）
            window: 滚动窗口大小
            
        返回:
            (滚动λ系数, 平均λ系数)
        """
        n = len(returns)
        
        lambda_coeffs = np.zeros(n)
        
        for i in range(window - 1, n):
            # 提取窗口数据
            y = returns[i-window+1:i+1]
            x = order_flow[i-window+1:i+1]
            
            # 线性回归：y = λ * x
            # λ = cov(x, y) / var(x)
            cov_xy = np.cov(x, y)[0, 1]
            var_x = np.var(x)
            
            if var_x > 0:
                lambda_coeffs[i] = cov_xy / var_x
            else:
                lambda_coeffs[i] = 0
        
        # 填充前window-1个值
        lambda_coeffs[:window-1] = lambda_coeffs[window-1]
        
        # 平均λ系数
        avg_lambda = np.mean(lambda_coeffs[window-1:]) if n > window else 0
        
        return lambda_coeffs, avg_lambda
    
    def calculate_liquidity_measures(
        self,
        bid: np.ndarray,
        ask: np.ndarray,
        trade_price: np.ndarray,
        mid_price: np.ndarray,
        volume: np.ndarray,
        returns: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        计算综合流动性指标
        
        参数:
            bid: 买价
            ask: 卖价
            trade_price: 交易价格
            mid_price: 中间价
            volume: 成交量
            returns: 收益率
            
        返回:
            包含各种流动性指标的字典
        """
        liquidity_measures = {}
        
        # 1. 买卖价差
        abs_spread, rel_spread = self.calculate_bid_ask_spread(bid, ask, mid_price)
        liquidity_measures['absolute_spread'] = abs_spread
        liquidity_measures['relative_spread'] = rel_spread
        
        # 2. 有效价差
        eff_spread, rel_eff_spread = self.calculate_effective_spread(trade_price, mid_price)
        liquidity_measures['effective_spread'] = eff_spread
        liquidity_measures['relative_effective_spread'] = rel_eff_spread
        
        # 3. 市场深度（简化：用成交量代理）
        liquidity_measures['market_depth'] = volume
        
        # 4. 价格波动率（反向指标：波动率越高流动性越低）
        rolling_vol = pd.Series(returns).rolling(window=20, min_periods=1).std().values
        liquidity_measures['price_volatility'] = rolling_vol
        
        # 5. 综合流动性得分（标准化后的综合指标）
        # 价差越低、深度越高、波动率越低，流动性越好
        from sklearn.preprocessing import StandardScaler
        
        # 标准化
        scaler = StandardScaler()
        
        # 相对价差（负向指标）
        norm_spread = -scaler.fit_transform(rel_spread.reshape(-1, 1)).flatten()
        
        # 市场深度（正向指标）
        norm_depth = scaler.fit_transform(volume.reshape(-1, 1)).flatten()
        
        # 波动率（负向指标）
        norm_vol = -scaler.fit_transform(rolling_vol.reshape(-1, 1)).flatten()
        
        # 综合得分
        liquidity_score = (norm_spread + norm_depth + norm_vol) / 3
        liquidity_measures['liquidity_score'] = liquidity_score
        
        return liquidity_measures
    
    def extract_microstructure_features(
        self,
        data: pd.DataFrame,
        bid_col: str = 'Bid',
        ask_col: str = 'Ask',
        price_col: str = 'Close',
        volume_col: str = 'Volume',
        open_col: str = 'Open',
        high_col: str = 'High',
        low_col: str = 'Low'
    ) -> pd.DataFrame:
        """
        从DataFrame提取市场微观结构特征
        
        参数:
            data: 包含OHLCV数据的DataFrame
            bid_col: 买价列名（可选，用High/Low模拟如果不存在）
            ask_col: 卖价列名（可选）
            price_col: 价格列名
            volume_col: 成交量列名
            open_col: 开盘价列名
            high_col: 最高价列名
            low_col: 最低价列名
            
        返回:
            包含微观结构特征的DataFrame
        """
        features = pd.DataFrame(index=data.index)
        
        # 基础价格和成交量
        prices = data[price_col].values
        volumes = data[volume_col].values
        
        # 如果没有买卖价，用High/Low模拟
        if bid_col in data.columns and ask_col in data.columns:
            bid = data[bid_col].values
            ask = data[ask_col].values
        else:
            # 用High模拟卖价，Low模拟买价
            bid = data[low_col].values
            ask = data[high_col].values
        
        mid_price = (bid + ask) / 2
        
        # 收益率
        returns = np.diff(np.log(prices), prepend=0)
        
        # 1. 买卖价差
        abs_spread, rel_spread = self.calculate_bid_ask_spread(bid, ask, mid_price)
        features['absolute_spread'] = abs_spread
        features['relative_spread'] = rel_spread
        
        # 2. 有效价差（用收盘价模拟交易价格）
        eff_spread, rel_eff_spread = self.calculate_effective_spread(prices, mid_price)
        features['effective_spread'] = eff_spread
        features['relative_effective_spread'] = rel_eff_spread
        
        # 3. 模拟订单流不平衡（用价格变化方向模拟买卖方向）
        price_changes = np.diff(prices, prepend=prices[0])
        buy_volume = np.where(price_changes > 0, volumes, 0)
        sell_volume = np.where(price_changes < 0, volumes, 0)
        
        ofi, cum_ofi = self.calculate_order_flow_imbalance(buy_volume, sell_volume, window=20)
        features['order_flow_imbalance'] = ofi
        features['cumulative_ofi'] = cum_ofi
        
        # 4. VWAP
        vwap = self.calculate_vwap(prices, volumes, window=20)
        features['vwap'] = vwap
        features['vwap_deviation'] = (prices - vwap) / vwap  # 价格与VWAP的偏离
        
        # 5. 价格冲击
        lambda_coeffs, avg_lambda = self.calculate_price_impact(returns, ofi, window=20)
        features['price_impact_lambda'] = lambda_coeffs
        
        # 6. 其他流动性指标
        # 价格范围（High-Low）
        price_range = data[high_col] - data[low_col]
        features['price_range'] = price_range.values
        features['relative_range'] = (price_range / mid_price).values
        
        # 7. 波动率指标
        rolling_vol = pd.Series(returns).rolling(window=20, min_periods=1).std().values
        features['realized_volatility'] = rolling_vol
        
        # 8. 成交量特征
        features['volume_velocity'] = volumes  # 成交量
        features['volume_change'] = np.diff(volumes, prepend=volumes[0])
        
        return features
    
    def detect_liquidity_dryup(
        self,
        features: pd.DataFrame,
        spread_threshold: float = 0.95,
        volume_threshold: float = 0.05,
        window: int = 50
    ) -> pd.Series:
        """
        检测流动性枯竭
        
        流动性枯竭的特征：
        1. 买卖价差急剧扩大（超过历史分位数）
        2. 成交量急剧萎缩
        3. 价格冲击系数增大
        4. 波动率上升
        
        参数:
            features: 微观结构特征DataFrame
            spread_threshold: 价差分位数阈值
            volume_threshold: 成交量分位数阈值
            window: 历史窗口大小
            
        返回:
            流动性枯竭指示序列（1表示枯竭，0表示正常）
        """
        n = len(features)
        liquidity_dryup = np.zeros(n, dtype=int)
        
        # 计算滚动分位数
        for i in range(window, n):
            window_data = features.iloc[i-window:i]
            
            # 条件1：价差超过历史高分位数
            if 'relative_spread' in features.columns:
                spread_q = np.quantile(window_data['relative_spread'], spread_threshold)
                high_spread = features['relative_spread'].iloc[i] > spread_q
            else:
                high_spread = False
            
            # 条件2：成交量低于历史低分位数
            if 'volume_velocity' in features.columns:
                volume_q = np.quantile(window_data['volume_velocity'], volume_threshold)
                low_volume = features['volume_velocity'].iloc[i] < volume_q
            else:
                low_volume = False
            
            # 条件3：价格冲击增大
            if 'price_impact_lambda' in features.columns:
                lambda_q = np.quantile(window_data['price_impact_lambda'], 0.9)
                high_impact = features['price_impact_lambda'].iloc[i] > lambda_q
            else:
                high_impact = False
            
            # 条件4：波动率上升
            if 'realized_volatility' in features.columns:
                vol_q = np.quantile(window_data['realized_volatility'], 0.9)
                high_vol = features['realized_volatility'].iloc[i] > vol_q
            else:
                high_vol = False
            
            # 综合判断：多个条件同时满足时判断为流动性枯竭
            conditions_met = sum([high_spread, low_volume, high_impact, high_vol])
            if conditions_met >= 3:
                liquidity_dryup[i] = 1
        
        return pd.Series(liquidity_dryup, index=features.index, name='liquidity_dryup')

