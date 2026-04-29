import numpy as np
import pandas as pd
import yfinance as yf
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """
    数据加载器类，用于获取和处理股指5分钟数据
    """
    
    def __init__(self):
        self.data = None
        self.returns = None
        self.features = None
    
    def fetch_data(
        self,
        ticker: str = "^GSPC",
        start_date: str = "2020-01-01",
        end_date: str = "2024-12-31",
        interval: str = "5m"
    ) -> pd.DataFrame:
        """
        从Yahoo Finance获取5分钟数据
        
        参数:
            ticker: 股票代码，默认^GSPC（标普500）
            start_date: 开始日期
            end_date: 结束日期
            interval: 时间间隔，默认5分钟
            
        返回:
            包含OHLCV数据的DataFrame
        """
        print(f"正在获取 {ticker} 的 {interval} 数据...")
        
        try:
            # Yahoo Finance的5分钟数据最多只能获取最近60天
            # 所以我们需要分块获取
            data = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                interval=interval,
                progress=False
            )
            
            if data.empty:
                raise ValueError(f"无法获取 {ticker} 的数据")
            
            # 清理列名
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.droplevel(0)
            
            # 确保列名正确
            data.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            
            # 移除缺失值
            data = data.dropna()
            
            print(f"成功获取 {len(data)} 条数据")
            self.data = data
            return data
            
        except Exception as e:
            print(f"获取数据时出错: {e}")
            print("将使用模拟数据...")
            return self._generate_synthetic_data()
    
    def _generate_synthetic_data(
        self,
        n_samples: int = 10000,
        base_price: float = 4000.0,
        volatility: float = 0.001
    ) -> pd.DataFrame:
        """
        生成模拟的5分钟数据
        
        参数:
            n_samples: 样本数量
            base_price: 基准价格
            volatility: 波动率
            
        返回:
            模拟的OHLCV数据
        """
        np.random.seed(42)
        
        # 生成价格序列（随机游走 + 趋势 + 波动率聚类）
        returns = np.random.normal(0, volatility, n_samples)
        
        # 添加波动率聚类（GARCH效应）
        for i in range(1, n_samples):
            returns[i] = returns[i] * (0.8 + 0.2 * abs(returns[i-1]) / volatility)
        
        # 计算价格
        prices = base_price * np.cumprod(1 + returns)
        
        # 生成OHLC数据
        data = pd.DataFrame(index=pd.date_range(
            start='2023-01-01', periods=n_samples, freq='5min'
        ))
        
        data['Close'] = prices
        data['Open'] = data['Close'].shift(1)
        data['High'] = data[['Open', 'Close']].max(axis=1) * (1 + np.random.uniform(0, 0.001, n_samples))
        data['Low'] = data[['Open', 'Close']].min(axis=1) * (1 - np.random.uniform(0, 0.001, n_samples))
        data['Volume'] = np.random.randint(100000, 1000000, n_samples)
        
        # 填充第一个Open值
        data.loc[data.index[0], 'Open'] = base_price
        
        self.data = data
        print(f"生成了 {len(data)} 条模拟数据")
        return data
    
    def load_from_csv(self, file_path: str) -> pd.DataFrame:
        """
        从CSV文件加载数据
        
        参数:
            file_path: CSV文件路径
            
        返回:
            加载的DataFrame
        """
        try:
            data = pd.read_csv(file_path, index_col=0, parse_dates=True)
            print(f"从 {file_path} 加载了 {len(data)} 条数据")
            self.data = data
            return data
        except Exception as e:
            print(f"加载CSV文件时出错: {e}")
            raise
    
    def calculate_returns(self, method: str = 'log') -> pd.Series:
        """
        计算收益率
        
        参数:
            method: 收益率计算方法，'log'（对数收益率）或 'simple'（简单收益率）
            
        返回:
            收益率序列
        """
        if self.data is None:
            raise ValueError("请先加载数据")
        
        if method == 'log':
            returns = np.log(self.data['Close'] / self.data['Close'].shift(1))
        elif method == 'simple':
            returns = self.data['Close'].pct_change()
        else:
            raise ValueError("method必须是'log'或'simple'")
        
        # 移除第一个NaN值
        returns = returns.dropna()
        
        self.returns = returns
        return returns
    
    def extract_features(
        self,
        include_volume: bool = True,
        include_volatility: bool = True,
        rolling_window: int = 20
    ) -> pd.DataFrame:
        """
        提取特征用于HMM模型
        
        参数:
            include_volume: 是否包含成交量特征
            include_volatility: 是否包含波动率特征
            rolling_window: 滚动窗口大小
            
        返回:
            特征DataFrame
        """
        if self.returns is None:
            self.calculate_returns()
        
        features = pd.DataFrame(index=self.returns.index)
        
        # 基础收益率
        features['return'] = self.returns
        
        # 滚动波动率（已实现波动率）
        if include_volatility:
            features['volatility'] = self.returns.rolling(
                window=rolling_window, min_periods=1
            ).std() * np.sqrt(252 * 78)  # 年化（假设每天78个5分钟区间）
        
        # 成交量相关特征
        if include_volume and 'Volume' in self.data.columns:
            # 成交量变化率
            volume_returns = np.log(self.data['Volume'] / self.data['Volume'].shift(1))
            features['volume_return'] = volume_returns.reindex(features.index)
            
            # 相对成交量
            avg_volume = self.data['Volume'].rolling(window=rolling_window, min_periods=1).mean()
            features['relative_volume'] = (self.data['Volume'] / avg_volume).reindex(features.index)
        
        # 价格范围特征
        if all(col in self.data.columns for col in ['High', 'Low', 'Close']):
            # 真实波幅（True Range）
            high_low = self.data['High'] - self.data['Low']
            high_close = abs(self.data['High'] - self.data['Close'].shift(1))
            low_close = abs(self.data['Low'] - self.data['Close'].shift(1))
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            features['true_range'] = tr.reindex(features.index)
        
        # 移除包含NaN的行
        features = features.dropna()
        
        self.features = features
        return features
    
    def split_data(
        self,
        train_ratio: float = 0.8
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        分割训练集和测试集
        
        参数:
            train_ratio: 训练集比例
            
        返回:
            (训练集, 测试集)
        """
        if self.features is None:
            raise ValueError("请先提取特征")
        
        split_idx = int(len(self.features) * train_ratio)
        
        train_data = self.features.iloc[:split_idx]
        test_data = self.features.iloc[split_idx:]
        
        print(f"训练集大小: {len(train_data)}, 测试集大小: {len(test_data)}")
        
        return train_data, test_data
    
    def get_returns_for_hmm(self, feature_columns: list = None) -> np.ndarray:
        """
        获取适合HMM输入的收益率数据
        
        参数:
            feature_columns: 要使用的特征列名列表
            
        返回:
            适合HMM输入的numpy数组
        """
        if self.features is None:
            raise ValueError("请先提取特征")
        
        if feature_columns is None:
            # 默认使用收益率和波动率
            feature_columns = ['return', 'volatility']
        
        # 确保所有特征列都存在
        for col in feature_columns:
            if col not in self.features.columns:
                raise ValueError(f"特征列 {col} 不存在")
        
        # 提取特征并转换为numpy数组
        data = self.features[feature_columns].values
        
        # 标准化（对HMM很重要）
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        return data_scaled
