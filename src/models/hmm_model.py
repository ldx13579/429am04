import numpy as np
import pandas as pd
from hmmlearn import hmm
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class HMMResult:
    """HMM模型结果数据类"""
    states: np.ndarray
    transition_matrix: np.ndarray
    means: np.ndarray
    covars: np.ndarray
    start_probabilities: np.ndarray
    log_likelihood: float
    state_labels: Dict[int, str] = None


class HMMModel:
    """
    隐马尔可夫模型类，用于股指波动状态分割
    """
    
    # 预定义的状态标签映射
    STATE_LABELS_3 = {0: '平稳', 1: '震荡', 2: '暴跌'}
    STATE_LABELS_GENERAL = {}
    
    def __init__(
        self,
        n_states: int = 3,
        covariance_type: str = 'full',
        n_iter: int = 1000,
        random_state: int = 42,
        verbose: bool = False
    ):
        """
        初始化HMM模型
        
        参数:
            n_states: 隐状态数量，默认3（平稳-震荡-暴跌）
            covariance_type: 协方差类型，'spherical', 'diag', 'full', 'tied'
            n_iter: 最大迭代次数
            random_state: 随机种子
            verbose: 是否打印训练信息
        """
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.verbose = verbose
        
        self.model = None
        self.result = None
        self.is_fitted = False
        
        # 状态统计信息
        self.state_statistics = None
        self.state_durations = None
    
    def _initialize_model(self):
        """初始化HMM模型"""
        self.model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state,
            verbose=self.verbose
        )
    
    def fit(self, data: np.ndarray) -> HMMResult:
        """
        训练HMM模型
        
        参数:
            data: 观测数据，形状为 (n_samples, n_features)
            
        返回:
            HMMResult对象
        """
        if self.verbose:
            print(f"开始训练HMM模型，状态数: {self.n_states}")
        
        # 初始化模型
        self._initialize_model()
        
        # 训练模型
        self.model.fit(data)
        
        # 预测状态序列
        states = self.model.predict(data)
        
        # 计算对数似然值
        log_likelihood = self.model.score(data)
        
        # 创建结果对象
        self.result = HMMResult(
            states=states,
            transition_matrix=self.model.transmat_,
            means=self.model.means_,
            covars=self.model.covars_,
            start_probabilities=self.model.startprob_,
            log_likelihood=log_likelihood
        )
        
        # 标记状态（根据收益率均值排序）
        self._label_states(data)
        
        # 计算状态统计信息
        self._calculate_state_statistics(data)
        
        # 计算状态持续时间
        self._calculate_state_durations()
        
        self.is_fitted = True
        
        if self.verbose:
            print(f"模型训练完成，对数似然值: {log_likelihood:.2f}")
            print(f"状态分布: {np.bincount(states)}")
        
        return self.result
    
    def _label_states(self, data: np.ndarray):
        """
        根据特征值标记状态
        
        对于3状态模型：
        - 低波动率、低绝对收益率 → 平稳
        - 中等波动率、中等收益率 → 震荡
        - 高波动率、负收益率 → 暴跌
        
        参数:
            data: 观测数据
        """
        if self.result is None:
            return
        
        # 计算每个状态的特征统计值
        n_features = data.shape[1] if len(data.shape) > 1 else 1
        state_stats = []
        for state in range(self.n_states):
            state_mask = (self.result.states == state)
            if np.sum(state_mask) > 0:
                state_data = data[state_mask]
                if n_features == 1:
                    # 单列数据：用该列自身的标准差作为波动率
                    return_mean = np.mean(state_data)
                    volatility = np.std(state_data)
                    vol_feature = volatility
                else:
                    # 多列数据：第一列为收益率，第二列为波动率
                    return_mean = np.mean(state_data[:, 0])
                    volatility = np.std(state_data[:, 0])
                    vol_feature = np.mean(state_data[:, 1]) if n_features > 1 else volatility
                
                state_stats.append({
                    'state': state,
                    'return_mean': return_mean,
                    'volatility': vol_feature,
                    'score': vol_feature  # 按波动率排序
                })
        
        if len(state_stats) == 0:
            return
        
        # 按波动率排序
        state_stats.sort(key=lambda x: x['volatility'])
        
        # 重新映射状态
        if self.n_states == 3:
            # 3状态：平稳(低波动)、震荡(中波动)、暴跌(高波动+负收益)
            # 检查高波动状态的收益率
            high_vol_state = state_stats[-1]
            if high_vol_state['return_mean'] < 0:
                # 高波动且负收益 → 暴跌
                labels = {
                    state_stats[0]['state']: '平稳',
                    state_stats[1]['state']: '震荡',
                    state_stats[2]['state']: '暴跌'
                }
            else:
                # 按波动率简单标记
                labels = {
                    state_stats[0]['state']: '平稳',
                    state_stats[1]['state']: '震荡',
                    state_stats[2]['state']: '高波动'
                }
        else:
            # 一般情况：按波动率从低到高标记
            labels = {}
            for i, stat in enumerate(state_stats):
                labels[stat['state']] = f'状态{i+1}(波动率{"低" if i==0 else "中" if i < len(state_stats)-1 else "高"})'
        
        self.result.state_labels = labels
    
    def _calculate_state_statistics(self, data: np.ndarray):
        """
        计算每个状态的统计信息
        
        参数:
            data: 观测数据
        """
        if self.result is None:
            return
        
        n_features = data.shape[1] if len(data.shape) > 1 else 1
        statistics = {}
        for state in range(self.n_states):
            state_mask = (self.result.states == state)
            state_count = np.sum(state_mask)
            
            if state_count > 0:
                state_data = data[state_mask]
                
                if n_features == 1:
                    # 单列数据
                    return_mean = np.mean(state_data)
                    return_std = np.std(state_data)
                    return_min = np.min(state_data)
                    return_max = np.max(state_data)
                    volatility_mean = return_std  # 用自身标准差作为波动率
                else:
                    # 多列数据
                    return_mean = np.mean(state_data[:, 0])
                    return_std = np.std(state_data[:, 0])
                    return_min = np.min(state_data[:, 0])
                    return_max = np.max(state_data[:, 0])
                    volatility_mean = np.mean(state_data[:, 1]) if n_features > 1 else 0
                
                statistics[state] = {
                    'count': state_count,
                    'percentage': state_count / len(data) * 100,
                    'return_mean': return_mean,
                    'return_std': return_std,
                    'return_min': return_min,
                    'return_max': return_max,
                    'volatility_mean': volatility_mean,
                }
        
        self.state_statistics = statistics
    
    def _calculate_state_durations(self):
        """
        计算各状态的持续时间统计
        """
        if self.result is None:
            return
        
        states = self.result.states
        duration_stats = {}
        
        for state in range(self.n_states):
            is_state = (states == state)
            changes = np.diff(is_state.astype(int))
            
            starts = np.where(changes == 1)[0] + 1
            ends = np.where(changes == -1)[0] + 1
            
            if is_state[0]:
                starts = np.insert(starts, 0, 0)
            if is_state[-1]:
                ends = np.append(ends, len(states))
            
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
        
        self.state_durations = duration_stats
    
    def predict(self, data: np.ndarray) -> np.ndarray:
        """
        预测新数据的状态
        
        参数:
            data: 观测数据
            
        返回:
            状态序列
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        return self.model.predict(data)
    
    def predict_proba(self, data: np.ndarray) -> np.ndarray:
        """
        预测各状态的概率
        
        参数:
            data: 观测数据
            
        返回:
            概率矩阵，形状为 (n_samples, n_states)
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        return self.model.predict_proba(data)
    
    def score(self, data: np.ndarray) -> float:
        """
        计算数据的对数似然值
        
        参数:
            data: 观测数据
            
        返回:
            对数似然值
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        return self.model.score(data)
    
    def get_transition_probabilities(self) -> np.ndarray:
        """
        获取状态转移概率矩阵
        
        返回:
            转移概率矩阵
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        return self.result.transition_matrix
    
    def get_expected_duration(self, state: int) -> float:
        """
        计算期望停留时间
        
        对于马尔可夫链，状态i的期望停留时间为 1 / (1 - p_ii)
        
        参数:
            state: 状态索引
            
        返回:
            期望停留时间
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        transmat = self.result.transition_matrix
        stay_prob = transmat[state, state]
        
        if stay_prob >= 1.0:
            return float('inf')
        
        return 1.0 / (1.0 - stay_prob)
    
    def generate_timing_signals(
        self,
        states: np.ndarray = None,
        state_weights: Dict[int, float] = None
    ) -> np.ndarray:
        """
        生成择时信号
        
        信号规则：
        - 平稳状态：中性或轻微看多
        - 震荡状态：中性
        - 暴跌状态：看空或减仓
        
        参数:
            states: 状态序列，如果为None则使用训练时的状态
            state_weights: 状态权重映射
            
        返回:
            信号数组，取值范围 [-1, 1]
        """
        if states is None:
            if self.result is None:
                raise ValueError("没有可用的状态序列")
            states = self.result.states
        
        if state_weights is None:
            # 按状态波动率动态分配权重
            # 策略：低波动率 -> 看多（正权重），高波动率 -> 看空（负权重）
            # 权重范围：从 0.3（最低波动率）线性递减到 -0.8（最高波动率）
            
            if self.state_statistics is None or len(self.state_statistics) == 0:
                # 如果没有状态统计信息，使用默认中性权重
                state_weights = {i: 0.0 for i in range(self.n_states)}
            else:
                # 按波动率排序状态
                state_volatility = []
                for state in range(self.n_states):
                    if state in self.state_statistics:
                        vol = self.state_statistics[state].get('volatility_mean', 0)
                        state_volatility.append((state, vol))
                
                # 按波动率从低到高排序
                state_volatility.sort(key=lambda x: x[1])
                
                # 动态分配权重
                n = len(state_volatility)
                state_weights = {}
                
                if n == 0:
                    state_weights = {i: 0.0 for i in range(self.n_states)}
                elif n == 1:
                    # 只有一个状态，中性
                    state_weights[state_volatility[0][0]] = 0.0
                else:
                    # 线性映射：低波动率 -> 0.3，高波动率 -> -0.8
                    # 权重 = 0.3 - 1.1 * (idx / (n-1))
                    for idx, (state, vol) in enumerate(state_volatility):
                        # 线性插值
                        weight = 0.3 - 1.1 * (idx / (n - 1))
                        state_weights[state] = weight
                
                # 确保所有状态都有权重
                for state in range(self.n_states):
                    if state not in state_weights:
                        state_weights[state] = 0.0
        
        # 生成信号
        signals = np.array([state_weights.get(s, 0.0) for s in states])
        
        return signals
    
    def get_state_info(self) -> pd.DataFrame:
        """
        获取状态信息的DataFrame
        
        返回:
            包含状态信息的DataFrame
        """
        if self.state_statistics is None:
            return pd.DataFrame()
        
        rows = []
        for state, stats in self.state_statistics.items():
            row = {
                '状态': state,
                '标签': self.result.state_labels.get(state, f'状态{state}') if self.result and self.result.state_labels else f'状态{state}',
                '样本数': stats['count'],
                '占比(%)': f"{stats['percentage']:.2f}",
                '收益率均值': f"{stats['return_mean']:.6f}",
                '收益率标准差': f"{stats['return_std']:.6f}",
                '波动率均值': f"{stats['volatility_mean']:.4f}",
            }
            
            # 添加持续时间信息
            if self.state_durations and state in self.state_durations:
                dur = self.state_durations[state]
                row['平均持续时间(5分钟)'] = f"{dur['mean']:.2f}"
                row['期望停留时间'] = f"{self.get_expected_duration(state):.2f}"
            
            rows.append(row)
        
        return pd.DataFrame(rows)
    
    def get_transition_matrix_df(self) -> pd.DataFrame:
        """
        获取转移概率矩阵的DataFrame
        
        返回:
            转移概率矩阵DataFrame
        """
        if self.result is None:
            return pd.DataFrame()
        
        transmat = self.result.transition_matrix
        labels = self.result.state_labels or {}
        
        # 创建索引和列名
        idx_names = [labels.get(i, f'状态{i}') for i in range(self.n_states)]
        col_names = [f'→{labels.get(i, f"状态{i}")}' for i in range(self.n_states)]
        
        df = pd.DataFrame(transmat, index=idx_names, columns=col_names)
        
        # 格式化显示
        df = df.applymap(lambda x: f"{x:.4f}")
        
        return df


class HMMComparator:
    """
    HMM模型比较器，用于比较不同状态数的模型性能
    """
    
    def __init__(
        self,
        min_states: int = 3,
        max_states: int = 8,
        covariance_type: str = 'full',
        n_iter: int = 1000,
        random_state: int = 42
    ):
        """
        初始化比较器
        
        参数:
            min_states: 最小状态数
            max_states: 最大状态数
            covariance_type: 协方差类型
            n_iter: 迭代次数
            random_state: 随机种子
        """
        self.min_states = min_states
        self.max_states = max_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state
        
        self.results = {}
        self.models = {}
    
    def compare(
        self,
        train_data: np.ndarray,
        test_data: np.ndarray = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        比较不同状态数的模型
        
        参数:
            train_data: 训练数据
            test_data: 测试数据（可选）
            verbose: 是否打印进度
            
        返回:
            包含比较结果的DataFrame
        """
        comparison_results = []
        
        for n_states in range(self.min_states, self.max_states + 1):
            if verbose:
                print(f"\n训练 {n_states} 状态模型...")
            
            # 创建并训练模型
            model = HMMModel(
                n_states=n_states,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                random_state=self.random_state,
                verbose=verbose
            )
            
            result = model.fit(train_data)
            
            # 计算测试集似然值
            test_likelihood = None
            if test_data is not None:
                test_likelihood = model.score(test_data)
            
            # 保存结果
            self.results[n_states] = {
                'train_likelihood': result.log_likelihood,
                'test_likelihood': test_likelihood,
                'n_params': self._calculate_n_params(n_states, train_data.shape[1])
            }
            self.models[n_states] = model
            
            # 计算AIC和BIC
            n_params = self._calculate_n_params(n_states, train_data.shape[1])
            n_samples = len(train_data)
            
            aic = 2 * n_params - 2 * result.log_likelihood
            bic = n_params * np.log(n_samples) - 2 * result.log_likelihood
            
            row = {
                '状态数': n_states,
                '训练集对数似然': result.log_likelihood,
                '参数数量': n_params,
                'AIC': aic,
                'BIC': bic
            }
            
            if test_likelihood is not None:
                row['测试集对数似然'] = test_likelihood
            
            comparison_results.append(row)
        
        return pd.DataFrame(comparison_results)
    
    def _calculate_n_params(self, n_states: int, n_features: int) -> int:
        """
        计算模型参数数量
        
        参数:
            n_states: 状态数
            n_features: 特征数
            
        返回:
            参数数量
        """
        # 初始概率: n_states - 1
        # 转移概率: n_states * (n_states - 1)
        # 均值: n_states * n_features
        # 协方差: 取决于协方差类型
        
        start_params = n_states - 1
        trans_params = n_states * (n_states - 1)
        mean_params = n_states * n_features
        
        if self.covariance_type == 'spherical':
            cov_params = n_states
        elif self.covariance_type == 'diag':
            cov_params = n_states * n_features
        elif self.covariance_type == 'full':
            # 全协方差：每个状态有 n_features*(n_features+1)//2 个参数（上三角矩阵）
            # 使用整数除法，避免小数
            cov_params = n_states * n_features * (n_features + 1) // 2
        elif self.covariance_type == 'tied':
            # 共享协方差：n_features*(n_features+1)//2 个参数
            cov_params = n_features * (n_features + 1) // 2
        else:
            cov_params = 0
        
        # 所有参数都是整数，直接相加
        return start_params + trans_params + mean_params + cov_params
    
    def get_best_model(self, criterion: str = 'BIC') -> Tuple[int, HMMModel]:
        """
        根据准则选择最佳模型
        
        参数:
            criterion: 选择准则，'AIC', 'BIC', 或 'likelihood'
            
        返回:
            (最佳状态数, 最佳模型)
        """
        if not self.results:
            raise ValueError("没有可比较的模型结果")
        
        if criterion == 'likelihood':
            # 选择对数似然最大的
            best_n = max(self.results.keys(), key=lambda k: self.results[k]['train_likelihood'])
        elif criterion in ['AIC', 'BIC']:
            # 选择AIC/BIC最小的
            best_n = min(self.results.keys(), key=lambda k: self.results[k][criterion.lower()])
        else:
            raise ValueError("criterion必须是'AIC', 'BIC'或'likelihood'")
        
        return best_n, self.models[best_n]
