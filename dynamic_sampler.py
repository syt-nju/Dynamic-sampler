import torch
import numpy as np
from torch.utils.data import Sampler
from typing import Iterator, List, Tuple, Optional, Union


class DynamicSampler(Sampler):
    """
    动态概率采样器，维护与数据集对应的概率值，支持动态更新并按概率采样
    使用chunk-based迭代，权重更新后立即在下次chunk采样中生效
    """
    
    def __init__(self, 
                 data_source, 
                 num_samples: Optional[int] = None,
                 initial_weights: Optional[Union[List, np.ndarray, torch.Tensor]] = None,
                 default_weight: float = 1e6,
                 momentum_k: float = 0.6,
                 chunk_size: int = 64,
                 max_sample_threshold: int = 20,
                 penalty_factor: float = 0.1):
        """
        初始化动态采样器
        
        Args:
            data_source: 数据源，需要有 __len__ 方法
            num_samples: 每次采样的样本数量，默认为数据源长度
            initial_weights: 初始权重，如果为None则使用default_weight作为初始值
            default_weight: 当initial_weights为None时使用的默认权重值
            momentum_k: 动量更新系数，new_value_store = k * new_value + (1-k) * old_value
            chunk_size: 每次采样的chunk大小，用于确保权重更新能及时生效
            max_sample_threshold: 最大采样次数阈值，超过此值的样本更新权重时会受到惩罚
            penalty_factor: 惩罚因子，用于降低超过阈值样本的权重更新
        """
        super().__init__(data_source)
        self.data_source = data_source
        self.num_samples = num_samples if num_samples is not None else len(data_source)
        self.default_weight = default_weight
        self.momentum_k = momentum_k
        self.chunk_size = chunk_size
        self.max_sample_threshold = max_sample_threshold
        self.penalty_factor = penalty_factor
        
        # 初始化概率权重
        if initial_weights is None:
            self.weights = torch.full((len(data_source),), default_weight, dtype=torch.float)
        else:
            self.weights = torch.tensor(initial_weights, dtype=torch.float)
            
        if len(self.weights) != len(data_source):
            raise ValueError(f"权重数量 ({len(self.weights)}) 与数据源长度 ({len(data_source)}) 不匹配")
        
        # 初始化采样次数追踪
        self.sample_counts = torch.zeros(len(data_source), dtype=torch.long)
        
        # 用于跟踪当前采样进度
        self._current_samples_yielded = 0
    
    def _single_update(self, idx: int, value: float) -> None:
        """
        更新单个索引的权重值，使用动量式更新
        注意：输入的idx从1开始，内部会转换为从0开始的索引
        
        Args:
            idx: 要更新的索引（从1开始）
            value: 新的权重值
        """
        
        if not (0 <= idx < len(self.weights)):
            raise IndexError(f"索引 {idx} 超出范围 [0, {len(self.weights)})")
        
        old_value = self.weights[idx].item()
        current_sample_count = self.sample_counts[idx].item()
        
        # 检查是否超过采样次数阈值，应用惩罚
        if current_sample_count > self.max_sample_threshold:
            penalty_multiplier = self.penalty_factor ** (current_sample_count - self.max_sample_threshold)
            value = value * penalty_multiplier
            print(f"[DynamicSampler] idx={idx}: 采样次数{current_sample_count}超过阈值{self.max_sample_threshold}，应用惩罚 {penalty_multiplier:.6f}")
        
        # 修正初次更新判断：权重接近或大于默认值都视为初次更新
        # 这样可以避免受到权重平滑的影响
        if old_value >= self.default_weight - 1e-3:  # 考虑浮点数精度，使用较小的容差
            new_value_store = value
            print(f"[DynamicSampler] idx={idx}: 初次更新 {old_value:.6f} -> {new_value_store:.6f} (采样次数:{current_sample_count})")
        else:
            # 动量式更新: new_value_store = k * new_value + (1-k) * old_value
            new_value_store = self.momentum_k * value + (1 - self.momentum_k) * old_value
            print(f"[DynamicSampler] idx={idx}: 动量更新 {old_value:.6f} -> {new_value_store:.6f} (new_val={value:.6f}, k={self.momentum_k}, 采样次数:{current_sample_count})")
        
        self.weights[idx] = max(new_value_store, 1e-8)  # 确保权重非负且非零

    def batch_update(self, updates: List[Tuple[int, float]]) -> None:
        """
        批量更新权重值，自动去重
        
        Args:
            updates: (索引, 权重值) 对的列表
        """
        # 使用字典去重，保留相同索引的最后一个值
        unique_updates = {}
        duplicate_count = 0
        
        for idx, value in updates:
            if idx in unique_updates:
                duplicate_count += 1
                print(f"[DynamicSampler] 发现重复索引 {idx}: {unique_updates[idx]:.6f} -> {value:.6f}")
            unique_updates[idx] = value
        
        print(f"[DynamicSampler] 批量更新: 原始{len(updates)}个更新，去重后{len(unique_updates)}个更新 (去重{duplicate_count}个)")
        
        weight_before = self.weights.clone()
        
        # 只对去重后的索引进行更新
        # 统计惩罚情况
        penalized_count = 0
        for idx, value in unique_updates.items():
            idx_internal = idx - 1
            if 0 <= idx_internal < len(self.sample_counts):
                if self.sample_counts[idx_internal].item() > self.max_sample_threshold:
                    penalized_count += 1
            self._single_update(idx, value)
            
        # 打印权重统计信息
        weight_after = self.weights.clone()
        weight_changed = torch.sum(torch.abs(weight_after - weight_before) > 1e-8).item()
        print(f"[DynamicSampler] 权重统计: {weight_changed}/{len(self.weights)} 个权重发生变化, {penalized_count} 个受到采样次数惩罚")
        print(f"[DynamicSampler] 当前权重范围: [{self.weights.min().item():.6f}, {self.weights.max().item():.6f}]")

    def get_weights(self) -> torch.Tensor:
        """
        获取当前的权重数组
        
        Returns:
            当前权重的副本
        """
        return self.weights.clone()
    
    def get_probabilities(self) -> torch.Tensor:
        """
        获取归一化后的概率分布（临时计算）
        
        Returns:
            归一化的概率分布
        """
        return self.weights / self.weights.sum()
    
    def __iter__(self) -> Iterator[int]:
        """
        返回按概率采样的索引迭代器，使用chunk-based采样确保权重更新及时生效
        """
        print(f"[DynamicSampler] 开始采样，目标数量: {self.num_samples}, chunk大小: {self.chunk_size}")
        
        # 定期权重平滑机制：防止低权重样本永远无法被采样
        # 创建掩码，屏蔽掉初始值以及比初始值大的权重
        valid_mask = self.weights < self.default_weight
        
        if valid_mask.any():
            # 只考虑真正被更新过的权重（小于默认值的权重）
            valid_weights = self.weights[valid_mask]
            weight_max = valid_weights.max().item()
            weight_min = valid_weights.min().item()
            num_valid_samples = valid_mask.sum().item()
            
            # 计算平滑增量：(weight_max - weight_min) / sqrt(num_valid_samples)
            smooth_increment = (weight_max - weight_min) / (num_valid_samples ** 0.5) if num_valid_samples > 0 else 0.0
            
            print(f"[DynamicSampler] 权重平滑: 有效权重数量={num_valid_samples}, "
                  f"有效范围[{weight_min:.6f}, {weight_max:.6f}], 增量={smooth_increment:.6f}")
        else:
            # 如果没有被更新过的权重，不进行平滑
            smooth_increment = 0.0
            print(f"[DynamicSampler] 权重平滑: 无有效权重，跳过平滑")
        
        # 对所有权重进行平滑更新
        old_weight_range = f"[{self.weights.min().item():.6f}, {self.weights.max().item():.6f}]"
        self.weights = self.weights + smooth_increment
        new_weight_range = f"[{self.weights.min().item():.6f}, {self.weights.max().item():.6f}]"
        
        print(f"[DynamicSampler] 权重平滑完成: {old_weight_range} -> {new_weight_range}")
        
        samples_yielded = 0
        
        while samples_yielded < self.num_samples:
            # 计算当前chunk的大小
            remaining_samples = self.num_samples - samples_yielded
            current_chunk_size = min(self.chunk_size, remaining_samples)
            
            # 临时计算概率分布
            probabilities = self.get_probabilities()
            
            # 使用临时计算的概率分布进行采样
            indices = torch.multinomial(probabilities, current_chunk_size, replacement=False) #同chunk 之内不重复
            
            # 更新采样次数
            for idx in indices:
                self.sample_counts[idx] += 1
            
            #chunk 数目统计
            print(f"[DynamicSampler] 当前chunk大小: {current_chunk_size}")
            # 打印采样结果
            print(f"[DynamicSampler] 当前采样结果: {indices.tolist()}")
            # 逐个yield采样结果
            for idx in indices.tolist():
                yield idx
                samples_yielded += 1
    
    def __len__(self) -> int:
        """
        返回每次采样的样本数量
        """
        return self.num_samples
    
    def get_sample_counts(self) -> torch.Tensor:
        """
        获取当前的采样次数数组
        
        Returns:
            当前采样次数的副本
        """
        return self.sample_counts.clone()
    
    def get_sample_statistics(self) -> dict:
        """
        获取采样统计信息
        
        Returns:
            包含采样统计信息的字典
        """
        counts = self.sample_counts
        over_threshold_count = torch.sum(counts > self.max_sample_threshold).item()
        
        return {
            'total_samples': len(counts),
            'max_sample_count': counts.max().item(),
            'min_sample_count': counts.min().item(),
            'mean_sample_count': counts.float().mean().item(),
            'over_threshold_count': over_threshold_count,
            'threshold': self.max_sample_threshold,
            'penalty_factor': self.penalty_factor
        }
    
    def reset_weights(self, weights: Optional[Union[List, np.ndarray, torch.Tensor]] = None, default_weight: float = 1e6) -> None:
        """
        重置权重为指定值或默认大值
        
        Args:
            weights: 新的权重，如果为None则重置为default_weight
            default_weight: 当weights为None时使用的默认权重值
        """
        if weights is None:
            self.weights = torch.full((len(self.data_source),), default_weight, dtype=torch.float)
        else:
            new_weights = torch.tensor(weights, dtype=torch.float)
            if len(new_weights) != len(self.data_source):
                raise ValueError(f"权重数量 ({len(new_weights)}) 与数据源长度 ({len(self.data_source)}) 不匹配")
            self.weights = new_weights
        
        # 同时重置采样次数
        self.sample_counts = torch.zeros(len(self.data_source), dtype=torch.long)
        
        print(f"[DynamicSampler] 权重和采样次数已重置")
