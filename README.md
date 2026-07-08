# BoD--RR OECD Better Life Index Pipeline

## 一键运行

```bash
pip install -r requirements.txt
python bod_rr_bli_pipeline.py --run-all
```

如果自动下载失败，请手动下载 OECD/KAPSARC Better Life Index CSV，然后运行：

```bash
python bod_rr_bli_pipeline.py --run-all --input-csv path/to/your_bli.csv
```

测试代码结构：

```bash
python bod_rr_bli_pipeline.py --run-all --demo
```

## 主要输出

- `data/processed/processed_bli_matrix.csv`：候选方案 × 准则矩阵
- `outputs/weight_set/cdm_weight_set_definition.csv`：中央决策者不确定偏好集合
- `outputs/absolute_advantage/absolute_advantage_results.csv`：候选者绝对优势
- `outputs/relative_advantage/pairwise_relative_advantage_results.csv`：单一竞争方案相对优势
- `outputs/relative_advantage/limited_bod_relative_advantage_results.csv`：多竞争方案 BoD 乐观优势
- `outputs/relative_robustness/relative_robust_results.csv`：RR 保守鲁棒结果
- `outputs/frontier_layers/frontier_layer_results.csv`：优势--鲁棒前沿分层
- `outputs/figures/`：主图
- `outputs/sensitivity/`：权重预算半径敏感性分析
- `outputs/comparison/`：对比分析
