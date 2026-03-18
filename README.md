# matmul_ops

A PyTorch custom matrix multiplication operator library for learning purposes.

## 功能特性

- 基于 `torch.autograd.Function` 实现自定义算子
- 支持前向传播和反向传播（自动求导）
- 算子注册表模式，便于扩展
- 输入验证（维度检查、类型检查）
- FastAPI HTTP API 支持
- 完整的单元测试覆盖

## 安装

### 本地安装

```bash
# 基础安装
pip install -e .

# 安装开发依赖
pip install -e ".[dev]"
```

### Docker 安装

```bash
# 构建镜像
docker build -t matmul_ops .

# 运行测试
docker run matmul_ops pytest tests/ -v

# 运行服务
docker run -p 8000:8000 matmul_ops uvicorn matmul_ops.api.main:app --host 0.0.0.0 --port 8000
```

## 快速开始

### 基本用法

```python
import torch
from matmul_ops import MatMul

# 创建输入矩阵 (float32)
A = torch.randn(3, 4, dtype=torch.float32, requires_grad=True)
B = torch.randn(4, 5, dtype=torch.float32, requires_grad=True)

# 矩阵乘法
result = MatMul.apply(A, B)

print(f"Result shape: {result.shape}")  # torch.Size([3, 5])

# 反向传播计算梯度
loss = result.sum()
loss.backward()

print(f"A.grad shape: {A.grad.shape}")  # torch.Size([3, 4])
print(f"B.grad shape: {B.grad.shape}")  # torch.Size([4, 5])
```

### 使用注册表

```python
import torch
from matmul_ops import get_op

# 通过注册表获取算子
MatMul = get_op("matmul")

A = torch.randn(3, 4, dtype=torch.float32, requires_grad=True)
B = torch.randn(4, 5, dtype=torch.float32, requires_grad=True)

result = MatMul.apply(A, B)

# 查看已注册的算子列表
from matmul_ops import OperatorRegistry
registry = OperatorRegistry()
print(registry.list_operators())  # ['matmul']
```

### FastAPI 服务

#### 启动服务

```bash
uvicorn matmul_ops.api.main:app --reload --host localhost --port 8000
```

#### 调用 API

```bash
# 矩阵乘法
curl -X POST http://localhost:8000/matmul \
  -H "Content-Type: application/json" \
  -d '{"A": [[1, 2], [3, 4]], "B": [[5, 6], [7, 8]]}'

# 返回: {"result": [[19.0, 22.0], [43.0, 50.0]]}

# 查看 API 信息
curl http://localhost:8000/
# 返回: {"message":"MatMul API","docs":"/docs"}
```

访问 `http://localhost:8000/docs` 可查看 Swagger API 文档。

## 运行测试

```bash
# 所有测试
pytest tests/ -v

# 单个文件
pytest tests/test_matmul_op.py

# 单个测试类
pytest tests/test_matmul_op.py::TestMatMul

# 单个测试
pytest tests/test_matmul_op.py::TestMatMul::test_forward_correctness

# 带覆盖率
pytest tests/ --cov=matmul_ops --cov-report=term-missing
```

## 项目结构

```
matmul_ops/
├── src/matmul_ops/           # 源代码
│   ├── ops/
│   │   ├── __init__.py      # 算子模块导出
│   │   ├── base.py          # BaseOp 抽象基类
│   │   ├── matmul.py        # MatMul 算子实现
│   │   └── registry.py      # 算子注册表
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py          # FastAPI 应用
│   │   ├── routes.py        # API 路由
│   │   └── models.py        # Pydantic 模型
│   └── utils/
│       └── validators.py    # 输入验证工具
├── tests/                   # 单元测试
│   ├── test_matmul_op.py
│   ├── test_registry.py
│   ├── test_validators.py
│   ├── test_api_models.py
│   └── test_api_routes.py
├── examples/
│   └── basic_usage.py       # 使用示例
├── docs/
│   ├── api.md               # API 文档
│   └── plans/               # 设计文档
├── pyproject.toml
├── Dockerfile
└── README.md
```

## 核心概念

### 1. torch.autograd.Function

自定义算子需要继承 `torch.autograd.Function` 并实现：

- `forward()`: 前向计算
- `backward()`: 反向传播梯度计算

### 2. 梯度计算原理

对于矩阵乘法 `C = A @ B`：

- `∂C/∂A = grad_output @ B^T`
- `∂C/∂B = A^T @ grad_output`

### 3. ctx.save_for_backward

在 `forward()` 中保存需要用于反向传播的张量，避免重复计算。

### 4. 算子注册表

提供全局算子注册机制，支持动态注册和获取算子。

## 依赖

- `torch>=2.0.0` - PyTorch
- `pytest>=7.0.0` - 测试框架
- `pytest-cov>=4.0.0` - 覆盖率插件
- `fastapi>=0.100.0` - FastAPI
- `uvicorn>=0.23.0` - ASGI 服务器
- `httpx` - HTTP 客户端（测试）

## 许可证

MIT