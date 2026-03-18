# API 参考文档

## 概述

matmul_ops 库提供了自定义矩阵乘法算子的核心功能，包括前向传播、反向传播、算子注册和输入验证。

## 核心模块

### matmul_ops.MatMul

自定义矩阵乘法算子，继承自 `torch.autograd.Function`，支持自动求导。

```python
from matmul_ops import MatMul
```

#### MatMul.apply(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor

执行矩阵乘法运算 A @ B。

**参数说明：**

- `A` (torch.Tensor)：第一个矩阵，形状为 (m, n)，数据类型为 float32 或 float64
- `B` (torch.Tensor)：第二个矩阵，形状为 (n, k)，数据类型为 float32 或 float64

**返回结果：**

- torch.Tensor：运算结果，形状为 (m, k)

**异常抛出：**

- ValueError：当矩阵维度不兼容时抛出
- TypeError：当张量数据类型不是 float32 或 float64 时抛出

**使用示例：**

```python
import torch
from matmul_ops import MatMul

A = torch.randn(3, 4, dtype=torch.float32, requires_grad=True)
B = torch.randn(4, 5, dtype=torch.float32, requires_grad=True)

result = MatMul.apply(A, B)
# result.shape == (3, 5)
```

#### MatMul.backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]

反向传播梯度计算。对于矩阵乘法 C = A @ B，梯度计算公式为：

- ∂C/∂A = grad_output @ B^T
- ∂C/∂B = A^T @ grad_output

**参数说明：**

- `ctx`：上下文对象，包含 forward 中保存的张量
- `grad_output` (torch.Tensor)：来自上游的梯度

**返回结果：**

- tuple[torch.Tensor, torch.Tensor]：分别对应 A 和 B 的梯度

---

## 注册表函数

### register_op(name: str, op_class) -> None

向全局注册表注册算子。

**参数说明：**

- `name` (str)：算子名称，用于后续获取
- `op_class`：算子类

**使用示例：**

```python
from matmul_ops import register_op, MatMul

register_op("matmul", MatMul)
```

### get_op(name: str)

从全局注册表获取算子。

**参数说明：**

- `name` (str)：算子名称

**返回结果：**

- 注册的算子类

**异常抛出：**

- KeyError：当算子不存在时抛出

**使用示例：**

```python
from matmul_ops import get_op

MatMul = get_op("matmul")
result = MatMul.apply(A, B)
```

---

## 注册表类

### OperatorRegistry

算子注册表类，提供算子注册、获取和列表功能。

```python
from matmul_ops import OperatorRegistry
```

#### OperatorRegistry.__init__() -> None

初始化空注册表。

#### OperatorRegistry.register(name: str, op_class) -> None

注册算子到当前注册表实例。

**参数说明：**

- `name` (str)：算子名称
- `op_class`：算子类

**异常抛出：**

- ValueError：当算子已存在时抛出

#### OperatorRegistry.get(name: str)

从当前注册表实例获取算子。

**参数说明：**

- `name` (str)：算子名称

**返回结果：**

- 注册的算子类

**异常抛出：**

- KeyError：当算子不存在时抛出

#### OperatorRegistry.list_operators() -> list[str]

列出所有已注册的算子名称。

**返回结果：**

- list[str]：算子名称列表

**使用示例：**

```python
from matmul_ops import OperatorRegistry

registry = OperatorRegistry()
print(registry.list_operators())  # ['matmul']
```

---

## 验证函数

### validate_matrix_dimensions(A: torch.Tensor, B: torch.Tensor) -> None

验证矩阵维度是否满足乘法条件。

**参数说明：**

- `A` (torch.Tensor)：第一个矩阵
- `B` (torch.Tensor)：第二个矩阵

**异常抛出：**

- ValueError：当维度不兼容或不是二维张量时抛出

**验证规则：**

1. A 和 B 必须都是二维张量
2. A 的列数必须等于 B 的行数

### validate_tensor_type(tensor: torch.Tensor, allowed_dtypes: Optional[tuple] = None) -> None

验证张量数据类型。

**参数说明：**

- `tensor` (torch.Tensor)：待验证的张量
- `allowed_dtypes` (Optional[tuple])：允许的数据类型元组，默认为 (torch.float32, torch.float64)

**异常抛出：**

- TypeError：当数据类型不在允许范围内时抛出

---

## FastAPI 接口

### POST /matmul

矩阵乘法 API 端点。

**请求体：**

```json
{
  "A": [[1, 2], [3, 4]],
  "B": [[5, 6], [7, 8]]
}
```

**响应结果：**

```json
{
  "result": [[19.0, 22.0], [43.0, 50.0]]
}
```

**cURL 示例：**

```bash
curl -X POST http://localhost:8000/matmul \
  -H "Content-Type: application/json" \
  -d '{"A": [[1, 2], [3, 4]], "B": [[5, 6], [7, 8]]}'
```

### GET /

获取 API 信息。

**响应结果：**

```json
{
  "message": "MatMul API",
  "docs": "/docs"
}
```

---

## 错误响应格式

所有 API 错误返回统一的 JSON 格式：

```json
{
  "detail": "错误详情描述"
}
```

### 常见错误类型

- **400 Bad Request**：输入参数验证失败
- **422 Unprocessable Entity**：请求体格式错误
- **500 Internal Server Error**：服务器内部错误