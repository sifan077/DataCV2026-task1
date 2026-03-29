# The 5th DataCV Challenge Task 1

## 准备工作

### 1. 安装依赖
```bash
pip install openai
```

### 2. 设置环境变量
```bash
# Windows
set OPENAI_API_KEY=your_api_key_here
set OPENAI_BASE_URL=xxx/v1
set OPENAI_MODEL=gpt-5.2
```

或者创建 `.env` 文件（如果支持）。

### 3. 准备数据
- `test.csv` - 包含 index, image_path, prompt 的测试数据
- `test/` 目录 - 存放所有图像文件（如 0.png, 1.png 等）

## 使用方法

### 基本运行
```bash
python main.py
```

### 指定输入输出
```bash
python main.py --input test.csv --output submission.csv
```

### 常用参数
- `--smoke` - 运行测试模式（仅处理前3行）
- `--resume` - 从已有结果恢复执行
- `--start N` - 从第N行开始处理
- `--limit N` - 最多处理N行
- `--workers N` - 并发数（默认8）
- `--temperature 0.0` - 温度参数
- `--fail-on-error` - 遇到错误即停止

### 示例
```bash
# 快速测试
python main.py --smoke

# 从第100行开始处理50行
python main.py --start 100 --limit 50

# 断点续传
python main.py --resume

# 调整并发数
python main.py --workers 4
```

## 输出结果

程序会生成 `submission.csv` 文件，包含：
- `index` - 问题索引
- `answer` - 答案（0或1）

