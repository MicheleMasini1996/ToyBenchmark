# LLM Tool-Calling Benchmark

A local benchmark comparing **Qwen 2.5 Coder 7B**, **Llama 3.1 Storm 8B** and **Llama 3.1 8B Instruct** on their ability to use tools via MCP (Model Context Protocol).

## 📊 What This Benchmark Tests

This benchmark evaluates how well local LLMs can:
1. **Understand** when a tool call is needed
2. **Generate** correct tool call syntax with proper arguments
3. **Process** tool results and provide accurate final answers

### Tools Provided
- `calculate_power(base, exponent)`: Calculates the power of a number
- `reverse_string(text)`: Reverses a string

### Test Problems

The benchmark includes **8 test problems** across different categories:

| Category | Examples |
|----------|----------|
| **Power Calculations** | Compute `1.8^8.9`, `5.1^3.4`, `3.1^4.5` with rounding to 3 decimals |
| **String Reversal** | Reverse phrases like `"hello my dear friend Gianluca"` |
| **Combined Tasks** | Calculate power, then reverse the spelled-out result |
| **Word Problems** | Exponential growth scenarios (trees reproducing, bacteria dividing) requiring the model to extract numeric values from natural language |

### Test Matrix
| Model | Quantizations | Temperature | Iterations |
|-------|---------------|-------------|------------|
| Qwen 2.5 Coder 7B | Q4_K_M, Q8_0 | 0.0, 0.2 | 30 each |
| Llama 3.1 Storm 8B | Q4_K_M, Q8_0 | 0.0, 0.2 | 30 each |
| Llama 3.1 8B Instruct | Q4_K_M, Q8_0 | 0.0, 0.2 | 30 each |

**Total:** 12 configurations × 30 iterations × 8 test cases = **2880 tests**

---

## 📁 Project Structure

```
Bench/
├── pyproject.toml      # UV project configuration & dependencies
├── download_models.py  # Script to download GGUF models from HuggingFace
├── mcp_server.py       # MCP tool server with test tools
├── engine.py           # Core benchmark engine (AgentTester class)
├── benchmark.ipynb     # Interactive Jupyter notebook to run benchmarks
├── models/             # Downloaded GGUF models (created after download)
│   ├── Qwen2.5-Coder-7B-Instruct-q4_k_m.gguf
│   ├── Qwen2.5-Coder-7B-Instruct-q8_0.gguf
│   ├── Llama-3.1-Storm-8B-q4_k_m.gguf
│   └── Llama-3.1-Storm-8B-q8_0.gguf
└── README.md           # This file
```

### File Descriptions

| File | Description |
|------|-------------|
| `pyproject.toml` | Defines project dependencies managed by [uv](https://docs.astral.sh/uv/) |
| `download_models.py` | Downloads 6 GGUF model files (~40GB total) from HuggingFace |
| `mcp_server.py` | Standalone MCP server providing `calculate_power` and `reverse_string` tools |
| `engine.py` | Contains `AgentTester` class that loads models and runs agentic tool-calling loops |
| `benchmark.ipynb` | Jupyter notebook for running benchmarks and visualizing results |

---

## 🛠️ Prerequisites

- **Python 3.10+**
- **[uv](https://docs.astral.sh/uv/)** - Fast Python package manager
- **~45GB disk space** for model files
- **Apple Silicon Mac** (M1/M2/M3/M4) or CUDA-capable GPU recommended

### Install uv (if not already installed)

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with Homebrew
brew install uv
```

---

## 🚀 Quick Start

### 1. Clone/Navigate to the Repository

```bash
cd /path/to/Benchmark
```

### 2. Install Dependencies

```bash
uv sync
```

This creates a virtual environment and installs all required packages:
- `llama-cpp-python` - LLM inference with Metal/CUDA support
- `mcp` - Model Context Protocol client/server
- `huggingface_hub` - Model downloading
- `pandas`, `matplotlib`, `seaborn` - Data analysis & visualization
- `jupyter` - Interactive notebook

### 3. Download Models

```bash
uv run python download_models.py
```

This downloads 6 GGUF files (~45GB total):
- Qwen2.5-Coder-7B-Instruct (Q4_K_M & Q8_0)
- Llama-3.1-Storm-8B (Q4_K_M & Q8_0)
- Llama-3.1-8B-Instruct (Q4_K_M & Q8_0)

### 4. Run the Benchmark

In the notebook:
1. **Run all cells** or execute step-by-step
2. View results
3. Find saved outputs:
   - `benchmark_results.csv` - Detailed results
   - `benchmark_summary.csv` - Aggregated statistics

---

## ⚙️ Configuration

You can modify the benchmark parameters in `benchmark.ipynb`:

```python
# Number of test iterations per configuration
ITERATIONS = 30  # Reduce for faster testing

# Models to benchmark
MODELS = [
    "Qwen2.5-Coder-7B-Instruct",
    "Llama-3.1-Storm-8B",
    "Llama-3.1-8B-Instruct",
]

# Quantization levels
QUANTIZATIONS = [
    "q4_k_m",  # Smaller, faster
    "q8_0",    # Larger, more accurate
]

TEMPERATURES = [
    0.0,
    0.2,
]
```

---

## 📈 Understanding Results

### Success Criteria

A test is only considered **successful** if ALL of the following conditions are met:

| Criteria | Description |
|----------|-------------|
| ✅ **Correct Answer** | Model output contains `<answer>` tags with the exact expected value |
| ✅ **Max 2 Tool Calls** | At most 2 tool calls (no hallucinated or repeated calls) |

#### Why Strict Criteria?

These criteria test for **ideal agentic behavior**:

1. **Max 2 Tool Calls** → Model correctly identifies which tool to use and calls it at most twice
2. **Answer Tags** → Model follows the output format instructions precisely

#### Failure Examples

| Scenario | Success |
|----------|---------|
| Correct answer, 1 tool call | ✅ Pass |
| Correct answer, 3 tool calls | ❌ Fail |
| Correct answer but no `<answer>` tags | ❌ Fail |
| Wrong answer, 1 tool call | ❌ Fail |

### Metrics

| Metric | Description |
|--------|-------------|
| Success Rate % | Tests meeting ALL strict criteria / Total tests |
| Avg Tool Calls | Average number of tool invocations per test |
| Output | The model's final response text |

---

## 📄 License

This project is for educational and research purposes.
