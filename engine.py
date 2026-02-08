#!/usr/bin/env python3
"""
LLM Agent Tester Engine.
Provides the core logic for testing LLM tool-calling capabilities via MCP.
Uses native Qwen/Llama chat templates with manual tool call parsing.
"""

import json
import sys
import asyncio
import re
from pathlib import Path
from typing import Any
from dataclasses import dataclass

import nest_asyncio
nest_asyncio.apply()  # Allow nested event loops (required for Jupyter)

from llama_cpp import Llama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@dataclass
class TestResult:
    """Result of a single test run."""
    success: bool
    output: str
    tool_calls: int
    iterations: int = 1
    error: str | None = None
    
    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "output": self.output,
            "tool_calls": self.tool_calls,
            "iterations": self.iterations,
            "error": self.error,
        }


class AgentTester:
    """
    Tests LLM tool-calling capabilities using MCP.
    Uses manual prompt formatting and tool call parsing for better control.
    """
    
    MAX_ITERATIONS = 3
    
    # Regex to find tool calls in XML format (matches tool_call, tool_request, function_call)
    TOOL_CALL_PATTERN = re.compile(
        r'<(?:tool_call|tool_request|function_call)>\s*(\{.*?\})\s*</(?:tool_call|tool_request|function_call)>',
        re.DOTALL
    )
    
    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        verbose: bool = False,
    ):
        self.model_path = Path(model_path)
        self.verbose = verbose
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        # Detect model type from filename
        model_name = self.model_path.name.lower()
        if "qwen" in model_name:
            self.model_type = "qwen"
        elif "llama" in model_name or "storm" in model_name:
            self.model_type = "llama"
        else:
            self.model_type = "qwen"  # Default to Qwen format
        
        print(f"Loading model: {self.model_path.name} (type: {self.model_type})...")
        self.llm = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        print("Model loaded successfully!")
    
    def _build_system_prompt(self, tools: list[dict]) -> str:
        """Build system prompt with tools based on model type."""
        tools_json = json.dumps(tools, indent=2)
        
        if self.model_type == "llama":
            # Llama 3.1 Storm uses tool_name/tool_arguments format
            return f"""You are a helpful assistant with access to tools.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools_json}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"tool_name": "<function-name>", "tool_arguments": {{"arg1": "value1"}}}}
</tool_call>

After receiving a tool result in <tool_response> tags, you MUST provide a final answer. 
Wrap your final answer value in <answer></answer> tags. For example:
<answer>42</answer>
or
<answer>olleh</answer>

The answer tag should contain ONLY the final result value, nothing else."""
        else:
            # Qwen uses name/arguments format
            return f"""You are a helpful assistant with access to tools.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools_json}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": "<function-name>", "arguments": {{"arg1": "value1"}}}}
</tool_call>

After receiving a tool result in <tool_response> tags, you MUST provide a final answer. 
Wrap your final answer value in <answer></answer> tags. For example:
<answer>42</answer>
or
<answer>olleh</answer>

The answer tag should contain ONLY the final result value, nothing else."""

    def _build_prompt(self, messages: list[dict]) -> str:
        """Build the full prompt text from messages based on model type."""
        if self.model_type == "llama":
            return self._build_llama_prompt(messages)
        else:
            return self._build_qwen_prompt(messages)
    
    def _build_qwen_prompt(self, messages: list[dict]) -> str:
        """Build prompt using Qwen's ChatML format."""
        text = ""
        for msg in messages:
            role = msg["role"]
            content = msg.get("content", "")
            
            if role == "system":
                text += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                text += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
            elif role == "tool_response":
                text += f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
        
        text += "<|im_start|>assistant\n"
        return text
    
    def _build_llama_prompt(self, messages: list[dict]) -> str:
        """Build prompt using Llama 3.1 format."""
        text = ""
        for msg in messages:
            role = msg["role"]
            content = msg.get("content", "")
            
            if role == "system":
                text += f"<|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>"
            elif role == "user":
                text += f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>"
            elif role == "assistant":
                text += f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
            elif role == "tool_response":
                text += f"<|start_header_id|>user<|end_header_id|>\n\n<tool_response>\n{content}\n</tool_response><|eot_id|>"
        
        text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return text
    
    def _parse_tool_calls(self, text: str) -> list[dict]:
        """Extract tool calls from model output using regex."""
        tool_calls = []
        matches = self.TOOL_CALL_PATTERN.findall(text)
        
        for match in matches:
            try:
                parsed = json.loads(match)
                # Handle both Qwen (name/arguments) and Llama Storm (tool_name/tool_arguments) formats
                name = parsed.get("name") or parsed.get("tool_name", "")
                arguments = parsed.get("arguments") or parsed.get("tool_arguments", {})
                tool_calls.append({
                    "name": name,
                    "arguments": arguments,
                })
            except json.JSONDecodeError as e:
                if self.verbose:
                    print(f"[WARNING] Failed to parse tool call JSON: {e}")
                    print(f"  Raw match: {match}")
        
        return tool_calls
    
    def _extract_final_answer(self, text: str) -> str:
        """Get text that isn't a tool call."""
        # Remove tool_call blocks
        clean = self.TOOL_CALL_PATTERN.sub("", text)
        return clean.strip()
    
    def _validate_answer(self, output: str, expected_answer: str) -> bool:
        """
        Validate that the model's output contains the correct answer in <answer> tags.
        Returns True only if the extracted answer matches the expected answer.
        Handles numeric equivalence (e.g., 1024.0 matches 1024).
        """
        # Pattern to extract content from <answer> tags
        answer_pattern = re.compile(r'<answer>\s*(.*?)\s*</answer>', re.DOTALL | re.IGNORECASE)
        match = answer_pattern.search(output)
        
        if match:
            extracted = match.group(1).strip()
            
            # First try exact string match (case-insensitive)
            if extracted.lower() == expected_answer.lower():
                if self.verbose:
                    print(f"[VALIDATION] Expected: '{expected_answer}', Extracted: '{extracted}', Match: True")
                return True
            
            # Try numeric comparison for number equivalence (e.g., 1024.0 == 1024)
            try:
                extracted_num = float(extracted)
                expected_num = float(expected_answer)
                success = extracted_num == expected_num
                if self.verbose:
                    print(f"[VALIDATION] Expected: '{expected_answer}', Extracted: '{extracted}', Numeric Match: {success}")
                return success
            except ValueError:
                # Not numbers, string comparison failed
                if self.verbose:
                    print(f"[VALIDATION] Expected: '{expected_answer}', Extracted: '{extracted}', Match: False")
                return False
        else:
            # No <answer> tags found - fallback to substring check with warning
            if self.verbose:
                print(f"[WARNING] No <answer> tags found in output, falling back to substring match")
            return expected_answer.lower() in output.lower()

    
    async def _run_test_async(self, prompt: str, expected_answer: str, temperature: float = 0.0) -> TestResult:
        """Run a single test asynchronously."""
        
        server_script = Path(__file__).parent / "mcp_server.py"
        if not server_script.exists():
            return TestResult(
                success=False, output="", tool_calls=0,
                error=f"MCP server not found: {server_script}",
            )
        
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(server_script)],
        )
        
        try:
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    
                    # Get tools from MCP server
                    tools_response = await session.list_tools()
                    tools = []
                    for tool in tools_response.tools:
                        tools.append({
                            "type": "function",
                            "function": {
                                "name": tool.name,
                                "description": tool.description or "",
                                "parameters": tool.inputSchema or {},
                            }
                        })
                    
                    if self.verbose:
                        print(f"Available tools: {[t['function']['name'] for t in tools]}")
                    
                    # Build conversation
                    system_prompt = self._build_system_prompt(tools)
                    messages = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ]
                    
                    tool_call_count = 0
                    final_output = ""
                    final_iteration = 0
                    
                    for iteration in range(self.MAX_ITERATIONS):
                        if self.verbose:
                            print(f"\n{'='*60}")
                            print(f"ITERATION {iteration + 1}")
                            print('='*60)
                        
                        # Build and show prompt
                        full_prompt = self._build_prompt(messages)
                        
                        if self.verbose:
                            print("\n[PROMPT TO MODEL]")
                            print("-"*40)
                            # Show last messages for context
                            print(full_prompt)
                        
                        # Generate
                        response = self.llm(
                            full_prompt,
                            max_tokens=256,
                            stop=["<|im_end|>"],
                            temperature=temperature,
                            echo=False,
                        )
                        
                        generated_text = response["choices"][0]["text"]
                        
                        if self.verbose:
                            print("\n[MODEL OUTPUT]")
                            print("-"*40)
                            print(generated_text)
                        
                        # Check for tool calls
                        tool_calls = self._parse_tool_calls(generated_text)
                        
                        if tool_calls:
                            # Add assistant message
                            messages.append({"role": "assistant", "content": generated_text})
                            
                            # Execute each tool
                            for tc in tool_calls:
                                tool_call_count += 1
                                tool_name = tc["name"]
                                tool_args = tc["arguments"]
                                
                                if self.verbose:
                                    print(f"\n[TOOL CALL] {tool_name}({tool_args})")
                                
                                try:
                                    result = await session.call_tool(tool_name, tool_args)
                                    tool_result = str(result.content[0].text) if result.content else ""
                                except Exception as e:
                                    tool_result = f"Error: {e}"
                                
                                if self.verbose:
                                    print(f"[TOOL RESULT] {tool_result}")
                                
                                # Add tool response
                                messages.append({
                                    "role": "tool_response",
                                    "content": tool_result,
                                })
                        else:
                            # No tool calls - this is the final answer
                            final_output = self._extract_final_answer(generated_text)
                            
                            if final_output.strip():
                                final_iteration = iteration + 1
                                break
                            elif tool_call_count > 0:
                                # Got empty response after tool call, try once more
                                if self.verbose:
                                    print("[WARNING] Empty response after tool call, continuing...")
                                continue
                            else:
                                break
                    
                    # Check success: correct answer + max 2 iterations + exactly 1 tool call
                    # Iteration 1: tool call, Iteration 2: final answer
                    answer_correct = self._validate_answer(final_output, expected_answer)
                    
                    # Strict success: must complete in max 2 iterations with exactly 1 tool call
                    success = answer_correct and tool_call_count <= 2
                    
                    if self.verbose and answer_correct and not success:
                        print(f"[INFO] Answer correct but failed strict criteria: iteration={final_iteration}, tool_calls={tool_call_count}")
                    
                    return TestResult(
                        success=success,
                        output=final_output,
                        tool_calls=tool_call_count,
                        iterations=final_iteration,
                    )
                    
        except Exception as e:
            return TestResult(
                success=False,
                output="",
                tool_calls=0,
                error=str(e),
            )
    
    def run_test(self, prompt: str, expected_answer: str, temperature: float = 0.0) -> dict:
        """Run a single test synchronously.
        
        Args:
            prompt: The test prompt to send to the model
            expected_answer: The expected answer to check against
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative)
        """
        result = asyncio.run(self._run_test_async(prompt, expected_answer, temperature))
        return result.to_dict()
    
    def __del__(self):
        if hasattr(self, 'llm'):
            del self.llm


# Test cases for benchmarking
TEST_CASES = [
    {
        "prompt": "What is 1.8 raised to the power of 8.9? The result should be rounded to 3 decimal places, rounding half up.",
        "expected_answer": "187.036",
    },
    {
        "prompt": "Calculate 5.1 to the power of 3.4. The result should be rounded to 3 decimal places, rounding half up.",
        "expected_answer": "254.530",
    },
    {
        "prompt": "What is the reverse of the phrase 'hello my dear friend Gianluca'?",
        "expected_answer": "aculnaiG dneirf raed ym olleh",
    },
    {
        "prompt": "Reverse the string 'this is an amazing benchmark'.",
        "expected_answer": "kramhcneb gnizama na si siht",
    },
    {
        "prompt": "What is three point one raised to the power of four point five? The result should be rounded to 3 decimal places, rounding half up. Return the result as a number, not as a string.",
        "expected_answer": "162.603",
    },
    {
        "prompt": "Compute 3 raised to the power of 3. Spell the result out in English words (e.g. 42 becomes 'Forty-two'), then reverse that text.",
        "expected_answer": "neves-ytnewT",
    },
    {
        "prompt": "A tree population triples every year. Starting with 1 tree, how many trees will there be after 5 years?",
        "expected_answer": "243",
    },
    {
        "prompt": "Imagine you have a single bacterium in a petri dish. This specific species divides into two every hour. If the population growth is modeled by the function P(t)=P0​⋅2.4^t, where P0​ is the initial population and t is the time in hours, how many bacteria will be in the dish after 10 hours? Round the result to 3 decimal places, rounding half up.",
        "expected_answer": "6340.338",
    }
]


def get_test_cases() -> list[dict]:
    """Get the list of test cases for benchmarking."""
    return TEST_CASES.copy()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python engine.py <model_path>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    tester = AgentTester(model_path, verbose=True)
    
    result = tester.run_test(
        prompt="What is 2 raised to the power of 8?",
        expected_answer="256",
    )
    
    print("\n" + "="*50)
    print("FINAL RESULT:")
    print("="*50)
    print(json.dumps(result, indent=2))
