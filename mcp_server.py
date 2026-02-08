#!/usr/bin/env python3
"""
MCP Tool Server for LLM Benchmarking.
Provides simple tools for testing LLM tool-calling capabilities.
"""

from mcp.server.fastmcp import FastMCP

# Create the MCP server
mcp = FastMCP("Benchmark Tools")


@mcp.tool()
def calculate_power(base: float, exponent: float) -> float:
    """
    Calculate the power of a number.
    
    Args:
        base: The base number
        exponent: The exponent to raise the base to
        
    Returns:
        The result of base raised to the power of exponent
    """
    return base ** exponent


@mcp.tool()
def reverse_string(text: str) -> str:
    """
    Reverse a string.
    
    Args:
        text: The text to reverse
        
    Returns:
        The reversed text
    """
    return text[::-1]


if __name__ == "__main__":
    # Run the server using stdio transport
    mcp.run()
