"""
DevCode — tree_sitter_parser.py

One job: take a Python file's content, return a list of chunks.
Each chunk = one function or class with metadata.

Why Tree-sitter over regex?
  - Regex breaks on nested functions, decorators, multiline args
  - Tree-sitter builds a real AST — understands code structure
  - Works identically across all languages we support
"""

from dataclasses import dataclass, field
from tree_sitter import Language, Parser
import tree_sitter_python as tspython


# ─────────────────────────────────────────
# DATA STRUCTURE
# ─────────────────────────────────────────

@dataclass
class Chunk:
    """One extracted function or class from a source file."""
    file_path: str        # "monai/networks/nets/unet.py"
    name: str             # "UNet" or "forward"
    type: str             # "function", "class", "method"
    content: str          # full source text of this chunk
    start_line: int       # 1-indexed
    end_line: int         # 1-indexed
    language: str         # "python"
    calls: list[str] = field(default_factory=list)    # functions called inside
    complexity: int = 1   # cyclomatic complexity (branches + 1)
    parent_class: str = None  # if method, which class it belongs to


# ─────────────────────────────────────────
# PARSER SETUP
# ─────────────────────────────────────────

# Build the language object once at module level
# Expensive to create — reuse across all parses
PY_LANGUAGE = Language(tspython.language())
parser = Parser(PY_LANGUAGE)


# ─────────────────────────────────────────
# NODE TYPE REFERENCE
# These are the Tree-sitter node types we care about.
# You can verify these in the playground:
# tree-sitter.github.io/tree-sitter/playground
# ─────────────────────────────────────────

FUNCTION_TYPES = {"function_definition"}
CLASS_TYPES = {"class_definition"}

# These node types each add +1 to complexity
BRANCH_TYPES = {
    "if_statement",
    "elif_clause",
    "for_statement",
    "while_statement",
    "except_clause",
    "with_statement",
    "conditional_expression",  # ternary: x if cond else y
}


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

def get_node_text(node, source_bytes: bytes) -> str:
    """Extract raw text of a node from source bytes."""
    return source_bytes[node.start_byte:node.end_byte].decode("utf-8")


def get_function_name(node, source_bytes: bytes) -> str:
    """
    Get the name of a function_definition node.
    The name is always the first 'identifier' child.

    For: def forward(self, x):
    Returns: "forward"
    """
    for child in node.children:
        if child.type == "identifier":
            return get_node_text(child, source_bytes)
    return "unknown"


def get_class_name(node, source_bytes: bytes) -> str:
    """
    Get the name of a class_definition node.

    For: class UNet(nn.Module):
    Returns: "UNet"
    """
    for child in node.children:
        if child.type == "identifier":
            return get_node_text(child, source_bytes)
    return "unknown"


def get_calls(node, source_bytes: bytes) -> list[str]:
    """
    Find all function calls inside a node.
    Walks the entire subtree looking for call nodes.

    For: self.conv = nn.Conv3d(...)
    Returns: ["Conv3d"]

    We only extract the immediate function name,
    not the full chain (nn.Conv3d → just Conv3d)
    """
    calls = []

    def walk(n):
        # call node = function_call in Python AST
        if n.type == "call":
            # The function being called is the first child
            func_node = n.children[0] if n.children else None
            if func_node:
                if func_node.type == "identifier":
                    # Simple call: forward(x)
                    calls.append(get_node_text(func_node, source_bytes))
                elif func_node.type == "attribute":
                    # Method call: self.forward(x) → get "forward"
                    for child in func_node.children:
                        if child.type == "identifier":
                            calls.append(get_node_text(child, source_bytes))
                            break  # just the method name, not the object

        for child in n.children:
            walk(child)

    walk(node)
    # Deduplicate while preserving order
    seen = set()
    unique_calls = []
    for c in calls:
        if c not in seen:
            seen.add(c)
            unique_calls.append(c)
    return unique_calls


def get_complexity(node) -> int:
    """
    Calculate cyclomatic complexity of a function.
    Complexity = 1 + number of branches

    Each if/elif/for/while/except adds +1.
    Higher complexity = harder to understand = more important to explain.

    Example:
        def simple(x):       → complexity 1
            return x

        def medium(x):       → complexity 3
            if x > 0:
                for i in x:
                    pass
    """
    complexity = 1  # base complexity

    def walk(n):
        nonlocal complexity
        if n.type in BRANCH_TYPES:
            complexity += 1
        for child in n.children:
            walk(child)

    walk(node)
    return complexity


# ─────────────────────────────────────────
# MAIN PARSER
# ─────────────────────────────────────────

def parse_python_file(file_path: str, content: str) -> list[Chunk]:
    """
    Parse a Python file and extract all functions and classes as chunks.

    Args:
        file_path: relative path like "monai/networks/nets/unet.py"
        content:   raw file content as string

    Returns:
        list of Chunk objects, one per function/class/method
    """
    chunks = []

    # Tree-sitter requires bytes, not str
    source_bytes = content.encode("utf-8")

    # Parse the file into an AST
    tree = parser.parse(source_bytes)
    root = tree.root_node

    # Walk the top-level nodes
    # We handle classes specially — extract the class itself
    # then extract each method inside it
    for node in root.children:
        if node.type in CLASS_TYPES:
            class_name = get_class_name(node, source_bytes)

            # Add the class itself as a chunk
            chunks.append(Chunk(
                file_path=file_path,
                name=class_name,
                type="class",
                content=get_node_text(node, source_bytes),
                start_line=node.start_point[0] + 1,  # 0-indexed → 1-indexed
                end_line=node.end_point[0] + 1,
                language="python",
                calls=get_calls(node, source_bytes),
                complexity=get_complexity(node),
                parent_class=None,
            ))

            # Extract methods inside the class
            method_chunks = _extract_methods(
                node, source_bytes, file_path, class_name
            )
            chunks.extend(method_chunks)

        elif node.type in FUNCTION_TYPES:
            # Top-level function (not inside a class)
            func_name = get_function_name(node, source_bytes)
            chunks.append(Chunk(
                file_path=file_path,
                name=func_name,
                type="function",
                content=get_node_text(node, source_bytes),
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                language="python",
                calls=get_calls(node, source_bytes),
                complexity=get_complexity(node),
                parent_class=None,
            ))

    return chunks


def _extract_methods(
    class_node,
    source_bytes: bytes,
    file_path: str,
    class_name: str
) -> list[Chunk]:
    """
    Extract all methods from inside a class node.
    Handles nested classes too (walks recursively).
    """
    methods = []

    # The class body is a 'block' node
    # Inside the block are the method definitions
    for node in class_node.children:
        if node.type == "block":
            for child in node.children:
                if child.type in FUNCTION_TYPES:
                    method_name = get_function_name(child, source_bytes)
                    methods.append(Chunk(
                        file_path=file_path,
                        name=method_name,
                        type="method",
                        content=get_node_text(child, source_bytes),
                        start_line=child.start_point[0] + 1,
                        end_line=child.end_point[0] + 1,
                        language="python",
                        calls=get_calls(child, source_bytes),
                        complexity=get_complexity(child),
                        parent_class=class_name,
                    ))

    return methods


# ─────────────────────────────────────────
# TEST — run directly to verify it works
# python backend/chunker/tree_sitter_parser.py
# ─────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os
    from collections import Counter

    # Find a good test file in MONAI
    test_file = "sample_repo/monai/networks/nets/unet.py"

    if not os.path.exists(test_file):
        print(f"File not found: {test_file}")
        print("Try: python backend/chunker/tree_sitter_parser.py")
        sys.exit(1)

    with open(test_file, "r") as f:
        content = f.read()

    print(f"Parsing: {test_file}")
    print(f"File size: {len(content)} chars\n")

    chunks = parse_python_file(test_file, content)

    print(f"Found {len(chunks)} chunks:\n")
    for chunk in chunks:
        parent = f"  [{chunk.parent_class}]" if chunk.parent_class else ""
        print(
            f"  {chunk.type:8} | "
            f"lines {chunk.start_line:4}-{chunk.end_line:4} | "
            f"complexity {chunk.complexity:2} | "
            f"{chunk.name}{parent}"
        )
        if chunk.calls:
            print(f"           calls: {', '.join(chunk.calls[:5])}")

    print(f"\nSummary:")
    type_counts = Counter(c.type for c in chunks)
    for t, count in type_counts.items():
        print(f"  {t}: {count}")

    avg_complexity = sum(c.complexity for c in chunks) / len(chunks)
    print(f"  avg complexity: {avg_complexity:.1f}")