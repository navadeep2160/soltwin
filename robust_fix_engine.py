#!/usr/bin/env python3
"""
Robust Engine Fix - Handles any code formatting
Replaces the Empty slot tracking block regardless of exact spacing
"""

import re
import sys

with open('src/l1/engine.py', 'r') as f:
    content = f.read()

# Check if pandas import exists
if 'import pandas as pd' not in content:
    content = 'import pandas as pd  # v1.3.3 FIX for NaN handling\n' + content
    print("✅ Added pandas import")

# Pattern to find the problematic block using regex
# This handles any indentation, spacing, or line breaks
old_pattern = r'''
    # Empty slot tracking.*?

    is_empty = l0\.blockhash is None or l0\.blockhash == ""

    self\._empty_window\.append\(1 if is_empty else 0\)



    if l0\.block_known or l0\.blockhash is None:

        is_empty = l0\.blockhash is None or l0\.blockhash == ""

        self\._empty_window\.append\(1 if is_empty else 0\)

        consecutive_empty = self\._compute_consecutive_empty\(is_empty\)

    else:

        # Collector gap.*?

        is_empty = l0\.is_empty

        consecutive_empty = getattr\(self, '_consecutive_empty_count', 0\)
'''

new_block = '''    # Empty slot tracking — THREE-STATE (protocol-faithful)
    # v1.3.3 FIX: Handle NaN blockhash, fix double-append, reset counter
    if l0.block_known or l0.blockhash is None or l0.blockhash == "" or pd.isna(l0.blockhash):
        is_empty = l0.blockhash is None or l0.blockhash == "" or pd.isna(l0.blockhash)
        self._empty_window.append(1 if is_empty else 0)
        consecutive_empty = self._compute_consecutive_empty(is_empty)
    else:
        # Collector gap — preserve state, but still update counter
        is_empty = l0.is_empty
        consecutive_empty = self._compute_consecutive_empty(is_empty)'''

match = re.search(old_pattern, content, re.DOTALL | re.VERBOSE)

if match:
    content = content[:match.start()] + new_block + content[match.end():]
    with open('src/l1/engine.py', 'w') as f:
        f.write(content)
    print("✅ Engine fixed successfully with regex")
else:
    print("⚠️  Regex pattern didn't match. Trying line-by-line approach...")

    # Fallback: find by line content
    lines = content.split('\n')
    fixed_lines = []
    i = 0
    found = False

    while i < len(lines):
        line = lines[i]
        if 'Empty slot tracking' in line and not found:
            # Found the start of the block
            print(f"Found block at line {i+1}: {line.strip()}")

            # Replace with fixed block
            fixed_lines.append('    # Empty slot tracking — THREE-STATE (protocol-faithful)')
            fixed_lines.append('    # v1.3.3 FIX: Handle NaN blockhash, fix double-append, reset counter')
            fixed_lines.append('    if l0.block_known or l0.blockhash is None or l0.blockhash == "" or pd.isna(l0.blockhash):')
            fixed_lines.append('        is_empty = l0.blockhash is None or l0.blockhash == "" or pd.isna(l0.blockhash)')
            fixed_lines.append('        self._empty_window.append(1 if is_empty else 0)')
            fixed_lines.append('        consecutive_empty = self._compute_consecutive_empty(is_empty)')
            fixed_lines.append('    else:')
            fixed_lines.append('        # Collector gap — preserve state, but still update counter')
            fixed_lines.append('        is_empty = l0.is_empty')
            fixed_lines.append('        consecutive_empty = self._compute_consecutive_empty(is_empty)')

            # Skip old block lines (approximately 12 lines)
            # Find the end of the old block
            j = i + 1
            while j < len(lines) and 'consecutive_empty' not in lines[j]:
                j += 1
            # Skip one more line (the getattr line)
            i = j + 1
            found = True
            print(f"✅ Replaced block from line {i-10} to {i}")
        else:
            fixed_lines.append(line)
            i += 1

    if found:
        with open('src/l1/engine.py', 'w') as f:
            f.write('\n'.join(fixed_lines))
        print("✅ Engine fixed with line-by-line approach")
    else:
        print("❌ Could not find the block to fix")
        print("   Please run: sed -n '110,130p' src/l1/engine.py")
        print("   and paste the output so I can see the exact code")
        sys.exit(1)

print("\nVerification:")
print("-" * 60)
with open('src/l1/engine.py', 'r') as f:
    lines = f.readlines()

for i, line in enumerate(lines):
    if 'Empty slot tracking' in line:
        print(f"Fixed block at lines {i+1}-{i+10}:")
        for j in range(i, min(i+10, len(lines))):
            print(f"{j+1:3d}: {lines[j]}", end='')
        break

print("\n✅ Fix complete. Clear cache: find . -name '*.pyc' -path '*l1*' -delete")