import os
import re

def fix_file(file_path, caption, label, columns):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Extract data rows (lines containing &)
    rows = [line.strip() for line in content.splitlines() if '&' in line and '\\\\' in line]
    
    header = f"\\begin{{longtable}}{{{columns}}}\n"
    header += f"\\caption{{{caption}}} \\label{{{label}}} \\\\\n"
    header += "\\hline\n"
    header += "Audit ID & Module & Check Item & Result & Action Taken & Status \\\\" if "audit" in label else "Run ID & Epoch & Train Loss & Val Loss & LR & Time (min) & Observation \\\\"
    header += "\n\\hline\n\\endfirsthead\n\\hline\n"
    header += "Audit ID & Module & Check Item & Result & Action Taken & Status \\\\" if "audit" in label else "Run ID & Epoch & Train Loss & Val Loss & LR & Time (min) & Observation \\\\"
    header += "\n\\hline\n\\endhead\n\\hline\n\\endfoot\n"
    
    footer = "\\end{longtable}\n"
    
    new_content = header + "\n".join(rows) + "\n" + footer
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(new_content)

if __name__ == "__main__":
    fix_file("appendix_extended_logs.tex", "Table A1: Epoch-wise Training and Validation Log", "tab:training_log", "ccccccc")
    fix_file("appendix_extended_test_audit.tex", "Table A2: Detailed Test Audit Register", "tab:test_audit", "cccccc")
