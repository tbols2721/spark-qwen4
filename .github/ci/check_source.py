"""Fail if tracked source unexpectedly includes binary, credential or large files."""
import ast
from pathlib import Path
import re
import subprocess
import sys

# Limited first-party safeguard, not a replacement for Gitleaks.
SIGNATURES = {
    "private key": r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----",
    "github token": r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})",
    "AWS credential": r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])",
    "OpenAI key": r"(?<![A-Za-z0-9_-])sk-(?:proj-|svcacct-)[A-Za-z0-9_-]{30,}",
}
SUFFIXES = {".md", ".py", ".yml", ".sh"}

def main():
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().rstrip("\0").split("\0")
    failures = []
    for name in tracked:
        p = Path(name)
        if (p.is_absolute() or ".." in p.parts or p.is_symlink() or not p.is_file()
                or (name != ".gitignore" and p.suffix not in SUFFIXES)
                or p.stat().st_size > 128 * 1024):
            failures.append("unexpected tracked path: " + name)
            continue
        try:
            text = p.read_text(encoding="utf-8")
            if "\x00" in text:
                failures.append("binary-like contents: " + name)
            for label, expression in SIGNATURES.items():
                if re.search(expression, text):
                    failures.append("possible " + label + ": " + name + " (value withheld)")
            if p.suffix == ".py":
                ast.parse(text, filename=name)
            elif p.suffix == ".sh":
                if subprocess.run(["bash", "-n", name], capture_output=True).returncode:
                    failures.append("shell syntax: " + name)
        except (OSError, SyntaxError, UnicodeError):
            failures.append("unreadable or invalid source: " + name)
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"Tracked source: {len(tracked)} files, {len(failures)} failures")
    return int(bool(failures) or not tracked)

if __name__ == "__main__":
    sys.exit(main())
