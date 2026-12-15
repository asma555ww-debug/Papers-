"""Expand custom LaTeX macros so pandoc's math parser sees plain TeX."""
import re, sys, os

MACROS0 = {
    r'\Ltwosq': r' L^{2}([0,1]^{2}) ',
    r'\VKM': r' V_{K,M} ',
    r'\VT': r' V_{K,M}\otimes V_{K,M} ',
    r'\Ltwo': r' L^{2}(0,1) ',
    r'\R': r' \mathbb{R} ',
    r'\N': r' \mathbb{N} ',
    r'\dd': r'\mathrm{d}',
}

def read_balanced(s, i):
    """s[i] == '{'; return (content, index after closing brace)."""
    assert s[i] == '{'
    depth, j = 0, i
    while j < len(s):
        if s[j] == '{': depth += 1
        elif s[j] == '}':
            depth -= 1
            if depth == 0:
                return s[i+1:j], j+1
        j += 1
    raise ValueError('unbalanced braces')

def expand(s):
    out = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == '\\':
            for name, rep in MACROS0.items():
                if s.startswith(name, i):
                    nxt = s[i+len(name):i+len(name)+1]
                    if name in (r'\R', r'\N') and nxt.isalpha():
                        out.append(c); i += 1; break
                    out.append(rep); i += len(name); break
            else:
                if s.startswith(r'\norm', i) and s[i+5:i+6] == '{':
                    a, j = read_balanced(s, i+5)
                    out.append(r'\lVert ' + expand(a) + r' \rVert '); i = j
                elif s.startswith(r'\abs', i) and s[i+4:i+5] == '\\':
                    j = i + 5
                    if j < n and s[j].isalpha():
                        while j < n and s[j].isalpha(): j += 1
                    else:
                        j = i + 5
                    out.append(r'\lvert ' + s[i+4:j] + r' \rvert '); i = j
                elif s.startswith(r'\abs', i) and i+4 < n and s[i+4] not in '{\\' and s[i+4].strip():
                    out.append(r'\lvert ' + s[i+4] + r' \rvert '); i = i + 5
                elif s.startswith(r'\norm', i) and s[i+5:i+6] == '\\':
                    j = i + 6
                    if j < n and s[j].isalpha():
                        while j < n and s[j].isalpha(): j += 1
                    out.append(r'\lVert ' + s[i+5:j] + r' \rVert '); i = j
                elif s.startswith(r'\abs', i) and s[i+4:i+5] == '{':
                    a, j = read_balanced(s, i+4)
                    out.append(r'\lvert ' + expand(a) + r' \rvert '); i = j
                elif s.startswith(r'\bkt', i) and s[i+4:i+5] == '{':
                    a, j = read_balanced(s, i+4)
                    out.append(r'\left( ' + expand(a) + r' \right)'); i = j
                elif s.startswith(r'\ip', i) and s[i+3:i+4] == '{':
                    a, j = read_balanced(s, i+3)
                    b, k = read_balanced(s, j)
                    out.append(r'\langle ' + expand(a) + r' , ' + expand(b) + r' \rangle'); i = k
                else:
                    out.append(c); i += 1
        else:
            out.append(c); i += 1
    return ''.join(out)

if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    text = open(src).read()
    text = expand(text)
    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    open(dst, 'w').write(text)
