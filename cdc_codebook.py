"""Parse the archived official CDC HTML codebooks using only the standard library.

Tables are public-file frequency references, NOT population estimates and NOT
necessarily theoretical limits. No value labels are inferred from XPT floats.
"""
import html
import re


def plain(s):
    return ' '.join(html.unescape(re.sub(r'<[^>]*>', ' ', s)).split())


def parse_codebook(path):
    text = path.read_text(encoding='utf-8-sig')
    matches = list(re.finditer(r'<h3\b[^>]*class="vartitle"[^>]*id="([^"]+)"[^>]*>', text))
    result = {}
    for i, m in enumerate(matches):
        block = text[m.end():matches[i+1].start() if i+1 < len(matches) else len(text)]
        info = {plain(k).rstrip(':'): plain(v) for k, v in re.findall(
            r'<dt\b[^>]*>(.*?)</dt>\s*<dd\b[^>]*>(.*?)</dd>', block, re.S)}
        rows = []
        for row in re.findall(r'<tr\b[^>]*>(.*?)</tr>', block, re.S):
            cells = [plain(x) for x in re.findall(r'<td\b[^>]*>(.*?)</td>', row, re.S)]
            if len(cells) >= 4:
                rows.append(dict(code=cells[0], description=cells[1],
                                 count=int(cells[2].replace(',', '')),
                                 cumulative=int(cells[3].replace(',', '')),
                                 skip_to=cells[4] if len(cells)>4 else ''))
        key = m.group(1)
        if key in result:
            raise ValueError(f'Duplicate CDC variable section {key!r} in {path}')
        if info.get('Variable Name') != key:
            raise ValueError(
                f'CDC section {key!r} has inconsistent Variable Name '
                f'{info.get("Variable Name")!r} in {path}'
            )
        result[key] = dict(info=info, frequencies=rows)
    if not result or 'SEQN' not in result:
        raise ValueError(f'No CDC variable sections: {path}')
    return result


def special_codes(spec, description):
    return [r['code'] for r in spec['frequencies'] if description.lower() in r['description'].lower()]
